// JNI bridge between the Android app (com.vkop.llm.NativeLlm) and the vkop
// LLM engine. Everything below the Java boundary is the same Engine /
// InferenceServer pair llm_serve uses, so chat templates, prefix reuse,
// sampling, stop tokens and streaming decode are shared with the desktop
// server.
//
// Design notes:
//   - No C++ exception crosses the JNI boundary: failures are turned into a
//     Java RuntimeException (create/generate/reset) or a 0/false result.
//   - Java Strings are converted through UTF-16 here rather than
//     GetStringUTFChars, because the JVM's "modified UTF-8" is not valid UTF-8
//     for supplementary characters (emoji), and the tokenizer expects real
//     UTF-8. Delta text goes back as byte[] so Java decodes exact UTF-8.
//   - stdout/stderr are redirected into logcat once, on first use: the engine
//     and Vulkan layers log with printf, and Android discards a process's
//     stdout otherwise.

#include <android/log.h>
#include <jni.h>
#include <unistd.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "inference_server.hpp"
#include "llm_engine.hpp"

namespace {

using vkop::llm::EngineOptions;
using vkop::llm::InferenceServer;
using vkop::llm::SampleParams;

// --------------------------------------------------------- logcat bridge ----
void start_logcat_redirect() {
    static std::once_flag once;
    std::call_once(once, [] {
        int fds[2];
        if (::pipe(fds) != 0) {
            return;
        }
        ::dup2(fds[1], STDOUT_FILENO);
        ::dup2(fds[1], STDERR_FILENO);
        ::close(fds[1]);
        // Line-buffer stdout so printf progress lines reach logcat promptly
        // (some library prints do not fflush explicitly).
        std::setvbuf(stdout, nullptr, _IOLBF, 1024);
        std::thread([fd = fds[0]] {
            char buf[4096];
            std::string line;
            ssize_t n;
            while ((n = ::read(fd, buf, sizeof(buf))) > 0) {
                for (ssize_t i = 0; i < n; ++i) {
                    const char c = buf[i];
                    if (c == '\n') {
                        if (!line.empty()) {
                            __android_log_write(ANDROID_LOG_INFO, "vkop",
                                                line.c_str());
                            line.clear();
                        }
                    } else if (c != '\r') {
                        line.push_back(c);
                    }
                }
            }
        }).detach();
    });
}

// ------------------------------------------------------------ string glue ----
std::string jstring_to_utf8(JNIEnv *env, jstring s) {
    if (s == nullptr) return {};
    const jsize n = env->GetStringLength(s);
    const jchar *p = env->GetStringChars(s, nullptr);
    if (p == nullptr) return {};
    std::string out;
    out.reserve(static_cast<size_t>(n) * 3);
    for (jsize i = 0; i < n; ++i) {
        uint32_t cp = p[i];
        if (cp >= 0xD800 && cp <= 0xDBFF && i + 1 < n) {
            const uint32_t lo = p[i + 1];
            if (lo >= 0xDC00 && lo <= 0xDFFF) {
                cp = 0x10000u + ((cp - 0xD800u) << 10) + (lo - 0xDC00u);
                ++i;
            }
        }
        if (cp < 0x80) {
            out.push_back(static_cast<char>(cp));
        } else if (cp < 0x800) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }
    env->ReleaseStringChars(s, p);
    return out;
}

std::vector<std::string> jstring_array(JNIEnv *env, jobjectArray arr) {
    std::vector<std::string> out;
    if (arr == nullptr) return out;
    const jsize n = env->GetArrayLength(arr);
    out.reserve(static_cast<size_t>(n));
    for (jsize i = 0; i < n; ++i) {
        auto s = static_cast<jstring>(env->GetObjectArrayElement(arr, i));
        out.push_back(jstring_to_utf8(env, s));
        if (s != nullptr) env->DeleteLocalRef(s);
    }
    return out;
}

void throw_runtime(JNIEnv *env, const std::string &msg) {
    if (env == nullptr) return;
    jclass cls = env->FindClass("java/lang/RuntimeException");
    if (cls == nullptr) return;
    env->ThrowNew(cls, msg.c_str());
    env->DeleteLocalRef(cls);
}

// --------------------------------------------------------------- handle ----
struct NativeHandle {
    std::unique_ptr<InferenceServer> srv;
    // InferenceServer is single-threaded; the HTTP server and the chat UI can
    // both call in, so every entry point takes this lock.
    std::mutex mu;
    std::atomic<bool> stop{false};
};

NativeHandle *from(jlong h) { return reinterpret_cast<NativeHandle *>(h); }

std::vector<std::pair<std::string, std::string>> build_messages(
    JNIEnv *env, jobjectArray roles, jobjectArray texts) {
    const std::vector<std::string> r = jstring_array(env, roles);
    const std::vector<std::string> t = jstring_array(env, texts);
    if (r.size() != t.size()) {
        throw std::runtime_error("roles and texts have different lengths");
    }
    std::vector<std::pair<std::string, std::string>> out;
    out.reserve(r.size());
    for (size_t i = 0; i < r.size(); ++i) out.emplace_back(r[i], t[i]);
    return out;
}

}  // namespace

extern "C" {

JNIEXPORT jlong JNICALL
Java_com_vkop_llm_NativeLlm_nativeCreate(
    JNIEnv *env, jclass /*cls*/, jstring model, jstring embed,
    jstring tokenizer, jint max_kv, jint prefill_chunk, jint context_length,
    jdouble kv_budget_mb, jstring kv_kind, jstring kv_warm, jstring kv_dump,
    jfloat repetition_penalty, jint seed, jint sample_topk) {
    start_logcat_redirect();
    try {
        EngineOptions eo;
        eo.model = jstring_to_utf8(env, model);
        eo.embed = jstring_to_utf8(env, embed);
        eo.tokenizer = jstring_to_utf8(env, tokenizer);
        eo.max_kv = max_kv;
        eo.prefill_chunk = prefill_chunk;
        eo.context_length = context_length;
        eo.kv_budget_mb = kv_budget_mb;
        eo.kv_kind = jstring_to_utf8(env, kv_kind);
        if (eo.kv_kind.empty()) eo.kv_kind = "auto";
        eo.kv_kind_strict = true;
        eo.kv_warm = jstring_to_utf8(env, kv_warm);
        eo.sample_topk = sample_topk > 0 ? sample_topk : 64;
        eo.seed = static_cast<uint64_t>(seed);
        eo.rewind_rng_per_round = true;
        eo.tag = "serve";

        auto h = std::make_unique<NativeHandle>();
        h->srv = std::make_unique<InferenceServer>(eo, repetition_penalty);
        h->srv->set_kv_dump_path(jstring_to_utf8(env, kv_dump));
        return reinterpret_cast<jlong>(h.release());
    } catch (const std::exception &e) {
        throw_runtime(env, e.what());
        return 0;
    } catch (...) {
        throw_runtime(env, "unknown error creating inference server");
        return 0;
    }
}

JNIEXPORT void JNICALL
Java_com_vkop_llm_NativeLlm_nativeDestroy(JNIEnv * /*env*/, jclass /*cls*/,
                                          jlong handle) {
    auto *h = from(handle);
    if (h == nullptr) return;
    try {
        std::lock_guard<std::mutex> lock(h->mu);
        if (h->srv) {
            try {
                h->srv->dump_on_exit();
            } catch (...) {
            }
        }
        delete h;
    } catch (...) {
        // Never let an exception unwind across JNI.
    }
}

JNIEXPORT jstring JNICALL
Java_com_vkop_llm_NativeLlm_nativeDeviceName(JNIEnv *env, jclass /*cls*/,
                                             jlong handle) {
    auto *h = from(handle);
    if (h == nullptr || !h->srv) return nullptr;
    return env->NewStringUTF(h->srv->device_name().c_str());
}

JNIEXPORT jint JNICALL
Java_com_vkop_llm_NativeLlm_nativeMaxKv(JNIEnv * /*env*/, jclass /*cls*/,
                                        jlong handle) {
    auto *h = from(handle);
    if (h == nullptr || !h->srv) return 0;
    return h->srv->max_kv();
}

JNIEXPORT jint JNICALL
Java_com_vkop_llm_NativeLlm_nativeCount(JNIEnv *env, jclass /*cls*/,
                                        jlong handle, jobjectArray roles,
                                        jobjectArray texts) {
    auto *h = from(handle);
    if (h == nullptr || !h->srv) {
        throw_runtime(env, "engine not loaded");
        return 0;
    }
    try {
        auto msgs = build_messages(env, roles, texts);
        std::lock_guard<std::mutex> lock(h->mu);
        const std::vector<uint32_t> ids = h->srv->render(msgs);
        return static_cast<jint>(ids.size());
    } catch (const std::exception &e) {
        throw_runtime(env, e.what());
        return 0;
    }
}

JNIEXPORT jstring JNICALL
Java_com_vkop_llm_NativeLlm_nativeGenerate(
    JNIEnv *env, jclass /*cls*/, jlong handle, jobjectArray roles,
    jobjectArray texts, jint max_new, jfloat temperature, jint top_k,
    jfloat top_p, jfloat repetition_penalty, jobject callback,
    jintArray stats_out) {
    auto *h = from(handle);
    if (h == nullptr || !h->srv) {
        throw_runtime(env, "engine not loaded");
        return nullptr;
    }
    h->stop.store(false);

    jclass cb_cls = nullptr;
    jmethodID on_delta = nullptr;
    jmethodID should_stop = nullptr;
    if (callback != nullptr) {
        cb_cls = env->GetObjectClass(callback);
        on_delta = env->GetMethodID(cb_cls, "onDelta", "([B)V");
        if (env->ExceptionCheck()) return nullptr;
        should_stop = env->GetMethodID(cb_cls, "shouldStop", "()Z");
        if (env->ExceptionCheck()) return nullptr;
    }

    auto emit_utf8 = [&](const std::string &s) {
        if (s.empty() || callback == nullptr || on_delta == nullptr) return;
        jbyteArray arr = env->NewByteArray(static_cast<jsize>(s.size()));
        if (arr == nullptr) return;
        env->SetByteArrayRegion(arr, 0, static_cast<jsize>(s.size()),
                                reinterpret_cast<const jbyte *>(s.data()));
        env->CallVoidMethod(callback, on_delta, arr);
        env->DeleteLocalRef(arr);
        if (env->ExceptionCheck()) {
            env->ExceptionClear();
        }
    };

    try {
        auto msgs = build_messages(env, roles, texts);
        std::lock_guard<std::mutex> lock(h->mu);
        h->stop.store(false);

        std::vector<uint32_t> ids = h->srv->begin_round(msgs);
        SampleParams sp = h->srv->default_params();
        sp.temperature = temperature;
        sp.top_k = top_k;
        sp.top_p = top_p;
        sp.repetition_penalty = repetition_penalty;

        std::vector<uint32_t> out_ids;
        std::vector<uint32_t> emitted_ids;
        std::string streamed;
        qwen::StreamState st;
        auto on_token = [&](uint32_t tok) {
            if (!h->srv->emits_text(tok)) return;
            emitted_ids.push_back(tok);
            const std::string d =
                h->srv->tok().emit_delta(st, emitted_ids, /*skip_special=*/false);
            if (!d.empty()) {
                streamed += d;
                emit_utf8(d);
            }
        };
        auto stop_cb = [&]() -> bool {
            if (h->stop.load()) return true;
            if (callback == nullptr || should_stop == nullptr) return false;
            const jboolean r = env->CallBooleanMethod(callback, should_stop);
            if (env->ExceptionCheck()) {
                env->ExceptionClear();
                return true;
            }
            return r == JNI_TRUE;
        };

        const std::string reason =
            h->srv->generate(ids, max_new, out_ids, on_token, sp, stop_cb);
        const vkop::llm::GenStats gs = h->srv->last_stats();
        const std::string tail = h->srv->tok().emit_delta_flush(st);
        if (!tail.empty()) {
            streamed += tail;
            emit_utf8(tail);
        }
        h->srv->record_turn(streamed, out_ids);
        try {
            h->srv->dump_after_first_round();
        } catch (const std::exception &) {
        }

        if (stats_out != nullptr) {
            // [prompt_tokens, completion_tokens, prefill_ms, decode_ms]
            const jint stats[4] = {
                static_cast<jint>(gs.prefill.L),
                static_cast<jint>(out_ids.size()),
                static_cast<jint>(gs.prefill.run_ms),
                static_cast<jint>(h->srv->last_decode_ms())};
            env->SetIntArrayRegion(stats_out, 0, 4, stats);
        }
        (void)gs;
        return env->NewStringUTF(reason.c_str());
    } catch (const std::exception &e) {
        // Same recovery rule as llm_serve: a round that threw midway may
        // have overwritten rows covered_ids still claims, so drop the prefix.
        try {
            std::lock_guard<std::mutex> lock(h->mu);
            if (h->srv && !h->srv->prefix_trusted()) {
                h->srv->invalidate_prefix_state();
            }
        } catch (...) {
        }
        throw_runtime(env, e.what());
        return nullptr;
    }
}

JNIEXPORT void JNICALL
Java_com_vkop_llm_NativeLlm_nativeRequestStop(JNIEnv * /*env*/, jclass /*cls*/,
                                              jlong handle) {
    auto *h = from(handle);
    if (h != nullptr) h->stop.store(true);
}

JNIEXPORT void JNICALL
Java_com_vkop_llm_NativeLlm_nativeReset(JNIEnv *env, jclass /*cls*/,
                                        jlong handle) {
    auto *h = from(handle);
    if (h == nullptr || !h->srv) return;
    try {
        std::lock_guard<std::mutex> lock(h->mu);
        h->srv->reset();
    } catch (const std::exception &e) {
        throw_runtime(env, e.what());
    }
}

}  // extern "C"
