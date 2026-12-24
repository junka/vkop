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

#include <algorithm>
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
using vkop::llm::ServerMessage;
using vkop::llm::MessagePart;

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

std::string json_quote(const std::string &s) {
    std::string out;
    out.reserve(s.size() + 2);
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    out.push_back('"');
    return out;
}

// Same shape as llm_serve's STATS frame plus the dashboard's `stale` flag.
std::string stats_json(const InferenceServer &srv) {
    const vkop::llm::EngineStats s = srv.stats();
    std::string j = "{";
    bool first = true;
    auto key = [&j, &first](const char *k) {
        if (!first) j += ",";
        first = false;
        j += "\"";
        j += k;
        j += "\":";
    };
    auto num = [&key, &j](const char *k, auto v) {
        key(k);
        j += std::to_string(v);
    };
    auto str = [&key, &j](const char *k, const std::string &v) {
        key(k);
        j += json_quote(v);
    };
    auto boolean = [&key, &j](const char *k, bool v) {
        key(k);
        j += v ? "true" : "false";
    };
    num("max_kv", s.max_kv);
    num("kv_rows", s.kv_rows);
    num("kv_row_bytes", s.kv_row_bytes);
    num("kv_total_bytes", s.kv_total_bytes);
    num("kv_used_bytes", s.kv_used_bytes);
    str("kv_kind", s.kv_kind ? s.kv_kind : "");
    num("kv_layers", s.kv_layers);
    num("nkv", s.nkv);
    num("hd", s.hd);
    boolean("ring", s.ring);
    boolean("linear_state", s.linear_state);
    num("linear_pairs", s.linear_pairs);
    num("artifact_bytes", s.artifact_bytes);
    num("page_calls", s.page_calls);
    num("page_bytes", s.page_bytes);
    num("paged_bands", s.paged_bands);
    num("paged_arena_bytes", s.paged_arena_bytes);
    boolean("has_budget", s.has_budget);
    num("device_heap_bytes", s.device_heap_bytes);
    num("device_budget_bytes", s.device_budget_bytes);
    num("device_usage_bytes", s.device_usage_bytes);
    num("kv_file_rows", s.kv_file_rows);
    num("last_reused", s.last_reused);
    num("last_computed", s.last_computed);
    num("vocab", s.vocab);
    str("device_name", s.device_name);
    num("visual_images", s.visual_images);
    num("visual_tokens", s.visual_tokens);
    boolean("supports_images", s.supports_images);
    j += "}";
    return j;
}

// --------------------------------------------------------------- handle ----
struct NativeHandle {
    std::unique_ptr<InferenceServer> srv;
    // InferenceServer is single-threaded; the HTTP server and the chat UI can
    // both call in, so every entry point takes this lock.
    std::mutex mu;
    std::mutex stats_mu;
    std::string stats_cache;
    std::atomic<bool> stop{false};
};

NativeHandle *from(jlong h) { return reinterpret_cast<NativeHandle *>(h); }

// Call while holding h->mu: the engine is not thread-safe, but the cached
// snapshot lets the dashboard poll while a generation holds the lock.
void refresh_stats(NativeHandle *h) {
    if (h == nullptr || !h->srv) return;
    try {
        const std::string json = stats_json(*h->srv);
        std::lock_guard<std::mutex> lock(h->stats_mu);
        h->stats_cache = json;
    } catch (...) {
    }
}

std::vector<ServerMessage> build_messages(
    JNIEnv *env, jobjectArray roles, jobjectArray part_kinds,
    jobjectArray part_texts, jobjectArray part_mimes, jobjectArray part_data,
    jintArray part_starts, jintArray part_counts, bool need_data) {
    const std::vector<std::string> r = jstring_array(env, roles);
    const std::vector<std::string> kinds = jstring_array(env, part_kinds);
    const std::vector<std::string> texts = jstring_array(env, part_texts);
    const std::vector<std::string> mimes = jstring_array(env, part_mimes);
    const jsize nmsg = static_cast<jsize>(r.size());
    const jsize nparts = static_cast<jsize>(kinds.size());
    if (static_cast<jsize>(texts.size()) != nparts ||
        static_cast<jsize>(mimes.size()) != nparts) {
        throw std::runtime_error("message part arrays have different lengths");
    }
    if (part_starts == nullptr || part_counts == nullptr ||
        env->GetArrayLength(part_starts) != nmsg ||
        env->GetArrayLength(part_counts) != nmsg) {
        throw std::runtime_error("message start/count arrays mismatch");
    }
    std::vector<jint> starts(static_cast<size_t>(nmsg));
    std::vector<jint> counts(static_cast<size_t>(nmsg));
    env->GetIntArrayRegion(part_starts, 0, nmsg, starts.data());
    env->GetIntArrayRegion(part_counts, 0, nmsg, counts.data());
    std::vector<MessagePart> parts(static_cast<size_t>(nparts));
    for (jsize i = 0; i < nparts; ++i) {
        parts[static_cast<size_t>(i)].type = kinds[static_cast<size_t>(i)];
        parts[static_cast<size_t>(i)].text = texts[static_cast<size_t>(i)];
        parts[static_cast<size_t>(i)].mime = mimes[static_cast<size_t>(i)];
    }
    if (need_data && part_data != nullptr && env->GetArrayLength(part_data) > 0) {
        const jsize ndata = env->GetArrayLength(part_data);
        if (ndata < nparts) {
            throw std::runtime_error("image data array shorter than part array");
        }
        for (jsize i = 0; i < nparts; ++i) {
            auto blob = static_cast<jbyteArray>(
                env->GetObjectArrayElement(part_data, i));
            if (blob == nullptr) continue;
            const jsize n = env->GetArrayLength(blob);
            std::string bytes(static_cast<size_t>(n), '\0');
            if (n > 0) {
                env->GetByteArrayRegion(blob, 0, n,
                                        reinterpret_cast<jbyte *>(&bytes[0]));
            }
            env->DeleteLocalRef(blob);
            parts[static_cast<size_t>(i)].data = std::move(bytes);
        }
    }
    std::vector<ServerMessage> out;
    out.reserve(static_cast<size_t>(nmsg));
    for (jsize i = 0; i < nmsg; ++i) {
        if (starts[static_cast<size_t>(i)] < 0 ||
            counts[static_cast<size_t>(i)] < 0 ||
            starts[static_cast<size_t>(i)] + counts[static_cast<size_t>(i)] >
                nparts) {
            throw std::runtime_error("message part slice out of range");
        }
        ServerMessage m;
        m.role = r[static_cast<size_t>(i)];
        const jint s0 = starts[static_cast<size_t>(i)];
        const jint c = counts[static_cast<size_t>(i)];
        for (jint k = 0; k < c; ++k) {
            m.parts.push_back(parts[static_cast<size_t>(s0 + k)]);
        }
        out.push_back(std::move(m));
    }
    return out;
}

}  // namespace

extern "C" {

JNIEXPORT jlong JNICALL
Java_com_vkop_llm_NativeLlm_nativeCreate(
    JNIEnv *env, jclass /*cls*/, jstring model, jstring embed,
    jstring tokenizer, jstring visual, jint max_kv, jint prefill_chunk,
    jint context_length, jdouble kv_budget_mb, jstring kv_kind,
    jstring kv_warm, jstring kv_dump, jfloat repetition_penalty, jint seed,
    jint sample_topk) {
    start_logcat_redirect();
    try {
        EngineOptions eo;
        eo.model = jstring_to_utf8(env, model);
        eo.embed = jstring_to_utf8(env, embed);
        eo.tokenizer = jstring_to_utf8(env, tokenizer);
        eo.max_kv = max_kv;
        eo.prefill_chunk = prefill_chunk > 0 ? prefill_chunk
                                             : vkop::llm::kDefaultPrefillChunk;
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
        h->srv = std::make_unique<InferenceServer>(eo, repetition_penalty,
                                                   jstring_to_utf8(env, visual));
        h->srv->set_kv_dump_path(jstring_to_utf8(env, kv_dump));
        refresh_stats(h.get());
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
        {
            std::lock_guard<std::mutex> lock(h->mu);
            if (h->srv) {
                try {
                    h->srv->dump_on_exit();
                } catch (...) {
                }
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

JNIEXPORT jboolean JNICALL
Java_com_vkop_llm_NativeLlm_nativeSupportsImages(JNIEnv * /*env*/,
                                                 jclass /*cls*/,
                                                 jlong handle) {
    auto *h = from(handle);
    if (h == nullptr || !h->srv) return JNI_FALSE;
    return h->srv->supports_images() ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jstring JNICALL
Java_com_vkop_llm_NativeLlm_nativeStats(JNIEnv *env, jclass /*cls*/,
                                        jlong handle) {
    auto *h = from(handle);
    if (h == nullptr || !h->srv) return nullptr;
    std::string json;
    {
        std::lock_guard<std::mutex> lock(h->stats_mu);
        json = h->stats_cache;
    }
    if (json.empty()) {
        // Never sampled (wrong handle / failure during create): try once now.
        if (h->mu.try_lock()) {
            refresh_stats(h);
            h->mu.unlock();
            std::lock_guard<std::mutex> lock(h->stats_mu);
            json = h->stats_cache;
        }
    }
    return env->NewStringUTF(json.c_str());
}

JNIEXPORT jint JNICALL
Java_com_vkop_llm_NativeLlm_nativeCount(
    JNIEnv *env, jclass /*cls*/, jlong handle, jobjectArray roles,
    jobjectArray part_kinds, jobjectArray part_texts, jobjectArray part_mimes,
    jobjectArray part_data, jintArray part_starts, jintArray part_counts) {
    auto *h = from(handle);
    if (h == nullptr || !h->srv) {
        throw_runtime(env, "engine not loaded");
        return 0;
    }
    try {
        auto msgs = build_messages(env, roles, part_kinds, part_texts,
                                   part_mimes, part_data, part_starts,
                                   part_counts, /*need_data=*/true);
        std::lock_guard<std::mutex> lock(h->mu);
        // COUNTM, not COUNT: an image history must be counted with its n_img
        // expansion, which count_round learns from the decoded pixels without
        // running the visual tower or touching session state.
        const std::vector<uint32_t> ids =
            h->srv->count_round(msgs);
        return static_cast<jint>(ids.size());
    } catch (const std::exception &e) {
        throw_runtime(env, e.what());
        return 0;
    }
}

JNIEXPORT jstring JNICALL
Java_com_vkop_llm_NativeLlm_nativeGenerate(
    JNIEnv *env, jclass /*cls*/, jlong handle, jobjectArray roles,
    jobjectArray part_kinds, jobjectArray part_texts, jobjectArray part_mimes,
    jobjectArray part_data, jintArray part_starts, jintArray part_counts,
    jint max_new, jfloat temperature, jint top_k, jfloat top_p,
    jfloat repetition_penalty, jobject callback, jintArray stats_out) {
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
        auto msgs = build_messages(env, roles, part_kinds, part_texts,
                                   part_mimes, part_data, part_starts,
                                   part_counts, /*need_data=*/true);
        std::lock_guard<std::mutex> lock(h->mu);
        h->stop.store(false);

        std::vector<uint32_t> ids = h->srv->begin_round(msgs);
        SampleParams sp = h->srv->default_params();
        sp.temperature = temperature;
        sp.top_k = top_k;
        sp.top_p = top_p;
        sp.repetition_penalty = repetition_penalty;
        // Text-only requests must use generate() (the multimodal variant picks
        // up the visual towers' spans, which belong to an earlier image round).
        const bool any_image = std::any_of(
            msgs.begin(), msgs.end(),
            [](const ServerMessage &m) { return m.has_image(); });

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
            any_image ? h->srv->generate_round(ids, max_new, out_ids, on_token,
                                               sp, stop_cb)
                      : h->srv->generate(ids, max_new, out_ids, on_token, sp,
                                         stop_cb);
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
            // [prompt_tokens, completion_tokens, prefill_ms, decode_ms,
            //  reused, computed, prefill_wall_ms, chunks] (see NativeLlm.kt).
            const jint full[8] = {
                static_cast<jint>(gs.prefill.L),
                static_cast<jint>(out_ids.size()),
                static_cast<jint>(gs.prefill.run_ms),
                static_cast<jint>(h->srv->last_decode_ms()),
                static_cast<jint>(gs.prefill.reused),
                static_cast<jint>(gs.prefill.computed),
                static_cast<jint>(gs.prefill.wall_ms),
                static_cast<jint>(gs.prefill.chunks)};
            const jint count = env->GetArrayLength(stats_out);
            if (count >= 8) {
                env->SetIntArrayRegion(stats_out, 0, 8, full);
            } else if (count >= 4) {
                env->SetIntArrayRegion(stats_out, 0, 4, full);
            }
        }
        refresh_stats(h);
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
        try {
            refresh_stats(h);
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
        refresh_stats(h);
    } catch (const std::exception &e) {
        throw_runtime(env, e.what());
    }
}

}  // extern "C"
