// Copyright 2026 @junka
#ifndef OPS_ATTENTION_HPP_
#define OPS_ATTENTION_HPP_

#include "ops/BufferBase.hpp"
#include "ops/PimplFacade.hpp"
#include "core/CudaBridge.hpp"
#include "core/Metal3Bridge.hpp"
#include "core/MetalBridge.hpp"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <memory>
#include <string>
#include <unordered_map>

namespace vkop {
namespace ops {

// Push constant shared by every Attention kernel (common/attention_pc.comp).
// ALL fields are static for the life of a recording: the per-round numbers
// (kv_len, kv_past, ring_head, kv_splits) and the dispatch grid live in the
// device-local RoundState buffer (binding 7 / BDA slot 7), refreshed through a
// HOST_VISIBLE staging buffer copied by the recorded dispatch's vkCmdCopyBuffer.
// `paged` selects the [N_pages, 2, nkv, P, D] (P = 64) pool addressed through
// the PageTable (binding 9 / BDA slot 6).
struct alignas(16) AttentionPC {
    float scale;       // 1/sqrt(head_dim), folded by the converter
    int batch;         // B
    int heads;         // H (query heads)
    int kv_heads;      // Hkv
    int seq;           // S (query rows per batch)
    int head_dim;      // D
    int rep;           // H / Hkv (GQA group size)
    int causal;        // 0/1
    int has_mask;      // 0/1
    int mask_causal;   // 0/1: that mask is the standard causal one
    int has_cache;     // 0/1
    int src_stride;    // cache_in row stride (contiguous layout only)
    int dst_stride;    // cache_out row stride (contiguous layout only)
    int inplace;       // 0/1: cache_out aliases cache_in
    int ring;          // 0/1: sliding-window ring over the cache rows
    float cache_scale; // fp8/nvfp4 cache dequant/quant scale (1.0 otherwise)
    int cache_fp8;     // 0 compute-dtype cache, 1 E4M3 bytes, 2 NVFP4 rows
    int seq_major;     // per-operand layout mask (shaders/common/seq_layout.comp)
    int v_base_extra;  // elements added to V's row base (see ops/Attention.hpp)
    int v_step_extra;  // elements added to V's kv step (see ops/Attention.hpp)
    int split_phase;   // KV_SPLIT build only: 1 = partial pass, 2 = combine
    int wg_base;       // tiled kernels: first workgroup of this (chunked) dispatch
    int kv16;          // bf16 coop8 flash only: K/V staged from fp16 copies
    int kv16_k_off;
    int kv16_v_off;
    int kv16_flag;
    int gqa_merge;     // Split-KV decode only: 1 = GQA head-pair form
    int paged;         // 1 = paged KV pool addressed through the page table
};
static_assert(sizeof(AttentionPC) <= 128, "AttentionPC PC overflow");

// attention_kv_f16.comp push constants.
struct alignas(16) AttentionKvF16PC {
    uint32_t n;         // uvec4 to convert
    uint32_t out_off;   // destination offset, uvec4
    uint32_t flag_word; // overflow flag, uint index
    uint32_t mode;      // 1: only clear the flag
};

// Fused attention: P = softmax(Q·Kᵀ*scale + mask); Y = P·V, one dispatch.
// Replaces the converter's MatMul(QKᵀ) -> [*scale +bias] -> Softmax ->
// MatMul(·V) chain (fuse_into_attention). GQA is served without materializing
// repeated K/V (h_kv = h / rep). Buffer-backend only.
//
// Two forms, selected by the `has_cache` attribute:
//
//   no cache — bindings 0=Y, 1=Q, 2=K, 3=V, 4=mask (dummy when absent), with
//   K/V holding all kv positions ([B,Hkv,kv,D]). One workgroup per query row
//   (B*H*S rows).
//
//   cache — bindings 0=Y, 1=Q, 2=K_new, 3=V_new, 4=mask, 5=cache_in,
//   6=cache_out. K_new/V_new hold only the S fresh rows; positions
//   [0, kv_past) are read from cache_in, a [1,2,nkv,<cap>,hd] SSBO (K and V
//   stacked on dim 1). The last `ncopy` workgroups of the same dispatch write
//   cache_out (`present`) for the whole of [0, kv_len): the history copied from
//   cache_in, then the new rows. This is what replaces the graph's
//   Gather/Concat/Unsqueeze rotation, which copied the entire past every decode
//   round (7 dispatches/layer, linear in kv_len — 48-70% of a round at
//   kv_len 1024..4096). When cache_out IS cache_in (the driver gives past and
//   present one preallocated buffer) the history copy is a no-op and only the
//   fresh rows are written — see `inplace`, which is worked out from the bound
//   buffers at execute() time, never from an attribute.
//
// The host gates head_dim (even, <= 256) and the shape-level invariants and
// THROWS on a violation, never a silent wrong answer. Batch/seq/kv_len come
// from the bound tensors at execute() time, so symbolic dims in the converted
// graph are fine — only head_dim/heads must be statically known for the
// shader's compile-time envelope.
class AttentionBuffer : public BufferFactory {
  public:
    explicit AttentionBuffer(int fp16)
        : BufferFactory(OpType::ATTENTION,
                        std::vector<VkDescriptorType>{
                            DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE,
                            DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE,
                            DESCRIPTOR_TYPE_STORAGE, DESCRIPTOR_TYPE_STORAGE,
                            DESCRIPTOR_TYPE_STORAGE,
                            // binding 7: device-local RoundState (per-round
                            // numbers + indirect dispatch command).
                            DESCRIPTOR_TYPE_STORAGE,
                            // binding 8: split-KV partials (m, l, o[D]) per
                            // (row, slice).
                            DESCRIPTOR_TYPE_STORAGE,
                            // binding 9: device-local page table view (at
                            // page_off_ inside the state allocation).
                            DESCRIPTOR_TYPE_STORAGE},
                        sizeof(AttentionPC), fp16) {
        update_after_bind_ = true;
    }

    // BDA address table slots:
    //   0=Y, 1=Q, 2=K_new, 3=V_new, 4=mask, 5=KV_pool/cache_in,
    //   6=PageTable, 7=RoundState, 8=Partials, 9=cache_out.
    // The table is DEVICE_LOCAL and rewritten by fill_bda_table() on every
    // dispatch: the recorded vkCmdUpdateBuffer must be present in whichever
    // command buffer carries the dispatch (a replayed segment is never
    // re-entered through execute()).
    size_t bda_address_table_slots() const override { return 10; }
    bool supports_bda_variant() const override { return true; }

    void setAttribute(const std::unordered_map<std::string, std::string>
                          &attributes) override {
        // Attributes can change route gates (gqa_merge, bf16_br/bc, has_cache),
        // so drop the per-instance archive/capability memos.
        gqa_pair_caps_ = 0;
        bf16_key_br256_ = 0;
        bf16_key_br128_frag_ = 0;
        bf16_key_br128_frag_bc64_ = 0;
        bf16_key_br128_shared_ = 0;
        if (attributes.find("scale") != attributes.end()) {
            scale_ = std::stof(attributes.at("scale"));
        }
        // fp8a8 attention: the per-tensor dequant scales of the E4M3 Q/K/V
        // tensors the converter rewrote this node's inputs to.
        if (attributes.find("q_scale") != attributes.end()) {
            q_scale_ = std::stof(attributes.at("q_scale"));
        }
        if (attributes.find("k_scale") != attributes.end()) {
            k_scale_ = std::stof(attributes.at("k_scale"));
        }
        if (attributes.find("v_scale") != attributes.end()) {
            v_scale_ = std::stof(attributes.at("v_scale"));
        }
        if (const char *e = std::getenv("VKOP_ATTN_FP8_COOP")) {
            flash_fp8_coop_ = e[0] != '0';
        }
        // The int8 (w8a8) sibling: same three attribute names, because what the
        // converter records is "the per-tensor dequant factor of this operand"
        // and the element kind of the operand itself says which route. A graph
        // cannot carry both on one node -- fp8_operands() and i8_operands()
        // are disjoint on elem_kind -- so one set of names is unambiguous.
        if (const char *e = std::getenv("VKOP_ATTN_I8_COOP")) {
            flash_i8_coop_ = e[0] != '0';
        }
        if (attributes.find("num_heads") != attributes.end()) {
            num_heads_ =
                static_cast<int>(std::stol(attributes.at("num_heads")));
        }
        if (attributes.find("num_kv_heads") != attributes.end()) {
            num_kv_heads_ =
                static_cast<int>(std::stol(attributes.at("num_kv_heads")));
        }
        if (attributes.find("causal") != attributes.end()) {
            causal_ = static_cast<int>(std::stol(attributes.at("causal")));
        }
        if (attributes.find("mask_causal") != attributes.end()) {
            mask_causal_ =
                static_cast<int>(std::stol(attributes.at("mask_causal")));
        }
        if (const char *e = getenv("VKOP_ATTN_MASK_CAUSAL")) {
            mask_causal_ = (e[0] == '1') ? 1 : 0;
        }
        if (attributes.find("has_cache") != attributes.end()) {
            has_cache_ =
                static_cast<int>(std::stol(attributes.at("has_cache")));
        }
        if (attributes.find("has_ring") != attributes.end()) {
            ring_ = static_cast<int>(std::stol(attributes.at("has_ring")));
        }
        if (attributes.find("paged") != attributes.end()) {
            paged_ = static_cast<int>(std::stol(attributes.at("paged")));
        }
        // seq_major: per-operand layout mask. 0 leaves every operand in the
        // kernel's native [B,H,S,D]; 1 is the legacy "all operands and Y are
        // [B,S,H,D]" (also what a rank-3 [S,H,D] vision-tower fold leaves);
        // 2..15 is a bitmask -- bit0 Q, bit1 K, bit2 V, bit3 Y -- for a graph
        // where only some operands arrive seq-major (the converter drops each
        // head-reorder Transpose independently, see
        // shaders/common/seq_layout.comp). Purely an addressing change: a row
        // is D contiguous elements in either order.
        if (attributes.find("seq_major") != attributes.end()) {
            seq_major_ =
                static_cast<int>(std::stol(attributes.at("seq_major")));
        }
        // y_flat: the converter's fuse_attention_flat_output folded a Reshape
        // into this op. 0 = Y keeps its [B,S,H,D] shape; 1 = Y is published as
        // [B,S,H*D]; 2 = Y is published as [S,H*D] (batch 1 only). Only valid
        // with the Y seq-major bit, because the kernel's seq-major output
        // bytes are already the flat row-major [B,S,H*D] layout. Purely a
        // metadata change: the buffer is untouched.
        if (attributes.find("y_flat") != attributes.end()) {
            y_flat_ = static_cast<int>(std::stol(attributes.at("y_flat")));
            if (y_flat_ < 0 || y_flat_ > 2) {
                throw std::runtime_error(
                    "Attention: y_flat must be 0, 1 or 2");
            }
        }
        if (attributes.find("h3_self_attention") != attributes.end()) {
            h3_self_attention_ =
                static_cast<int>(std::stol(attributes.at("h3_self_attention")));
        }
        // v_component: V is the vision tower's rank-4 qkv tensor
        // [S, C, Hkv, D] and this op reads component `v_component`, which is
        // the V half of the Split the converter folded away (see
        // fuse_qkv_components). Purely an addressing change on V's row base and
        // kv step — K is untouched, so the score pass is unaffected. Only ever
        // set together with seq_major and without a cache.
        if (attributes.find("v_component") != attributes.end()) {
            v_component_ =
                static_cast<int>(std::stol(attributes.at("v_component")));
        }
        // v_combined: V is the rank-3 combined projection [B, S, C_total]
        // (the merged qkv MatMul before its Split), and this op reads the
        // component `[offset, offset + heads*head_dim)` out of each row (with
        // `stride` = C_total elements between rows). Set by
        // fuse_parallel_qkv_components; unlike the vision form this IS
        // addressable with a KV cache. Fields come as one bracketed list:
        // "[offset, heads, head_dim, stride]".
        if (attributes.find("v_combined") != attributes.end()) {
            auto vals = parse_attr_list<int>(attributes.at("v_combined"));
            if (vals.size() != 4) {
                throw std::runtime_error(
                    "Attention: v_combined needs 4 values "
                    "[offset, heads, head_dim, stride]");
            }
            v_combined_ = 1;
            v_combined_offset_ = vals[0];
            v_combined_heads_ = vals[1];
            v_combined_head_dim_ = vals[2];
            v_combined_stride_ = vals[3];
        }
        // fp8 cache: the cache SSBO holds E4M3 bytes and the op does the
        // decode/encode itself, which is what lets an fp8 cache be written in
        // place (past == present) instead of through a fp16 intermediate. The
        // converter sets this only after folding the graph's Q/DQ pair into
        // this op, so an attribute without that fold cannot occur.
        if (attributes.find("cache_scale") != attributes.end()) {
            cache_scale_ = std::stof(attributes.at("cache_scale"));
        }
        // The tiled many-row kernel (attention_flash.comp, see flash_route).
        // On by default; `flash=0` or VKOP_ATTN_FLASH=0 pins the row kernel
        // for A/B; VKOP_ATTN_FLASH_MIN=<rows> and VKOP_ATTN_FLASH_MIN_WGS=<n>
        // move the two routing thresholds.
        if (attributes.find("flash") != attributes.end()) {
            flash_enabled_ =
                static_cast<int>(std::stol(attributes.at("flash"))) != 0;
        }
        if (const char *e = getenv("VKOP_ATTN_FLASH")) {
            flash_enabled_ = e[0] != '0';
        }
        // Apple: the tiled kernel on 8x8x8 cooperative matrices
        // (attention_flash_coop8.comp), MoltenVK only. `flash_coop8=0` or
        // VKOP_ATTN_COOP8=0 keeps the SIMT tiled kernel.
        if (attributes.find("flash_coop8") != attributes.end()) {
            flash_coop8_ =
                static_cast<int>(std::stol(attributes.at("flash_coop8"))) != 0;
        }
        if (const char *e = getenv("VKOP_ATTN_COOP8")) {
            flash_coop8_ = e[0] != '0';
        }
        // Native BF16 16x16x16 coopmat flash attention (NVIDIA). `bf16_coop=0`
        // or VKOP_ATTN_BF16_COOP=0 pins the SIMT tiled kernel for an A/B; the
        // device/protocol gate is bf16_coop_device_ok + the archive key.
        if (attributes.find("bf16_coop") != attributes.end()) {
            flash_bf16_coop_ =
                static_cast<int>(std::stol(attributes.at("bf16_coop"))) != 0;
        }
        if (const char *e = getenv("VKOP_ATTN_BF16_COOP")) {
            flash_bf16_coop_ = e[0] != '0';
        }
        // Select the in-fragment softmax build (`bf16_frag=1` or
        // VKOP_ATTN_BF16_FRAG=1) vs the shared-memory one over the SAME bf16
        // coopmat kernel. Both are gated on their device capabilities; this
        // knob only breaks the tie when both are available. Default is the
        // fragment build (see flash_bf16_frag_); `bf16_frag=0` or
        // VKOP_ATTN_BF16_FRAG=0 pins the shared-memory build.
        if (attributes.find("bf16_frag") != attributes.end()) {
            flash_bf16_frag_ =
                static_cast<int>(std::stol(attributes.at("bf16_frag"))) != 0;
        }
        if (const char *e = getenv("VKOP_ATTN_BF16_FRAG")) {
            flash_bf16_frag_ = e[0] != '0';
        }
        // The shape gate on that route (see frag_shape_ok). OFF by default:
        // since the shared-stride bank-conflict padding (STR=17) the fragment
        // build is >= shared on every measured shape, including the
        // under-filled grids that used to lose 8%. The gate stays available
        // (`bf16_frag_shape_gate=1`) for the old policy; `=0` forces it.
        if (attributes.find("bf16_frag_shape_gate") != attributes.end()) {
            frag_shape_gate_ =
                static_cast<int>(std::stol(attributes.at("bf16_frag_shape_gate"))) != 0;
        }
        if (const char *e = getenv("VKOP_ATTN_BF16_FRAG_GATE")) {
            frag_shape_gate_ = e[0] != '0';
        }
        // Query-row tile for the bf16 coopmat flash kernel: 64 (shipped), 128
        // or 256. Larger tiles halve/quarter the K/V traffic per query row;
        // 128 has shared- and fragment-softmax builds, 256 only the fragment
        // one (its shared-softmax pool would exceed the 48 KiB limit). The
        // archive key decides whether the requested build is available; a
        // missing key falls back to the next smaller tile.
        if (attributes.find("bf16_br") != attributes.end()) {
            const int v = static_cast<int>(std::stol(attributes.at("bf16_br")));
            flash_bf16_br_ = (v == 128 || v == 256) ? v : kFlashRows;
        }
        if (const char *e = getenv("VKOP_ATTN_BF16_BR")) {
            const int v = std::atoi(e);
            if (v > 0) flash_bf16_br_ = (v == 128 || v == 256) ? v : kFlashRows;
        }
        // KV tile width for the bf16 coopmat flash kernel: 32 (shipped) or 64
        // (the in-fragment softmax build only, archive keys
        // buffer_attention_flash_bf16_coop_frag_bc64 and _frag_br128_bc64).
        // BC=64 stages 64 K/V positions per tile and walks them in two
        // 32-column sub-steps, halving the per-tile barriers without growing
        // the live fragment set. Measured on b3 (RTX 4000 Ada): BR=64+BC=64
        // ~1.03-1.05x on H3, BR=128+BC=64 ~1.10-1.14x on long H3 prefill
        // (see result5). Opt-in via `bf16_bc=64` or VKOP_ATTN_BF16_BC=64; a
        // missing key falls back to BC=32.
        if (attributes.find("bf16_bc") != attributes.end()) {
            const int v = static_cast<int>(std::stol(attributes.at("bf16_bc")));
            flash_bf16_bc_ = (v == 64) ? 64 : 32;
        }
        if (const char *e = getenv("VKOP_ATTN_BF16_BC")) {
            const int v = std::atoi(e);
            if (v > 0) flash_bf16_bc_ = (v == 64) ? 64 : 32;
        }
        // Split-KV decode (see split_route). `kv_split=0` or
        // VKOP_ATTN_SPLIT=0 keeps the one-workgroup-per-row kernel;
        // VKOP_ATTN_SPLIT_WGS=<n> sets the workgroup count it aims for.
        if (attributes.find("kv_split") != attributes.end()) {
            split_enabled_ =
                static_cast<int>(std::stol(attributes.at("kv_split"))) != 0;
        }
        if (const char *e = getenv("VKOP_ATTN_SPLIT")) {
            split_enabled_ = e[0] != '0';
        }
        // `kv_split_wgs=<n>` is the per-op form of VKOP_ATTN_SPLIT_WGS (the
        // env still wins, like every knob here); benchmark/bench_route.cpp
        // steers each candidate op through it.
        if (attributes.find("kv_split_wgs") != attributes.end()) {
            const int v = static_cast<int>(std::stol(attributes.at("kv_split_wgs")));
            if (v > 0) split_target_wgs_ = v;
        }
        if (const char *e = getenv("VKOP_ATTN_SPLIT_WGS")) {
            const int v = std::atoi(e);
            if (v > 0) split_target_wgs_ = v;
        }
        // GQA head merge on the split decode route: one workgroup serves a kv
        // head's whole q-head group and re-reads its K/V slice from cache.
        // VKOP_ATTN_GQA_MERGE=0 pins the one-q-head-per-workgroup form for A/B.
        if (const char *e = getenv("VKOP_ATTN_GQA_MERGE")) {
            gqa_merge_ = e[0] != '0';
        }
        // Per-op forms of the two flash thresholds below (env still wins).
        if (attributes.find("flash_min_rows") != attributes.end()) {
            const int v = static_cast<int>(std::stol(attributes.at("flash_min_rows")));
            if (v > 0) flash_min_rows_ = v;
        }
        if (attributes.find("flash_min_wgs") != attributes.end()) {
            const int v = static_cast<int>(std::stol(attributes.at("flash_min_wgs")));
            if (v > 0) flash_min_wgs_ = v;
        }
        if (const char *e = getenv("VKOP_ATTN_FLASH_MIN")) {
            const int v = std::atoi(e);
            if (v > 0) flash_min_rows_ = v;
        }
        if (const char *e = getenv("VKOP_ATTN_FLASH_MIN_WGS")) {
            const int v = std::atoi(e);
            if (v > 0) flash_min_wgs_ = v;
        }
        // CUDA row/flash/paged decode (`cuda_attn=0` or VKOP_ATTN_CUDA=0)
        // keeps the Vulkan row / split / flash route instead. Per-op form is
        // for route-pinned A/B and tests; the env still wins.
        if (attributes.find("cuda_attn") != attributes.end()) {
            cuda_attn_enabled_ =
                static_cast<int>(std::stol(attributes.at("cuda_attn"))) != 0;
        }
        if (const char *e = getenv("VKOP_ATTN_CUDA")) {
            cuda_attn_enabled_ = e[0] != '0';
        }
        // libcuda dbuf fallback for the bf16 cache-less flash. Opt-in:
        // `cuda_fb=1` or VKOP_ATTN_CUDA_FB=1 turns it on, and the device gate
        // still needs VKOP_CUDA_FALLBACK + exportable buffers. The b3 A/B
        // measured it slower than the NVX module end-to-end (per-call import/
        // handoff), so the default stays on NVX; `cuda_fb=0` or
        // VKOP_ATTN_CUDA_FB=0 pins NVX for route-pinned A/B.
        if (attributes.find("cuda_fb") != attributes.end()) {
            cuda_fb_enabled_ =
                static_cast<int>(std::stol(attributes.at("cuda_fb"))) != 0;
        }
        if (const char *e = getenv("VKOP_ATTN_CUDA_FB")) {
            cuda_fb_enabled_ = e[0] != '0';
        }
        // H3 fp8 (E4M3) self-attention quantization contract, emitted by the
        // converter only when the quantization scheme asked for it. This is
        // the ONLY place the fp8 attention route may be selected: an invalid
        // value is rejected here, an absent attribute never routes to it.
        //   attn_quant="fp8row448"  per-row Q/K scales, P on a fixed x448 grid
        //   attn_rot="wht128"       optional normalized WHT of Q/K rows
        if (attributes.find("attn_quant") != attributes.end()) {
            const std::string &v = attributes.at("attn_quant");
            if (v == "fp8row448") {
                attn_quant_ = 1;
            } else if (v == "off" || v == "0") {
                attn_quant_ = 0;
            } else {
                throw std::runtime_error(
                    "Attention: attn_quant='" + v +
                    "' is not a known quantization contract (expected "
                    "fp8row448)");
            }
        }
        if (attributes.find("attn_rot") != attributes.end()) {
            const std::string &v = attributes.at("attn_rot");
            if (v == "wht128") {
                attn_rot_ = 1;
            } else if (v == "off" || v == "0") {
                attn_rot_ = 0;
            } else {
                throw std::runtime_error(
                    "Attention: attn_rot='" + v +
                    "' is not a known rotation (expected wht128)");
            }
        }
        if (attn_rot_ && !attn_quant_) {
            throw std::runtime_error(
                "Attention: attn_rot requires attn_quant");
        }
        if (const char *e = getenv("VKOP_ATTN_QUANT")) {
            // A/B escape hatch: 0 forces the plain bf16 route off the fp8 one.
            if (e[0] == '0') attn_quant_ = 0;
        }
        if (y_flat_ != 0 && !y_seq_major()) {
            throw std::runtime_error(
                "Attention: y_flat requires the Y seq_major layout bit");
        }
    }
    void invalidate_shape_cache() override { y_shape_dirty_ = true; }
    bool has_host_side_effects() const override { return true; }
    // The kernel the last execute() recorded: "row" (attention.comp),
    // "split_kv" (its -DKV_SPLIT pair), "flash" (attention_flash.comp) or
    // "flash_coop8" (attention_flash_coop8.comp). For tests and route logs.
    std::string route_tag() const override { return route_tag_; }
    // The tag plus the split count (0 off the split route): two split_kv
    // recordings with different splits are different kernels to time.
    std::string route_info() const override {
        return std::string(route_tag_) + " splits=" +
               std::to_string(splits_last_) +
               (cuda_fb_last_ ? " fb=1" : "");
    }
    // The INSTANCE answer. The only host work execute() does is the ring head
    // readback (a 1-element int32) — and once the dynamic form is live that
    // readback has moved to refresh_dynamic_params(), which the runtime calls
    // on every round INCLUDING replayed ones. So a replay skips nothing.
    bool did_host_work_last_round() const override {
        // A Metal 4 or CUDA round is encoded on the host.
        if (metal_last_ || cuda_attn_last_) return true;
        return host_work_observed_ ? host_work_last_round_ : !dyn_live_;
    }
    // Replayability. The PC used to carry kv_len / kv_past, both of which grow
    // by one every decode step, so a recorded dispatch was stale the moment it
    // was recorded — measured: replaying it froze the KV cache and the decode
    // loop repeated one token forever.
    //
    // Those values now travel in a per-round parameter SSBO (binding 7) that
    // the host rewrites into the SAME buffer each round, and the dispatch
    // width moves to vkCmdDispatchIndirect over a command in that buffer. A
    // recorded dispatch then names only stable things: constant handles, a
    // constant PC, and a live buffer whose contents this round rewrote. So the
    // answer becomes "no" once the dynamic form has actually run once (which
    // is what proves this op's shader has the binding-7 code path; an older
    // .vkopbin's kernel ignores the field and must keep re-recording).
    //
    // The tiled route's cache form is also indirect now: the recorded flags
    // (flash_last_ / flash_split_last_) let refresh_dynamic_params publish the
    // same route's grid as kv_len moves, so it replays like the row kernel.
    bool recording_changes_per_round() const override {
        return !dyn_live_ || metal_last_ || cuda_attn_last_;
    }

    // The per-round half of the above: refresh the parameter SSBO and the
    // indirect grid for THIS round. Runs on every level of every round,
    // including replayed ones, because a hit segment skips execute().
    //
    // Everything is re-derived from the LIVE input shapes, which the per-level
    // reshape_view pre-pass has already updated for this round: kv_past is the
    // cache's kv axis and kv_new is K's row count. The grid is a pure function
    // of those plus the op attributes, so no host readback is involved (except
    // the ring head, which is a 1-element int32 the driver rewrites).
    bool refresh_dynamic_params(
        const std::vector<std::shared_ptr<core::ITensor>> &inputs,
        const std::vector<std::shared_ptr<core::ITensor>> &outputs) override {
        if (!dyn_live_) {
            return false;
        }
        if (!has_cache_) {
            return refresh_dynamic_params_no_cache(inputs, outputs);
        }
        // inputs: 0=Q, 1=K, 2=V, 3=cache, [4=mask], [5=ring_head]
        if (inputs.size() < 4 || !inputs[1] || !inputs[3]) {
            return false;
        }
        const auto k_shape = inputs[1]->dims();
        const auto c_shape = inputs[3]->dims();
        const auto q_shape = inputs[0]->dims();
        if (c_shape.size() != 5) {
            return false;
        }
        const bool rank3 = k_shape.size() == 3;
        const bool q_sm = q_seq_major();
        const bool k_sm = k_seq_major();
        const int kv_new =
            rank3 ? dim(k_shape, 0)
                  : (k_sm ? dim(k_shape, 1) : dim(k_shape, 2));
        const int kv_past = dim(c_shape, 3);
        const int kv_len = kv_past + kv_new;
        if (kv_new <= 0 || kv_past < 0 || kv_len <= 0) {
            return false;
        }
        const int heads =
            rank3 ? dim(q_shape, 1)
                  : (q_sm ? dim(q_shape, 2) : dim(q_shape, 1));
        const int seq =
            rank3 ? dim(q_shape, 0)
                  : (q_sm ? dim(q_shape, 1) : dim(q_shape, 2));
        const int head_dim = dim(k_shape, static_cast<int>(k_shape.size()) - 1);
        const int kv_heads =
            rank3 ? dim(k_shape, 1)
                  : (k_sm ? dim(k_shape, 2) : dim(k_shape, 1));
        const int batch = rank3 ? 1 : dim(q_shape, 0);
        if (batch <= 0 || heads <= 0 || seq <= 0 || kv_heads <= 0 ||
            head_dim <= 0) {
            return false;
        }
        if (!publish_flat_y(outputs, batch, seq, heads, head_dim)) {
            return false;
        }
        // The tiled route's tile size depends on this round's operand set (a
        // byte operand set has no fallback), so resolve it before planning the
        // grid, exactly as execute() does.
        flash_this_round_set_ = operand_set(inputs);
        int ring_head = 0;
        if (ring_ != 0) {
            const int ridx = find_ring_idx(inputs);
            if (ridx < 0) return false;
            auto ht = core::as_tensor<int>(inputs[ridx]);
            if (!ht || ht->num_elements() < 1) return false;
            if (ht->has_cpu_data()) {
                ring_head = ht->data()[0];
            } else {
                ht->copyToCPU(m_cmdpool_);
                ring_head = ht->at(0);
            }
        }
        // The dispatch width: attention workgroups plus the cache-copy half.
        // Must mirror the route execute() recorded: a replayed segment cannot
        // change kernel, so a tiled round keeps the tiled grid (and its tile
        // size) even when a later kv_len would make execute() pick another
        // route; the kernel reads the round's numbers from RoundState. The
        // same is true of the slice count, which follows kv_len.
        const int cmode = cache_mode(inputs[3]);
        int attn_wgs = 0;
        int state_splits = 0;
        if (flash_last_) {
            const int flash_base_wgs =
                batch * heads * flash_row_tiles(seq, head_dim);
            int ks = 1;
            if (flash_split_last_) {
                ks = flash_splits_for(flash_base_wgs, kv_len);
                if (ks < 1) ks = 1;
                state_splits = ks;
            }
            attn_wgs = flash_base_wgs * ks;
        } else {
            // The partials carry the split count the shader slices tiles
            // with. Same eligibility as execute(): the module gate, rep == 2
            // and an unquantized cache. The head-pair form halves the rows
            // (one workgroup serves both q heads), so its grid is
            // (heads/2)*seq*slices, not heads*seq*slices.
            const bool gqa_pair = split_last_ && gqa_pair_ok() &&
                                  (heads / kv_heads) == 2 && cmode == 0;
            const int base_splits =
                split_last_ ? kv_splits_for(heads * seq, kv_len, gqa_pair) : 0;
            const int splits = split_slices(base_splits, gqa_pair);
            attn_wgs = (gqa_pair ? heads / 2 : heads) * seq *
                       (base_splits > 0 ? base_splits : 1); // batch is 1 with a cache
            state_splits = splits;
            if (split_last_) splits_last_ = splits;
        }
        const auto &cache_dtype = inputs[3]->dtype();
        const int elem_bytes =
            cache_dtype == typeid(int8_t)
                ? 1
                : (cache_dtype == typeid(uint16_t) ? 2 : 4);
        // Mirrors execute(): fresh rows only under the ring, or when present
        // aliases the cache on the split or paged forms.
        const bool fresh_only =
            ring_ != 0 || (split_last_ && inplace_last_) ||
            (paged_ != 0 && inplace_last_);
        const int64_t copy_rows = fresh_only ? kv_new : kv_len;
        const int64_t words = cache_copy_lanes(cmode, kv_heads, head_dim,
                                               elem_bytes, copy_rows);
        const int grid = attn_wgs + static_cast<int>((words + 255) / 256);
        // Publish `present`'s logical shape too. execute() does that
        // (pres->resize(p_shape)) and a replayed segment skips it — without
        // this the driver's feedback() reads the PREVIOUS round's kv_len out of
        // the output shape, so past_len never advances and decode repeats one
        // token forever (measured: "the capital of the capital of ...").
        if (outputs.size() > 1 && outputs[1]) {
            const std::vector<int> p_shape{1, 2, kv_heads, kv_len,
                                           cache_width(cmode, head_dim)};
            dispatch_by_dtype(outputs[1]->dtype(), [&](auto tag) {
                using TT = decltype(tag);
                auto pres = core::as_tensor<TT>(outputs[1]);
                if (!pres) return;
                if (pres->num_elements() != cache_slots(outputs[1], p_shape)) {
                    pres->resize(p_shape);
                } else if (!out_shape_matches(*pres, p_shape)) {
                    pres->reshape_view(p_shape);
                }
            });
        }
        if (paged_ != 0) {
            const int max_pages =
                paged_cap_pages_ > 0 ? paged_cap_pages_ : state_max_pages_;
            if (max_pages < 1 || (kv_len + 63) / 64 > max_pages) return false;
            if (!load_page_table(inputs, kv_len, max_pages)) return false;
            // A replayed segment's recorded state copy and descriptor/BDA
            // bindings name the CURRENT state allocation; growing it here
            // would leave those stale. execute() sized the state for the pool,
            // so capacity changes must re-record (the binding check does).
            if (!state_buf_ || state_max_pages_ < max_pages) return false;
            return publish_state(kv_len, kv_past, ring_head, grid, state_splits,
                                 max_pages);
        }
        if (!state_buf_ || state_max_pages_ < 1) return false;
        return publish_state(kv_len, kv_past, ring_head, grid, state_splits, 1);
    }

  private:
    // (B, H, S, D) -> a 4-element shape check helper.
    static int dim(const std::vector<int> &s, int i) {
        return (i >= 0 && i < static_cast<int>(s.size())) ? s[i] : 1;
    }
    static int dim(const core::ITensor::DimsView &s, int i) {
        return (i >= 0 && i < static_cast<int>(s.size()))
                   ? s[static_cast<size_t>(i)]
                   : 1;
    }
    // Shape equality against a std::vector without allocating a tensor view.
    static bool out_shape_matches(const core::ITensor &t,
                                  const std::vector<int> &want) {
        const auto d = t.dims();
        if (d.size() != want.size()) return false;
        for (size_t i = 0; i < d.size(); ++i)
            if (d[i] != want[i]) return false;
        return true;
    }

    // The logical shape y_flat asks Y to declare: [B,S,H*D] or [S,H*D].
    std::vector<int> flat_y_shape(int batch, int seq, int heads,
                                  int head_dim) const {
        if (y_flat_ == 2) {
            return std::vector<int>{seq, heads * head_dim};
        }
        return std::vector<int>{batch, seq, heads * head_dim};
    }

    // Publish Y's flat shape from a refresh (a replayed segment skips
    // execute()). Returns false when outputs[0] is missing or the shape
    // history says the recording must be rebuilt.
    bool publish_flat_y(const std::vector<std::shared_ptr<core::ITensor>>
                            &outputs,
                        int batch, int seq, int heads, int head_dim) {
        if (y_flat_ == 0) return true;
        if (!y_seq_major() || outputs.empty() || !outputs[0]) return false;
        if (y_flat_ == 2 && batch != 1) return false;
        const std::vector<int> ys = flat_y_shape(batch, seq, heads, head_dim);
        dispatch_by_dtype(outputs[0]->dtype(), [&](auto tag) {
            using TT = decltype(tag);
            auto out = core::as_tensor<TT>(outputs[0]);
            if (!out) return;
            if (out->num_elements() != total_elems(ys)) {
                out->resize(ys);
            } else if (!out_shape_matches(*out, ys)) {
                out->reshape_view(ys);
            }
        });
        const bool changed = y_shape_dirty_ || !y_shape_valid_ ||
                             y_shape_last_ != ys;
        y_shape_last_ = ys;
        y_shape_valid_ = true;
        y_shape_dirty_ = false;
        set_did_host_work_last_round(changed);
        return true;
    }

    // The cache-less half of refresh_dynamic_params(): re-derive this round's
    // kv_len and dispatch grid and republish them into the parameter SSBO.
    //
    // Without a cache there is nothing to append to, so the recorded dispatch
    // is stable exactly when the SHAPES are: kv_len is K's row count, kv_past
    // is 0, there is no ring, and the grid is a pure function of
    // (batch, heads, seq). All of those come from the live shapes the per-level
    // reshape_view pre-pass has already updated, so no readback is involved.
    bool refresh_dynamic_params_no_cache(
        const std::vector<std::shared_ptr<core::ITensor>> &inputs,
        const std::vector<std::shared_ptr<core::ITensor>> &outputs) {
        if (inputs.size() < 3 || !inputs[0] || !inputs[1]) return false;
        const auto q_shape = inputs[0]->dims();
        const auto k_shape = inputs[1]->dims();
        const bool rank3 = q_shape.size() == 3;
        const bool q_sm = q_seq_major();
        const bool k_sm = k_seq_major();
        if (rank3 ? !q_sm : q_shape.size() != 4) return false;
        if (k_shape.size() != q_shape.size()) return false;
        if (rank3 && !k_sm) return false;
        const int heads = rank3 ? dim(q_shape, 1)
                                : (q_sm ? dim(q_shape, 2) : dim(q_shape, 1));
        const int seq = rank3 ? dim(q_shape, 0)
                              : (q_sm ? dim(q_shape, 1) : dim(q_shape, 2));
        const int batch = rank3 ? 1 : dim(q_shape, 0);
        const int kv_len = rank3 ? dim(k_shape, 0)
                                 : (k_sm ? dim(k_shape, 1) : dim(k_shape, 2));
        if (heads <= 0 || seq <= 0 || batch <= 0 || kv_len <= 0) return false;
        const int head_dim = dim(q_shape, static_cast<int>(q_shape.size()) - 1);
        if (!publish_flat_y(outputs, batch, seq, heads, head_dim)) {
            return false;
        }
        // Same reason as execute(): the route planner branches on whether this
        // round is an fp8 operand set, and it must branch on THIS round's
        // answer. The replay-hit path reaches this function without an
        // execute(), so reading the flag execute() left behind would plan one
        // round's grid from another's operands. Inputs are right here.
        flash_this_round_set_ = operand_set(inputs);
        // Mirrors execute()'s cache-less grid exactly: one workgroup per query
        // row and nothing else (the copy half only exists with a cache) -- or,
        // on the tiled route, one per 64-row block of a head.
        const bool flash = flash_route(
            batch, heads, seq, head_dim, half_q(inputs[0]),
            /*cache_quant=*/false,
            /*base_wgs=*/batch * heads * flash_row_tiles(seq, head_dim),
            /*split_ok=*/false, kv_len);
        return publish_state(kv_len, /*kv_past=*/0, /*ring_head=*/0,
                             flash ? batch * heads * flash_row_tiles(seq, head_dim)
                                   : batch * heads * seq,
                             0, 1);
    }

    // Rows a KV SSBO can hold at the packed layout: the buffer is preallocated
    // to the session's max context, so its capacity — not the tensor's logical
    // kv_len — is the row pitch the kernel must use. That is exactly what makes
    // appending cheap: the rows already written never move as kv_len grows.
    // The capacity, not the logical length, is the answer even when the buffer
    // is the smaller of the two: `at_least` is the caller's logical floor, and
    // returning it here would make the kernel address at a pitch the allocation
    // does not have. `elem_bytes` is the element width the shader binds (2 for
    // the fp16 half2 SSBO, 4 for fp32); anything else means the cache is not
    // the same dtype as Q, which the caller rejects before we get here.
    // ---- cache storage formats ----
    // kCacheF8: one E4M3 byte per value. kCacheNv: NVFP4 head-rows, D/2 bytes
    // of E2M1 nibbles + D/16 E4M3 block scales (attention.comp NV_ROW_WORDS),
    // so the tensor's last axis is the 4-bit slot width 9*D/8, not D.
    static constexpr int kCacheF8 = 1;
    static constexpr int kCacheNv = 2;
    static int cache_mode(const std::shared_ptr<core::ITensor> &c) {
        if (!c) return 0;
        if (c->elem_kind() == core::ElemKind::kFloat4E2M1) return kCacheNv;
        // Keyed on the CONTAINER, not the element kind: the converter records
        // an fp8 cache as int8_t storage plus the `cache_scale` attribute, and
        // the loader does not pin kFloat8E4M3FN on the cache tensor (measured
        // by the ring-cache tests, which build the fp8 form exactly that way).
        // A kInt8 element on this container therefore means "the fp8 cache",
        // and a genuine SINT8 cache is not a form this op is given -- the
        // `byte_ops && has_cache` refusal above is what catches a byte Q with
        // a cache, which is the reachable mix-up.
        return c->dtype() == typeid(int8_t) ? kCacheF8 : 0;
    }
    // The cache tensor's last-axis width for head_dim D.
    static int cache_width(int mode, int head_dim) {
        return mode == kCacheNv ? head_dim * 9 / 8 : head_dim;
    }
    // Bytes of one cache row across both K/V and every kv head.
    static int64_t cache_row_bytes(int mode, int kv_heads, int head_dim,
                                   int elem_bytes) {
        const int64_t vals = 2LL * kv_heads * head_dim;
        return mode == kCacheNv ? vals * 9 / 16 : vals * elem_bytes;
    }
    // Lanes of the copy half for `rows` rows: one uint word per lane for the
    // byte/half/float caches, one 64-value quad (8 nibble words + 1 scale
    // word) per lane for NVFP4 (attention.comp copy_cache_nv).
    static int64_t cache_copy_lanes(int mode, int kv_heads, int head_dim,
                                    int elem_bytes, int64_t rows) {
        if (mode == kCacheNv) {
            return 2LL * kv_heads * rows * (head_dim / 64);
        }
        const int elems_per_word = std::max(1, 4 / elem_bytes);
        return 2LL * kv_heads * head_dim * rows / elems_per_word;
    }
    // `present`'s container slot count for its logical shape: 4-bit kinds
    // hold two values per slot (Tensor::resize sizes them by elem_bytes).
    static int64_t cache_slots(const std::shared_ptr<core::ITensor> &t,
                               const std::vector<int> &shape) {
        const int64_t n = total_elems(shape);
        return core::elem_kind_packed(t->elem_kind())
                   ? static_cast<int64_t>(core::elem_bytes(
                         t->elem_kind(), static_cast<size_t>(n)))
                   : n;
    }

    static int row_capacity(const std::shared_ptr<VulkanBuffer> &buf,
                            int elem_bytes, int row_elems, int at_least) {
        if (!buf || elem_bytes <= 0 || row_elems <= 0) {
            return at_least;
        }
        const int64_t rows =
            static_cast<int64_t>(buf->getSize()) / (elem_bytes * row_elems);
        return static_cast<int>(rows > 0 ? rows : at_least);
    }

    void execute(
        const std::vector<std::shared_ptr<core::ITensor>> &inputs,
        const std::vector<std::shared_ptr<core::ITensor>> &outputs) override {
        // Inputs: 0=Q, 1=K, 2=V, then [cache,] [mask].
        metal_last_ = false;
        cuda_attn_last_ = false;
        cuda_fb_last_ = false;
        paged_cap_pages_ = 0;
        const auto q_shape = inputs[0]->dims();
        const auto k_shape = inputs[1]->dims();
        const bool has_cache = has_cache_ != 0;
        // Per-operand layout (seq_layout.comp): each tensor's bit says its
        // [B,S,H,D] vs native [B,H,S,D]. `seq_major` below is "any operand is
        // seq-major" and is only used for the legacy whole-op gates.
        const bool q_sm = q_seq_major();
        const bool k_sm = k_seq_major();
        const bool v_sm = v_seq_major();
        const bool y_sm = y_seq_major();
        const bool seq_major = seq_bits() != 0u;
        if (mixed_seq_major() || v_combined_) {
            // A pre-mask module reads any non-zero seq_major as "all", so a
            // partial mask would mis-address silently there. Checked once for
            // the primary module here; the tiled / split modules are checked
            // as they resolve (they come from the same archive).
            if (!spv_ || spv_len_ == 0) resolve_primary_spv();
            if (mixed_seq_major() &&
                !spv_names({reinterpret_cast<const uint32_t *>(spv_),
                            spv_len_},
                           "seq_layout_bits")) {
                throw std::runtime_error(
                    "Attention: this model's attention shader predates the "
                    "per-operand seq_major layout; reconvert the model.");
            }
            if (v_combined_ &&
                !spv_names({reinterpret_cast<const uint32_t *>(spv_),
                            spv_len_},
                           "seq_v_combined")) {
                throw std::runtime_error(
                    "Attention: v_combined needs shaders built with the "
                    "combined-V addressing (seq_v_combined); reconvert the "
                    "model.");
            }
        }
        // Rank 4 is [B,H,S,D] natively and [B,S,H,D] under seq_major. Under
        // seq_major a rank-3 [S,H,D] (batch 1) is also accepted: that is the
        // vision encoder's form, and it is what the converter's
        // fuse_attention_seq_major leaves behind — it moves this op's read
        // point back past the Transpose(perm=[1,0,2])+Unsqueeze pair, and the
        // tensor those read is the rank-3 one. Addressing is identical to the
        // rank-4 [1,S,H,D] case because the batch term is 0 either way.
        const bool rank3 = q_shape.size() == 3;
        if (rank3 ? !q_sm : q_shape.size() != 4) {
            throw std::runtime_error(
                "Attention: Q and K must be rank-4 [B,H,S,D] / [B,Hkv,kv,D]"
                " (or rank-3 [S,H,D] under seq_major)");
        }
        if (k_shape.size() != q_shape.size()) {
            throw std::runtime_error(
                "Attention: K must have the same rank as Q");
        }
        // Q/K/V shape equality (only read by the h3_self_attention check
        // below): compare the view directly, no per-call vector.
        auto same_shape = [](const core::ITensor::DimsView &a,
                             const core::ITensor::DimsView &b) {
            if (a.size() != b.size()) return false;
            for (size_t i = 0; i < a.size(); ++i) {
                if (a[i] != b[i]) return false;
            }
            return true;
        };
        if (rank3 && !k_sm) {
            throw std::runtime_error(
                "Attention: a rank-3 K needs its seq_major layout bit");
        }
        int batch = rank3 ? 1 : dim(q_shape, 0);
        // Heads/seq trade places with the layout: [B,H,S,D] natively, [B,S,H,D]
        // under that operand's seq_major bit — where the batch axis may be gone
        // entirely. Every axis of Q belongs to exactly one of these cases.
        int heads = rank3 ? dim(q_shape, 1)
                          : (q_sm ? dim(q_shape, 2) : dim(q_shape, 1));
        int seq = rank3 ? dim(q_shape, 0)
                        : (q_sm ? dim(q_shape, 1) : dim(q_shape, 2));
        int head_dim = dim(q_shape, static_cast<int>(q_shape.size()) - 1);
        int kv_heads = rank3 ? dim(k_shape, 1)
                             : (k_sm ? dim(k_shape, 2) : dim(k_shape, 1));
        // Fresh rows: S with a cache, kv without.
        int kv_new = rank3 ? dim(k_shape, 0)
                           : (k_sm ? dim(k_shape, 1) : dim(k_shape, 2));

        if (h3_self_attention_) {
            // Native [B,H,S,D] or the converter's seq_major [B,S,H,D] form;
            // a partial mask would mix layouts on one H3 chain, which the
            // converter never emits and the shape check below assumes away.
            const auto v_shape = inputs[2]->dims();
            const uint32_t bits = seq_bits();
            const bool h3_seq_major = seq_major && bits == 15u;
            if (rank3 || (seq_major && !h3_seq_major) || has_cache ||
                batch <= 0 || heads <= 0 || seq <= 0 || head_dim != 128 ||
                !same_shape(k_shape, q_shape) ||
                !same_shape(v_shape, q_shape)) {
                throw std::runtime_error(
                    "Attention: H3 self-attention requires equal nonempty "
                    "Q/K/V shapes [B,H,S,128] (or [B,S,H,128] with "
                    "seq_major=1)");
            }
        }

        // GQA: kv_heads divides heads; group-contiguous h_kv = h / rep.
        if (kv_heads <= 0 || heads % kv_heads != 0) {
            throw std::runtime_error(
                "Attention: num_heads must be a multiple of num_kv_heads");
        }
        // head_dim caps are the shader's compile-time envelope (MAX_HD, and the
        // half2 store needs an even dim). kv_len is NOT capped: the kernel
        // sweeps the KV row in TILE_KV chunks with a running max/sum, so shared
        // memory no longer scales with the context. A violation is a hard
        // error, never a silent wrong answer.
        if (head_dim <= 0 || head_dim > 256 || (head_dim % 2) != 0) {
            throw std::runtime_error(
                "Attention: head_dim must be even and <= 256");
        }

        // V read as one component of the vision tower's rank-4 qkv tensor
        // [S, C, Hkv, D] — the V third of the Split the converter's
        // fuse_qkv_components folded into this op (it also folds the Transpose
        // and the three Squeezes, which existed only to make that Split a
        // contiguous axis-0 view). Inside a component the rows are Hkv*D apart,
        // so V's row base moves by c*Hkv*D and its step between consecutive
        // positions by (C-1)*Hkv*D: exactly the two PC fields the shader adds.
        // K is NOT a component (it arrives from its RotaryEmbedding's rank-3
        // output), so the score pass keeps the plain kv_step.
        //
        // Only the seq_major, cache-less form is addressable: with a cache the
        // fresh rows are also read at the native pitch by the copy half of the
        // dispatch, and seq_major is the only layout the fold produces. Shapes
        // are checked, not assumed — a wrong C or head count would silently
        // read another component's bytes as V.
        int v_comp_count = 0;
        int v_combined_offset = 0;
        if (v_combined_) {
            if (!v_sm) {
                throw std::runtime_error(
                    "Attention: v_combined requires the V seq_major layout bit");
            }
            const auto v_shape = inputs[2]->dims();
            if (v_shape.size() != 3) {
                throw std::runtime_error(
                    "Attention: v_combined needs a rank-3 [B,S,C_total] V");
            }
            if (v_combined_heads_ != kv_heads ||
                v_combined_head_dim_ != head_dim) {
                throw std::runtime_error(
                    "Attention: v_combined heads/head_dim disagree with K");
            }
            if (v_combined_stride_ <= 0 ||
                v_combined_stride_ != dim(v_shape, 2)) {
                throw std::runtime_error(
                    "Attention: v_combined stride disagrees with V's row width");
            }
            if (v_combined_offset_ < 0 ||
                v_combined_offset_ + kv_heads * head_dim >
                    v_combined_stride_) {
                throw std::runtime_error(
                    "Attention: the v_combined component is outside the row");
            }
            if ((head_dim % 16) != 0 ||
                (v_combined_stride_ % 16) != 0 ||
                (v_combined_offset_ % 16) != 0) {
                throw std::runtime_error(
                    "Attention: v_combined needs head_dim, stride and offset "
                    "multiples of 16 (the vectorized V addressing)");
            }
            if (dim(v_shape, 0) > 0 && dim(v_shape, 0) != batch) {
                throw std::runtime_error(
                    "Attention: the [B,S,C_total] V's batch axis disagrees "
                    "with Q");
            }
            if (dim(v_shape, 1) > 0 && dim(v_shape, 1) != kv_new) {
                throw std::runtime_error(
                    "Attention: the [B,S,C_total] V's seq axis disagrees with K");
            }
            v_combined_offset = v_combined_offset_;
        } else if (v_component_ >= 0) {
            if (!v_sm || has_cache) {
                throw std::runtime_error(
                    "Attention: v_component requires the seq_major, no-cache "
                    "form");
            }
            const auto v_shape = inputs[2]->dims();
            if (v_shape.size() != 4) {
                throw std::runtime_error(
                    "Attention: v_component needs a rank-4 [S,C,Hkv,D] V");
            }
            v_comp_count = dim(v_shape, 1);
            if (v_comp_count <= 0 || v_component_ >= v_comp_count ||
                dim(v_shape, 2) != kv_heads || dim(v_shape, 3) != head_dim) {
                throw std::runtime_error(
                    "Attention: the [S,C,Hkv,D] V does not match the component "
                    "attribute and K's head/dim axes");
            }
            if (dim(v_shape, 0) > 0 && dim(v_shape, 0) != kv_new) {
                throw std::runtime_error(
                    "Attention: the [S,C,Hkv,D] V's seq axis disagrees with K");
            }
        }

        int kv_past = 0;
        int cache_idx = -1;
        if (has_cache) {
            cache_idx = 3;
            if (inputs.size() < 4 || !inputs[3]) {
                throw std::runtime_error(
                    "Attention: has_cache is set but input 3 is not bound");
            }
            const auto c_shape = inputs[3]->dims();
            if (c_shape.size() != 5 || dim(c_shape, 0) != 1 ||
                dim(c_shape, 1) != 2) {
                throw std::runtime_error(
                    "Attention: cache must be rank-5 [1,2,Hkv,kv,D]");
            }
            if (dim(c_shape, 2) != kv_heads ||
                dim(c_shape, 4) !=
                    cache_width(cache_mode(inputs[3]), head_dim)) {
                throw std::runtime_error(
                    "Attention: cache head/dim axes disagree with K");
            }
            if (batch != 1) {
                throw std::runtime_error(
                    "Attention: the KV cache form requires batch == 1");
            }
            if (kv_new != seq) {
                throw std::runtime_error(
                    "Attention: with a cache, K must hold exactly seq rows");
            }
            kv_past = dim(c_shape, 3);
            if (kv_past < 0) {
                throw std::runtime_error("Attention: cache kv dim is unknown");
            }
        }
        const int kv_len = kv_past + kv_new;
        if (kv_len <= 0) {
            throw std::runtime_error("Attention: kv_len must be > 0");
        }
        if (has_cache && outputs.size() < 2) {
            throw std::runtime_error(
                "Attention: the KV cache form needs a present output");
        }
        const int mask_idx = has_cache ? 4 : 3;
        // An int32 tensor in the mask slot is the ring head, not a mask: the
        // converter appends kv_ring_head after the mask, so a graph that has
        // the ring but no additive bias puts it at index 4. The mask is
        // fp16/fp32, the ring head int32, so the dtype tells them apart.
        const bool has_mask = static_cast<int>(inputs.size()) > mask_idx &&
                              inputs[mask_idx] &&
                              inputs[mask_idx]->dtype() != typeid(int);
        // Q/K/V/mask must all be Q's element type: the dispatch below picks ONE
        // T from Q and binds every operand through as_tensor<T>(), which
        // returns null on a mismatch — and bind_ssbo dereferences it, so a
        // graph whose dtype propagation left K or V at another width segfaults
        // here instead of reporting. (That is reachable: an fp8 KV graph whose
        // Quantize/Dequantize pair has been ablated through
        // VKOP_NO_FUSIONS=fuse_kv_cache_append leaves the fp8 bytes flowing
        // into the concat that feeds K.) The cache is deliberately exempt: it
        // has its own dispatch below and may be 1-byte fp8 while Q/K/V stay
        // fp16.
        for (int i = 1; i <= 2; ++i) {
            if (inputs[i] && inputs[i]->dtype() != inputs[0]->dtype()) {
                throw std::runtime_error(
                    std::string("Attention: K/V must have Q's element type — "
                                "K/V at a different width would bind a null "
                                "buffer (Q is ") +
                    core::elem_name(inputs[0]->elem_kind()) + ", K/V is " +
                    core::elem_name(inputs[i]->elem_kind()) + ")");
            }
        }
        // An fp8 operand set (Q/K/V all E4M3, the fp8a8 route) is exempt from
        // the mask-must-match-Q rule below: the bias cannot be E4M3 (it spans
        // 0 .. -65504), so the fp8 kernel takes an fp16 or bf16 mask beside its
        // byte operands. This is the ONE place a mask of a different width is
        // the intended form; every other dtype pairing still throws.
        const bool fp8_ops = fp8_operands(inputs);
        const bool i8_ops = i8_operands(inputs);
        const bool byte_ops = fp8_ops || i8_ops;
        // A byte operand set has NO cache path in either kernel, and the byte
        // dispatch below binds dummies for both cache slots -- so a byte Q with
        // a KV cache would silently compute against the K/V inputs and never
        // read or write the cache (a wrong answer, not an error). Worse, an
        // int8 cache would be classified as an fp8 cache by cache_mode(), which
        // keys on the int8_t container: the two share a byte width and differ
        // only in elem_kind. Neither kernel can serve it, so refuse here rather
        // than dispatch a kernel that writes nothing.
        if (byte_ops && has_cache) {
            throw std::runtime_error(
                std::string("Attention: an ") +
                (fp8_ops ? "fp8 (E4M3)" : "int8 (SINT8)") +
                " Q/K/V cannot be combined with a KV cache -- the byte "
                "cooperative-matrix kernels have no cache path, so the cache "
                "would be silently ignored. Keep the attention's operands in "
                "the activation dtype, or drop the cache.");
        }
        if (has_mask && !byte_ops &&
            inputs[mask_idx]->dtype() != inputs[0]->dtype()) {
            throw std::runtime_error(
                std::string("Attention: the attention bias must have Q's "
                            "element type (Q is ") +
                core::elem_name(inputs[0]->elem_kind()) + ", the bias is " +
                core::elem_name(inputs[mask_idx]->elem_kind()) + ")");
        }
        // The kernel reads the additive bias as one flat [B,S,kv] block,
        // indexed (b*S+s)*kv + j (attention.comp). A per-head [B,H,S,kv]
        // bias, a [1,1,1,kv] row broadcast, or a scalar all read the wrong
        // element — or past the end — and nothing downstream can tell.
        if (has_mask) {
            const size_t want = static_cast<size_t>(batch) *
                                static_cast<size_t>(seq) *
                                static_cast<size_t>(kv_len);
            const size_t got =
                static_cast<size_t>(total_elems(inputs[mask_idx]->dims()));
            if (got != want) {
                throw std::runtime_error(
                    std::string("Attention: the additive bias must be the flat "
                                "[B,S,kv] form the kernel indexes as "
                                "(b*S+s)*kv+j — got ") +
                    std::to_string(got) + " elements, expected " +
                    std::to_string(want));
            }
        }
        // An fp8/fp4 cache rides its own 1-byte container through the graph's
        // Q/DQ pair; this op computes in the Q dtype, so a cache of a different
        // width is a wiring bug, not something to guess a reinterpret for. The
        // one exception is the fp8 cache this op now serves itself (see
        // cache_scale_): there the cache IS E4M3 bytes and the op does the
        // decode/encode inline, so a byte container is what it expects.
        // NVFP4 is the other format this op serves itself: 4-bit E2M1 slots
        // in an int8_t container, told apart from fp8 by the element kind.
        const int cmode = has_cache ? cache_mode(inputs[3]) : 0;
        const bool cache_fp8 = cmode == kCacheF8;
        const bool cache_nv = cmode == kCacheNv;
        if (has_cache && cmode == 0 &&
            inputs[3]->dtype() != inputs[0]->dtype()) {
            throw std::runtime_error(
                "Attention: cache dtype must match Q (quantized caches are "
                "served by the graph's Quantize/Dequantize pair)");
        }
        if ((cache_fp8 || cache_nv) && !(cache_scale_ > 0.0f)) {
            throw std::runtime_error(
                std::string("Attention: an ") + (cache_nv ? "nvfp4" : "fp8") +
                " cache needs a positive `cache_scale`");
        }
        // NVFP4 head-rows are 9*D/16 bytes and a writer lane owns 64 values,
        // so D must be a multiple of 64; the encoder reads 16-bit K/V rows.
        if (cache_nv && ((head_dim % 64) != 0 || !half_q(inputs[0]))) {
            throw std::runtime_error(
                "Attention: an nvfp4 cache needs head_dim % 64 == 0 and a "
                "16-bit (fp16/bf16) activation");
        }
        // The fp8 kernel copies four cache bytes per lane, so a row has to be
        // a whole number of words. Every real head_dim is a multiple of 16.
        if (cache_fp8 && (head_dim % 4) != 0) {
            throw std::runtime_error(
                "Attention: an fp8 cache needs head_dim % 4 == 0");
        }

        // Sliding-window ring. `kv_ring_head` (the int32 input the converter
        // appends after the mask) carries the physical slot of logical row 0;
        // the op is otherwise stateless per dispatch and derives `kv_past` from
        // the cache shape alone. The driver keeps kv_len <= W by shrinking the
        // cache shape before a run that would overflow — so the ring is pure
        // addressing, never a row move, and the preallocated past/present alias
        // stays intact. Read on the host: this is a 1-element int32 metadata
        // input, filled by the driver each round, not a device buffer the
        // shader indexes. Located by dtype (the mask is fp16/fp32, this is
        // int32) so it works whether or not the graph carries a mask.
        int ring = 0;
        int ring_head = 0;
        if (has_cache && ring_ != 0) {
            const int ring_idx = find_ring_idx(inputs);
            if (ring_idx < 0) {
                throw std::runtime_error("Attention: has_ring is set but no "
                                         "int32 kv_ring_head input "
                                         "is bound");
            }
            auto ht = core::as_tensor<int>(inputs[ring_idx]);
            if (!ht || ht->num_elements() < 1) {
                throw std::runtime_error(
                    "Attention: kv_ring_head must be int32 with >= 1 element");
            }
            if (ht->has_cpu_data()) {
                ring_head = ht->data()[0];
            } else {
                ht->copyToCPU(m_cmdpool_);
                ring_head = ht->at(0);
            }
            ring = 1;
        }

        if (paged_ != 0) {
            if (!has_cache) {
                throw std::runtime_error(
                    "Attention: paged=1 requires the KV cache form");
            }
            if (ring_ != 0) {
                throw std::runtime_error(
                    "Attention: paged=1 and has_ring=1 are separate cache "
                    "layouts; use one");
            }
        }

        AttentionPC pc{};
        pc.scale = scale_;
        pc.batch = batch;
        pc.heads = heads;
        pc.kv_heads = kv_heads;
        pc.seq = seq;
        pc.head_dim = head_dim;
        const int rep = heads / kv_heads;
        pc.rep = rep;
        pc.causal = causal_;
        pc.has_mask = has_mask ? 1 : 0;
        pc.mask_causal = mask_causal_;
        pc.has_cache = has_cache ? 1 : 0;
        pc.ring = ring;
        pc.paged = paged_ ? 1 : 0;
        pc.cache_scale = (cache_fp8 || cache_nv) ? cache_scale_ : 1.0f;
        pc.cache_fp8 = cmode; // 0, kCacheF8 or kCacheNv (attention.comp)
        // Encode "all four seq-major" as the legacy 1 so a module built
        // before the per-operand mask (which reads any non-zero as all) still
        // addresses every operand right; a partial mask travels as its bits.
        pc.seq_major = pc_seq_major();
        if (v_combined_) pc.seq_major |= 1 << 16;
        // V's component addressing (0/0 when v_component is off, which leaves
        // the shader's V base and step exactly as they were). For the
        // combined form v_base_extra is the component's element offset inside
        // one row and v_step_extra is C_total - kv_heads*head_dim, so the
        // shader reconstructs the row width as kv_heads*head_dim + v_step_extra.
        if (v_combined_) {
            pc.v_base_extra = v_combined_offset;
            pc.v_step_extra =
                v_combined_stride_ - head_dim * kv_heads;
        } else {
            pc.v_base_extra =
                v_comp_count > 0 ? v_component_ * head_dim * kv_heads : 0;
            pc.v_step_extra =
                v_comp_count > 0 ? (v_comp_count - 1) * head_dim * kv_heads
                                 : 0;
        }

        // The tiled many-row kernel: one workgroup per 64-row block of a head
        // instead of one per query row (see flash_route for what it serves).
        const int rows = batch * heads * seq;
        // Which module the tiled route must resolve, decided BEFORE the route
        // is planned: flash_route and flash_pipeline both branch on it, and
        // they have to agree or the grid and the kernel disagree.
        flash_this_round_set_ = operand_set(inputs);
        const int flash_tile_rows = flash_rows(seq, head_dim);
        const int flash_base_wgs =
            batch * heads * flash_row_tiles(seq, head_dim);
        const bool flash_split_ok = flash_split_possible(
            flash_base_wgs, has_cache, head_dim, kv_len, flash_tile_rows);
        const bool use_flash =
            flash_route(batch, heads, seq, head_dim, half_q(inputs[0]),
                        cmode != 0, flash_base_wgs, flash_split_ok, kv_len);
        // A small tiled grid (16 workgroups on a 15-SM part, say) leaves the
        // SMs idle, so a cache-attached chunk also cuts each row block's KV
        // range into slices; attention.comp's phase 2 folds the partials. This
        // is the same two-phase form as the decode route, on the tiled kernel.
        const int flash_splits =
            (use_flash && flash_split_ok &&
             flash_cache_split_eligible(has_cache, head_dim, flash_base_wgs,
                                        kv_len, flash_tile_rows))
                ? flash_splits_for(flash_base_wgs, kv_len)
                : 0;
        const bool use_flash_split = flash_splits > 1;
        int grid = use_flash
                       ? flash_base_wgs * (use_flash_split ? flash_splits : 1)
                       : rows;
        // Recorded route flags: refresh_dynamic_params keeps publishing the
        // grid of the route this recording was built for.
        flash_last_ = use_flash;
        flash_split_last_ = use_flash_split;
        // Split-KV decode: rows * slices workgroups + a combine pass.
        const bool use_split =
            !use_flash && split_route(rows, head_dim, has_cache,
                                      half_q(inputs[0]));
        split_last_ = use_split;
        route_tag_ = use_flash ? (flash_is_fp8_coop_  ? "flash_fp8_coop"
                                  : flash_is_i8_coop_ ? "flash_i8_coop"
                                  : flash_is_bf16_coop_
                                      ? (flash_bf16_rows_ == 256
                                             ? "flash_bf16_frag_br256"
                                         : flash_bf16_rows_ == 128
                                             ? (flash_bf16_is_frag_
                                                    ? (flash_bf16_bc64_
                                                           ? "flash_bf16_frag_br128_bc64"
                                                           : "flash_bf16_frag_br128")
                                                    : "flash_bf16_coop_br128")
                                             : (flash_bf16_is_frag_
                                                    ? (flash_bf16_bc64_
                                                           ? "flash_bf16_frag_bc64"
                                                           : "flash_bf16_frag")
                                                    : "flash_bf16_coop"))
                                  : flash_is_coop8_  ? "flash_coop8"
                                                     : "flash")
                     : use_split ? "split_kv"
                                 : "row";
        // GQA head-pair form: both q heads of one kv head share a workgroup and
        // one K/V read, so the grid halves (rows/2 per slice). Each workgroup
        // writes its own two rows' slices, so the combine pass sees the same
        // slice count per row as the plain form. The gate is the same one
        // split_pipeline uses to pick the module: planning the merged grid
        // while the plain module runs would dispatch half the workgroups the
        // shader expects.
        const bool gqa_pair =
            use_split && gqa_pair_ok() && rep == 2 && cmode == 0;
        const int base_splits =
            use_split ? kv_splits_for(rows, kv_len, gqa_pair)
                      : 0;
        const int splits =
            use_split ? split_slices(base_splits, gqa_pair) : 0;
        splits_last_ = splits;
        if (use_split) {
            grid = (gqa_pair ? rows / 2 : rows) * base_splits;
            pc.gqa_merge = gqa_pair ? 1 : 0;
            ensure_split_buf(rows, head_dim, split_buf_max_splits(gqa_pair));
        }
        if (use_flash_split) {
            ensure_split_buf(rows, head_dim);
        }
        // Y is written in the [B,S,H,D] order under its own seq_major bit
        // whatever rank Q arrived at, because its bytes land at the rank-4
        // seq-major offset: for rank 3 that is the [1,S,H,D] form the
        // converter's fold hands over (the dropped undo-Transpose's output).
        // Otherwise it is the native rank-4 [B,H,S,D]. Resizing to Q's rank-3
        // shape would declare the wrong dims on that tensor, and the element
        // count can be unchanged, so the shape has to be compared too.
        if (y_flat_ != 0 && !y_sm) {
            throw std::runtime_error(
                "Attention: y_flat requires the Y seq_major layout bit");
        }
        if (y_flat_ == 2 && batch != 1) {
            throw std::runtime_error(
                "Attention: y_flat=2 requires batch == 1");
        }
        std::vector<int> y_shape;
        if (y_flat_ != 0) {
            y_shape = flat_y_shape(batch, seq, heads, head_dim);
        } else {
            y_shape = y_sm
                          ? std::vector<int>{batch, seq, heads, head_dim}
                          : std::vector<int>{batch, heads, seq, head_dim};
        }
        const bool y_relayout = y_sm || rank3 || y_flat_ != 0;
        // The op's only host-side work on the steady-state path is resizing Y
        // to this round's shape (the converter's fuse_attention_flat_output
        // dropped the Reshape that used to do it). Report "no host work" when
        // the shape is the one the last pass published and no shape cache was
        // invalidated, so a segment replay can hit. Anything native (y_flat=0)
        // leaves the base-class answer untouched.
        if (y_flat_ != 0) {
            const bool changed = y_shape_dirty_ || !y_shape_valid_ ||
                                 y_shape_last_ != y_shape;
            y_shape_last_ = y_shape;
            y_shape_valid_ = true;
            y_shape_dirty_ = false;
            set_did_host_work_last_round(changed);
        }
        // ---- byte operand set: the fp8a8 / w8a8 attention routes ----
        // Every operand has its OWN container type here, so this cannot ride the
        // single-T dispatch below: Q/K/V are one byte per element (E4M3 or
        // SINT8, both in an int8_t container), the additive mask keeps the
        // activation dtype (fp16, or bf16), and Y is fp16. Binding Q through
        // as_tensor<uint16_t> would return null and segfault, and binding the
        // mask through as_tensor<int8_t> would read the wrong element -- both
        // silent until they are not.
        //
        // fp8 and int8 share this body because the DIFFERENCE is entirely in
        // the kernel: both bind Q/K/V as int8_t (the container), both take the
        // three dequant factors through `scale` and `cache_scale`, and both
        // write a 16-bit Y. What differs is what the bytes MEAN, which is the
        // module's business, not the binding's.
        if (byte_ops) {
            auto output = core::as_tensor<uint16_t>(outputs[0]);
            if (output->num_elements() != total_elems(y_shape) ||
                (y_relayout && !out_shape_matches(*output, y_shape))) {
                output->resize(y_shape);
            }
            bind_ssbo<uint16_t>(outputs[0], /*is_output=*/true); // 0
            bind_ssbo<int8_t>(inputs[0], /*is_output=*/false);   // 1 (Q)
            bind_ssbo<int8_t>(inputs[1], /*is_output=*/false);   // 2 (K)
            bind_ssbo<int8_t>(inputs[2], /*is_output=*/false);   // 3 (V)
            if (has_mask) {
                // The mask's own width decides the binding: fp16 rides
                // uint16_t, bf16 the same container with the _bf16 module.
                bind_ssbo<uint16_t>(inputs[mask_idx], /*is_output=*/false);
            } else {
                objs_.emplace_back(dummy_buffer_); // 4
            }
            // The three dequant factors. The kernel reads the score factor from
            // `scale` and V's from `cache_scale` (a cache-less byte dispatch
            // never reads that field for anything else), so no PC growth.
            pc.scale = scale_ * q_scale_ * k_scale_;
            pc.cache_scale = v_scale_;
            // Decode (q_len == 1) and multi-row row/flash over fp8 (E4M3)
            // Q/K/V operands: the CUDA kernel's fp8 entry reads the bytes
            // directly and applies the same folded scale factors, so it serves
            // the byte operand shape before the cooperative-matrix flash route
            // (whose tile amortises nothing over one row). A cache beside byte
            // operands was already refused above.
            if (fp8_ops && !has_cache &&
                try_cuda_decode(outputs, pc, rank3, seq_major, has_cache,
                                has_mask, v_comp_count, batch, heads, kv_heads,
                                seq, kv_len, head_dim, kv_past,
                                /*fp8_ops=*/true)) {
                return;
            }
            objs_.emplace_back(dummy_buffer_); // 5 cache_in
            objs_.emplace_back(dummy_buffer_); // 6 cache_out
            dyn_this_round_ = publish_state(kv_len, kv_past, ring_head, grid,
                                            0, 1);
            if (!dyn_this_round_) {
                throw std::runtime_error(
                    "Attention: failed to publish RoundState");
            }
            record_state_copy();
            objs_.emplace_back(
                std::static_pointer_cast<VulkanResource>(state_buf_)); // 7
            objs_.emplace_back(dummy_buffer_); // 8 split partials (unused here)
            objs_.emplace_back(
                std::static_pointer_cast<VulkanResource>(page_view_)); // 9
            if (use_flash) {
                // Dispatch on the BYTE module, never through submit(). submit()
                // binds pipeline_, which the base class built from this op's
                // DEFAULT key -- buffer_attention, a kernel that decodes
                // halves. An int8 (or fp8) operand set handed to it reads the
                // bytes at half density and writes NaN/zeros; measured on this
                // very route: every output was NaN in row 0 and 0 elsewhere.
                // flash_pipe_ is the module flash_pipeline() resolved for THIS
                // operand set, and submit_flash is the only path that binds it
                // (and the only one that chunks a long dispatch by wg_base).
                const bool chunked = submit_flash(
                    &pc, dyn_this_round_, grid, flash_tile_rows, kv_len);
                dyn_live_ = dyn_this_round_ && !chunked;
            } else {
                // flash_route() admitted the byte shape, so use_flash is true
                // unless flash_pipeline() failed to resolve a module. There is
                // no other kernel that can read byte operands, so say what is
                // missing rather than dispatching the row kernel onto bytes.
                throw std::runtime_error(
                    std::string("Attention: an ") +
                    (fp8_ops ? "fp8 (E4M3)" : "int8 (SINT8)") +
                    " Q/K/V needs the " +
                    (fp8_ops ? "fp8" : "int8") +
                    " cooperative-matrix flash module, which this archive or "
                    "device does not provide (key buffer_attention_flash_" +
                    (fp8_ops ? "fp8" : "i8") +
                    "_coop). Reconvert without the byte activations, or drop "
                    "that operand to fp16.");
            }
            return;
        }
        dispatch_by_dtype(inputs[0]->dtype(), [&](auto type_tag) {
            using T = decltype(type_tag);
            auto output = core::as_tensor<T>(outputs[0]);
            if (output->num_elements() != total_elems(y_shape) ||
                (y_relayout && !out_shape_matches(*output, y_shape))) {
                output->resize(y_shape);
            }
            bind_ssbo<T>(outputs[0], /*is_output=*/true); // binding 0
            bind_ssbo<T>(inputs[0], /*is_output=*/false); // binding 1 (Q)
            bind_ssbo<T>(inputs[1], /*is_output=*/false); // binding 2 (K)
            bind_ssbo<T>(inputs[2], /*is_output=*/false); // binding 3 (V)
            if (has_mask) {
                bind_ssbo<T>(inputs[mask_idx], /*is_output=*/false); // 4
            } else {
                objs_.emplace_back(dummy_buffer_);
            }

            if (!has_cache) {
                // H3 fp8 self-attention contract (attn_quant attribute):
                // three ordered launches on the libcuda fallback stream. When
                // the attribute is set an ineligible call throws (fail
                // closed), so this must run before try_cuda_decode.
                if (try_cuda_h3f8(outputs, rank3, seq_major, has_cache,
                                  has_mask, v_comp_count, batch, heads,
                                  kv_heads, seq, kv_len, head_dim, kv_past,
                                  fp16_ == 2 &&
                                      inputs[0]->elem_kind() ==
                                          core::ElemKind::kBFloat16)) {
                    return;
                }
                // Cache-less CUDA row/flash (-fp16 operands; the fp8 operand
                // set was already offered the CUDA path in the byte branch).
                // Only bindings 0..4 exist here, which is all try_cuda_decode
                // reads for the cache-less form; when it declines, the Vulkan
                // path publishes the RoundState below as before.
                if (try_cuda_decode(outputs, pc, rank3, seq_major, has_cache,
                                    has_mask, v_comp_count, batch, heads,
                                    kv_heads, seq, kv_len, head_dim, kv_past)) {
                    return;
                }
                objs_.emplace_back(dummy_buffer_); // binding 5
                objs_.emplace_back(dummy_buffer_); // binding 6
                dyn_this_round_ = publish_state(kv_len, kv_past, ring_head,
                                                grid, 0, 1);
                if (!dyn_this_round_) {
                    throw std::runtime_error(
                        "Attention: failed to publish RoundState");
                }
                record_state_copy();
                objs_.emplace_back(
                    std::static_pointer_cast<VulkanResource>(state_buf_));
                return;
            }
            // The cache is bound as its OWN element type, not the compute
            // dtype: an fp8 cache is E4M3 bytes in an int8_t container while
            // Q/K/V/Y stay fp16, and binding it through as_tensor<T> would
            // return null and then address at the wrong pitch. Everything
            // downstream of the binding (row capacity, the copy grid) is
            // expressed in elements and elem_bytes, so the two cases share
            // one body.
            dispatch_by_dtype(inputs[cache_idx]->dtype(), [&](auto cache_tag) {
                using C = decltype(cache_tag);
                const int row_elems = 2 * kv_heads * head_dim;
                const int elem_bytes = static_cast<int>(sizeof(C));
                // The copy below counts uint words and a word holds
                // 4/elem_bytes elements, so only the cache layouts the shader
                // writes are possible here: the 2-byte packed half2, the
                // 4-byte fp32 and the 1-byte fp8. An 8-byte element would
                // truncate that ratio to 0 and divide by it -- which clang
                // constant-folds in this lambda's int64_t instantiation even
                // though no such dtype reaches here, so state the contract
                // instead.
                if (elem_bytes != 1 && elem_bytes != 2 && elem_bytes != 4) {
                    throw std::runtime_error(
                        "Attention: the fused KV cache path takes a 1-, 2- "
                        "or 4-byte element");
                }
                // cache_in: the history. Its buffer's row capacity is the pitch
                // the previous round wrote at (the same kernel), so read at
                // that.
                auto cbuf =
                    bind_ssbo<C>(inputs[cache_idx], /*is_output=*/false);
                // Capacity in rows: bytes per row over the buffer. NVFP4 rows
                // are not a whole element count of the container, so they go
                // through the byte form (elem_bytes 1, row = its bytes).
                const int cap_eb = cache_nv ? 1 : elem_bytes;
                const int cap_row =
                    cache_nv ? static_cast<int>(cache_row_bytes(
                                   cmode, kv_heads, head_dim, elem_bytes))
                             : row_elems;
                const int src_cap_rows =
                    row_capacity(cbuf, cap_eb, cap_row, kv_past);
                pc.src_stride = src_cap_rows;
                // cache_out: present, logical shape [1,2,Hkv,kv_len,W] with W
                // the format's slot width (D, or 9*D/8 for NVFP4).
                auto pres = core::as_tensor<C>(outputs[1]);
                std::vector<int> p_shape{1, 2, kv_heads, kv_len,
                                         cache_width(cmode, head_dim)};
                if (pres->num_elements() != cache_slots(outputs[1], p_shape)) {
                    pres->resize(p_shape);
                }
                auto pbuf = bind_ssbo<C>(outputs[1], /*is_output=*/true);
                const int dst_cap_rows =
                    row_capacity(pbuf, cap_eb, cap_row, kv_len);
                pc.dst_stride = dst_cap_rows;
                int paged_max_pages = 1;
                if (paged_ != 0) {
                    const int cap_rows = std::min(src_cap_rows, dst_cap_rows);
                    if ((cap_rows % 64) != 0) {
                        throw std::runtime_error(
                            "Attention: paged KV pool capacity (" +
                            std::to_string(cap_rows) +
                            " rows) must be a whole number of 64-row pages");
                    }
                    paged_max_pages = cap_rows / 64;
                    paged_cap_pages_ = paged_max_pages;
                    const int need_pages = (kv_len + 63) / 64;
                    if (paged_max_pages < need_pages) {
                        throw std::runtime_error(
                            "Attention: paged KV pool capacity (" +
                            std::to_string(cap_rows) +
                            " rows = " + std::to_string(paged_max_pages) +
                            " pages) is smaller than kv_len " +
                            std::to_string(kv_len) + " needs (" +
                            std::to_string(need_pages) + " pages)");
                    }
                    if (!load_page_table(inputs, kv_len, paged_max_pages)) {
                        throw std::runtime_error(
                            "Attention: paged KV page table is missing, too "
                            "short, or names an out-of-range page");
                    }
                }
                // `present` may BE the cache: the driver hands past and present
                // one preallocated buffer (Tensor::alias_gpu_buffer), so the
                // history is already where the next round will read it and the
                // copy is pure overhead. Detected from the two bound buffers
                // rather than from an attribute, so the flag and the wiring
                // cannot disagree — same buffer skips the history copy,
                // different buffers runs it. Never an assumption that could
                // yield a silently stale cache.
                pc.inplace = (cbuf && pbuf && cbuf.get() == pbuf.get()) ? 1 : 0;
                if (paged_ != 0 && pc.inplace == 0) {
                    throw std::runtime_error(
                        "Attention: paged KV pool requires present to alias "
                        "past (in-place); the driver must hand both one buffer");
                }
                // Ring invariants: the history must stay put (a ring only
                // rotates the addressing, so past and present have to be one
                // buffer), and the logical window must fit the physical one —
                // the whole point of the shape-shrink protocol is that kv_len
                // never exceeds W.
                if (ring) {
                    if (pc.inplace == 0) {
                        throw std::runtime_error(
                            "Attention: the KV ring requires present to alias "
                            "past (inplace); the driver must hand both one "
                            "buffer");
                    }
                    if (kv_len > pc.src_stride) {
                        throw std::runtime_error(
                            "Attention: KV ring window (kv_len=" +
                            std::to_string(kv_len) +
                            ") exceeds the cache capacity (" +
                            std::to_string(pc.src_stride) + ")");
                    }
                    if (!ring_logged_) {
                        std::fprintf(stderr, "[attn] kv ring active (W=%d%s)\n",
                                     pc.src_stride,
                                     cache_nv ? ", nvfp4" : cache_fp8 ? ", fp8" : "");
                        ring_logged_ = true;
                    }
                }
                // The copy half of the dispatch (cache_copy_lanes): one uint
                // word per lane, and a word holds 4/sizeof(C) elements (2 for
                // the packed fp16 cache, 4 for the fp8 one, 1 for fp32) --
                // dividing by elem_bytes instead would under-dispatch fp32
                // fourfold and over-dispatch fp8 -- or one 64-value quad per
                // lane for NVFP4.
                // Under the ring the history is already in place and only the
                // fresh rows are written — the same rows the kernel's copy
                // covers — so the dispatch is sized to them rather than to the
                // whole window.
                // The split build also skips the history when present aliases
                // the cache (see fresh_rows_only in the shader).
                const bool fresh_only =
                    ring || (use_split && pc.inplace != 0) ||
                    (paged_ != 0 && pc.inplace != 0);
                inplace_last_ = pc.inplace != 0;
                const int64_t copy_rows = fresh_only ? kv_new : kv_len;
                const int64_t words = cache_copy_lanes(
                    cmode, kv_heads, head_dim, elem_bytes, copy_rows);
                grid += static_cast<int>((words + 255) / 256);

                // Publish this round's RoundState + page table into the
                // staging mirror and record the staging -> device copy. The
                // shader and vkCmdDispatchIndirect read the device-local state.
                const int state_splits =
                    use_split ? splits
                              : (use_flash_split ? flash_splits : 0);
                dyn_this_round_ = publish_state(
                    kv_len, kv_past, ring_head, grid, state_splits,
                    paged_ != 0 ? paged_max_pages : 1);
                if (!dyn_this_round_) {
                    throw std::runtime_error(
                        "Attention: failed to publish RoundState");
                }
                record_state_copy();
                objs_.emplace_back(
                    std::static_pointer_cast<VulkanResource>(state_buf_));
            });
        });
        // The cache-less CUDA route returned from inside the dispatch lambda
        // above, which only leaves the lambda -- not execute(). Without this
        // guard the code below reaches the second try_cuda_decode call and
        // launches the whole kernel a second time into the same output
        // (measured on H3: 682 ms vs 372 ms for one launch).
        if (cuda_attn_last_) return;
        // binding 8: the split partials, or a dummy for every other route.
        if (use_split || use_flash_split) {
            objs_.emplace_back(
                std::static_pointer_cast<VulkanResource>(split_buf_));
        } else {
            objs_.emplace_back(dummy_buffer_);
        }
        // binding 9: page table view (offset into the state allocation).
        objs_.emplace_back(
            std::static_pointer_cast<VulkanResource>(page_view_));

        // Metal 4 tensor-op flash attention (core/MetalBridge.mm), encoded
        // on the bridge's Metal queue between two Vulkan submits: self- or
        // KV-cache attention, causal and/or an additive mask, GQA.
        if (try_metal4(outputs, pc, rank3, seq_major, has_cache, has_mask,
                       v_comp_count, batch, heads, kv_heads, seq, kv_len,
                       head_dim, kv_past)) {
            return;
        }
        // Metal 3 SIMT flash attention (core/Metal3Bridge.mm): the same
        // contract in plain MSL 3 compute, for the Macs the tensor-op bridge
        // cannot serve.
        if (try_metal3(outputs, pc, rank3, seq_major, has_cache, has_mask,
                       v_comp_count, batch, heads, kv_heads, seq, kv_len,
                       head_dim, kv_past)) {
            return;
        }
        // Decode (q_len == 1) through the CUDA kernel, when this build embeds
        // it and the device can launch it. Same shape of decision as the Metal
        // route above: a self-contained alternative encoding for the case where
        // the Vulkan kernel is bandwidth-starved.
        if (try_cuda_decode(outputs, pc, rank3, seq_major, has_cache, has_mask,
                            v_comp_count, batch, heads, kv_heads, seq, kv_len,
                            head_dim, kv_past)) {
            return;
        }
        if (use_flash && use_flash_split) {
            submit_flash_split(&pc, grid, rows, flash_splits);
            dyn_live_ = false;
        } else if (use_flash) {
            const bool kv16 =
                !has_cache &&
                prepare_kv16(&pc, inputs[1], inputs[2], seq, kv_past);
            // Both forms take the parsed-indirect path when the state is
            // published: the recorded grid stays valid round to round and
            // refresh_dynamic_params republishes this round's numbers. The
            // cache-less chunking path stays direct (and latches dyn_live off).
            const bool indirect = dyn_this_round_;
            const bool chunked =
                submit_flash(&pc, indirect, grid, flash_tile_rows, kv_len);
            if (dyn_this_round_) {
                dyn_live_ = indirect && !chunked && !kv16;
            }
        } else if (use_split) {
            submit_split(&pc, dyn_this_round_, grid, rows);
            if (dyn_this_round_) {
                dyn_live_ = true;
            }
        } else if (dyn_this_round_) {
            // The grid lives in the device-local state, so the CPU-side widths
            // are moot; dispatch indirectly through the state buffer (BDA when
            // the device supports it and all buffers have addresses, otherwise
            // descriptors).
            if (bda_ready() && bda_table_ready() && fill_bda_table()) {
                submit_bda_indirect(&pc, sizeof(pc), state_buf_->getBuffer(),
                                    16);
            } else {
                submit_indirect(&pc, state_buf_->getBuffer(), 16);
            }
            // From here on the recording is round-invariant, so replay may hit
            // this op's segment. Set AFTER the dispatch: the first recording
            // must not be considered replayable before it exists.
            dyn_live_ = true;
        } else {
            submit(&pc, grid, 1, 1);
        }
    }

    // Whether Q is 16-bit storage (fp16, or a bf16 activation) -- the widths
    // the flash and split-KV routes have modules for. The module follows the
    // op's build: fp16_ == 2 (a bf16 activation) resolves the -DBF16 builds
    // (buffer_attention_flash_bf16 / buffer_attention_split_bf16[_sg]),
    // anything else the _fp16 ones. Operator::onExecute has already refused a
    // bf16 Q on an op built for fp16 (and the reverse), so the two agree.
    static bool half_q(const std::shared_ptr<core::ITensor> &q) {
        return q->dtype() == typeid(uint16_t);
    }

    // ---- tiled many-row route (shaders/buffer/attention_flash.comp) ----
    static constexpr int kFlashRows = 64; // BR in the shipped shader

    // ATTN_BR32 is now the default tile for fp16 storage, head_dim <= 128:
    // 32 query rows per workgroup with 2 rows per lane. The grid and the route
    // gate must agree with whichever module runs, so both go through here
    // rather than through kFlashRows. VKOP_ATTN_BR32=0 is the kill switch.
    // Tile rows for the tiled route. 16 rows (1 per lane) is only worth it for
    // a short query chunk: a 32-row block would compute 16 dead rows, while a
    // long chunk loses more to the doubled grid and the re-read KV.
    int flash_rows(int seq, int head_dim) const {
        // The fp8 kernel hardcodes BR = 64 (four subgroups x 16 rows) and has
        // no 16/32-row variant, so the ATTN_BR32 tilings below -- chosen for
        // the fp16 SIMT module -- would plan twice (or four times) the
        // workgroups that kernel reads. The surplus blocks would walk row
        // ranges past the end of Q and store nothing (the kernel's own
        // `srow < S` guard), so this wastes dispatch rather than corrupting --
        // but on a small decode grid that is most of the dispatch. The flag is
        // set by execute() before every call site.
        // The byte builds each hardcode BR = 4 * their tile rows: 64 for the
        // fp8 and 16x16x32 int8 modules, 32 for the 8x8x32 one. The grid is
        // planned HERE and read by the kernel's own ntr, so planning 64 rows
        // for a 32-row module dispatches half the blocks the shape needs and
        // leaves the rest of the output unwritten (this is exactly how the
        // 8x8 build first failed: correct math, blank rows).
        if (flash_this_round_set_ == OperandSet::kI8) {
            const int tile = flash_i8_tile();
            return tile > 0 ? 4 * tile : kFlashRows;
        }
        if (flash_this_round_set_ == OperandSet::kFp8) return kFlashRows;
        if (fp16_ == 2)
            return head_dim > 128 ? kFlashRows : effective_bf16_br();
        if (fp16_ != 1 || head_dim > 128) return kFlashRows;
        const int mode = attn_simt_mode();
        if (mode == 4) return 16;
        if (mode == 3) return seq <= 16 ? 16 : 32;
        return kFlashRows;
    }
    int flash_row_tiles(int seq, int head_dim) const {
        const int br = flash_rows(seq, head_dim);
        return (seq + br - 1) / br;
    }

    // Whether this problem runs on the tiled kernel. A pure function of the
    // shape and the op's attributes once the pipeline question is settled, so
    // execute() and refresh_dynamic_params() always agree on the grid.
    //   - fp16 storage only (the module is the packed-half2 build);
    //   - head_dim % 16 == 0 and <= 256, built per envelope: the <= 128 module
    //     covers the 16-element Q·Kᵀ stages and a four-word output tile, and
    //     head_dim > 128 takes the -DATTN_HD_MAX=256 module (Qwen3.5-27B's
    //     256) whose output tile and V stage are twice as wide;
    //   - any cache form (fp16, fp8, NVFP4; ring and in-place included) on
    //     the SIMT module; a quantized cache additionally needs that module
    //     to carry the decode (kvq_word: converted with this source) and is
    //     never served by the coop8 / bf16-coop builds, which read fp16 rows.
    //     VKOP_ATTN_FLASH_KVQ=0 keeps quantized caches on the row kernel;
    //   - at least flash_min_rows_ query rows: below that a 64-row block is
    //     mostly padding and the row kernel's one-workgroup-per-row wins
    //     (M5 Max, GQA 16/8, D=128 against a ~1k history: S=32 0.85-0.93x,
    //     S=48 1.22x, S=64 1.3-1.55x, S=128 2.9x);
    //   - at least flash_min_wgs_ row blocks in the grid: each workgroup walks
    //     the whole KV axis serially, so a grid of a few blocks leaves most of
    //     the GPU idle where the row kernel has S*H workgroups to spread
    //     (kv=4096, D=128: 4 blocks 0.49x, 8 blocks 0.9x, 16 blocks 1.6-1.8x).
    // The pipeline is built lazily here; a missing archive key or a driver
    // refusal latches the row kernel for good.
    bool flash_route(int batch, int heads, int seq, int head_dim, bool fp16,
                     bool cache_quant, int base_wgs = 0, bool split_ok = false,
                     int kv_len = 0) {
        // `fp16` is "Q is a 16-bit storage type, or one of the byte operand
        // sets this route now also serves". The byte case is decided here
        // rather than by a second parameter because every caller already has
        // Q's elem_kind; see flash_this_round_set_, which execute() sets before
        // calling.
        const bool fp8 = flash_this_round_set_ == OperandSet::kFp8;
        const bool i8 = flash_this_round_set_ == OperandSet::kI8;
        if (!flash_enabled_ || !(fp16 || fp8 || i8) || head_dim <= 0 ||
            head_dim > 256 || (head_dim % 16) != 0) {
            return false;
        }
        // The two thresholds below (a minimum row count, a minimum grid) are
        // PERFORMANCE judgements: below them the row kernel wins. A byte
        // operand set has no row kernel to win with -- execute() throws rather
        // than reinterpret E4M3/SINT8 bytes on any other route -- so for one
        // the tiled kernel is the only answer that runs,
        // and refusing a decode round on a throughput heuristic turns a slow
        // token into a crash. core/KernelSelect.cpp makes the identical call
        // for the fp8 MatMul (coopmat_fp8_applies: "this route is ALWAYS taken
        // when the device can run it ... a throw on every decode row is not
        // [acceptable]"). So an fp8 set skips both thresholds and is gated
        // only on what the kernel cannot compute.
        if (!fp8 && !i8 && seq < flash_min_rows()) return false;
        // The byte kernels' own shape contract: their Q.K^T walks D in
        // 32-element blocks and their P.V consumes the whole BC = 32 tile as
        // one A fragment.
        if ((fp8 || i8) && ((head_dim % 32) != 0 || head_dim > 128))
            return false;
        if (base_wgs <= 0)
            base_wgs = batch * heads * flash_row_tiles(seq, head_dim);
        // Stash it for the fragment build's shape gate (frag_shape_ok), which
        // is decided inside flash_pipeline -- the same lazy-build path a
        // missing key or a driver refusal lives on, so the two must agree.
        flash_base_wgs_ = base_wgs;
        if (!fp8 && !i8 && base_wgs < flash_min_wgs_) {
            // One workgroup per row block walks the whole KV axis, so a handful
            // of blocks leaves the device idle. A KV split multiplies that grid
            // by ks, and the partial/combine traffic is cheap at these sizes, so
            // let the tiled route take the shape when split brings it up to the
            // threshold. Without split the row kernel still wins.
            if (!split_ok ||
                base_wgs * flash_splits_for(base_wgs, kv_len) <
                    flash_min_wgs_) {
                return false;
            }
        }
        if (cache_quant) {
            static const bool kvq_on = [] {
                const char *e = std::getenv("VKOP_ATTN_FLASH_KVQ");
                return !(e && e[0] == '0');
            }();
            if (!kvq_on) return false;
        }
        if (flash_pipeline(head_dim, flash_rows(seq, head_dim)) == nullptr)
            return false;
        return !cache_quant ||
               (flash_kvq_ && !flash_is_coop8_ && !flash_is_bf16_coop_);
    }

    // Whether this device can run the BF16 16x16x16 cooperative-matrix flash
    // build: the exact capability set MatmulBuffer::try_bf16_w4_coop checks, so
    // the two native-BF16-coopmat routes light up on the same devices (Ada and
    // newer NVIDIA). Read once, like that one's per-device probe.
    bool bf16_coop_device_ok() const {
        if (bf16_coop_caps_ != 0) return bf16_coop_caps_ > 0;
        bool ok = false;
        if (m_dev_ != nullptr && m_dev_->is_support_cooperate_matrix()) {
            const auto &caps = m_dev_->shader_caps();
            ok = caps.shader_bfloat16.enabled &&
                 caps.shader_bfloat16_coopmat.enabled &&
                 caps.vulkan_memory_model.enabled &&
                 m_dev_->device_traits().subgroup_size == 32 &&
                 m_dev_->supports_coopmat_bf16_tile(16, 16, 16);
        }
        bf16_coop_caps_ = ok ? 1 : -1;
        return ok;
    }

    // Whether this device can run the -DATTN_FRAG_SOFTMAX build of the same
    // kernel (in-fragment softmax). Everything bf16_coop_device_ok requires,
    // PLUS the three VK_EXT_cooperative_matrix_maintenance1 fragment bits the
    // module's OpCapability set carries (reductions, perElement,
    // conversions). Those are enabled on the logical device by VulkanDevice's
    // feature chain and surfaced as DeviceTraits::coopmat1_fragments; this
    // does NOT accept `coopmat2` in their place, because the conversions
    // capability is maintenance1-only (see vulkan_cm2_compat.hpp). Read once.
    bool bf16_frag_device_ok() const {
        if (bf16_frag_caps_ != 0) return bf16_frag_caps_ > 0;
        const bool ok = bf16_coop_device_ok() && m_dev_ != nullptr &&
                        m_dev_->device_traits().coopmat1_fragments;
        bf16_frag_caps_ = ok ? 1 : -1;
        return ok;
    }

    // The query-row tile the bf16 coopmat flash route will actually resolve:
    // 64 (shipped), 128 or 256. Called during route planning (flash_rows) so
    // the dispatch grid and the kernel agree; flash_pipeline resolves exactly
    // this row count and nothing smaller, so a missing key here means the
    // route falls back to a smaller tile before the grid is planned.
    int effective_bf16_br() const {
        if (!flash_bf16_coop_ || fp16_ != 2 || has_cache_) return kFlashRows;
        if (flash_bf16_br_ <= kFlashRows) return kFlashRows;
        if (!bf16_coop_device_ok()) return kFlashRows;
        const bool frag_dev = bf16_frag_device_ok() && flash_bf16_frag_;
        auto has_key = [this](const char *key, int8_t &memo) {
            if (memo == 0) {
                memo = archive_has_spv(key) ? 1 : -1;
            }
            return memo > 0;
        };
        if (flash_bf16_br_ >= 256 && frag_dev && bf16_br_reject_ != 256 &&
            has_key("buffer_attention_flash_bf16_coop_frag_br256",
                    bf16_key_br256_)) {
            return 256;
        }
        if (flash_bf16_br_ >= 128 && bf16_br_reject_ != 128 &&
            ((frag_dev &&
              (has_key("buffer_attention_flash_bf16_coop_frag_br128",
                       bf16_key_br128_frag_) ||
               (flash_bf16_bc_ == 64 &&
                has_key("buffer_attention_flash_bf16_coop_frag_br128_bc64",
                        bf16_key_br128_frag_bc64_)))) ||
             has_key("buffer_attention_flash_bf16_coop_br128",
                     bf16_key_br128_shared_))) {
            return 128;
        }
        return kFlashRows;
    }

    // Whether this device can run the fp8 E4M3 16x16x32 cooperative-matrix
    // flash build. Same shape of gate as bf16_coop_device_ok, against the fp8
    // features instead: VK_EXT_shader_float8's cooperative-matrix half (the
    // module carries OpCapability Float8CooperativeMatrixEXT, which a device
    // without the extension rejects at pipeline creation), the fp8 tile the
    // kernel is written for, vulkanMemoryModel, and a 32-wide subgroup (the
    // kernel's 4 x 32-lane geometry). Read once, like its sibling.
    bool flash_fp8_device_ok() {
        if (fp8_coop_caps_ != 0) return fp8_coop_caps_ > 0;
        bool ok = false;
        if (m_dev_ != nullptr && m_dev_->is_support_cooperate_matrix()) {
            const auto &caps = m_dev_->shader_caps();
            ok = caps.shader_float8_coopmat.enabled &&
                 m_dev_->device_traits().shader_float8_coopmat &&
                 caps.vulkan_memory_model.enabled &&
                 m_dev_->device_traits().subgroup_size == 32 &&
                 m_dev_->supports_coopmat_fp8_e4m3_tile(16, 16, 32);
        }
        fp8_coop_caps_ = ok ? 1 : -1;
        return ok;
    }

    // Which SINT8 cooperative-matrix tile this device lists, as the build to
    // resolve: 16 (the 16x16x32 build) or 8 (8x8x32), else 0 for none.
    //
    // The gate is the TILE, not the module's capability set. glslang emits
    // OpCapability Float8CooperativeMatrixEXT into every 8-bit cooperative
    // matrix module, INCLUDING a pure-int8 one (measured: a minimal 8x8x32
    // SINT8 probe carries capability 6022 and no float8 instruction), because
    // the extension's capability is how the compiler models an 8-bit element
    // width rather than what the arithmetic is. So scanning the SPIR-V cannot
    // tell an int8 module from an fp8 one, and a device that supports the fp8
    // tile but not the int8 one would accept the module and compute wrongly.
    // supports_coopmat_sint8_tile asks the driver what it actually lists.
    //
    // 16x16 is preferred when both are listed (4x the outputs per MMA, and it
    // halves the workgroup count). A shape the driver does not list must never
    // be dispatched: on Ada the 8x8x32 declaration creates a pipeline and
    // returns zeros.
    // const (and memoized through a mutable counter) because flash_rows() asks
    // during route planning, and that call site is const.
    int flash_i8_tile() const {
        if (i8_coop_caps_ != 0) return i8_coop_caps_ > 0 ? i8_coop_caps_ : 0;
        int tile = 0;
        if (m_dev_ != nullptr && m_dev_->is_support_cooperate_matrix()) {
            const auto &caps = m_dev_->shader_caps();
            if (caps.shader_int8.enabled && caps.vulkan_memory_model.enabled &&
                m_dev_->device_traits().subgroup_size == 32) {
                if (m_dev_->supports_coopmat_sint8_tile(16, 16, 32)) {
                    tile = 16;
                } else if (m_dev_->supports_coopmat_sint8_tile(8, 8, 32)) {
                    tile = 8;
                }
            }
        }
        i8_coop_caps_ = tile > 0 ? tile : -1;
        return tile;
    }

    // Whether Q/K/V are all E4M3 bytes -- the operand set the fp8 cooperative
    // matrix reads. The mask is deliberately NOT part of this test: it keeps the
    // activation dtype (fp16, or bf16 under a bf16 build), because an additive
    // bias spans 0 .. -65504 and cannot be stored in E4M3. A mismatch between
    // Q/K/V and the mask is the normal form here, not an error.
    static bool fp8_operands(const std::vector<std::shared_ptr<core::ITensor>> &in) {
        if (in.size() < 3 || !in[0] || !in[1] || !in[2]) return false;
        const auto k = in[0]->elem_kind();
        if (k != core::ElemKind::kFloat8E4M3FN) return false;
        return in[1]->elem_kind() == k && in[2]->elem_kind() == k;
    }

    // Whether Q/K/V are all SIGNED int8 bytes -- the operand set the SINT8
    // cooperative matrix reads, i.e. the attention half of the w8a8 route.
    //
    // SIGNS MATTER HERE. The int8 container is also how an fp8 cache travels
    // (ElemKind::kFloat8E4M3FN lives in an int8_t tensor) and how a 4-bit
    // payload is staged, so the test is on elem_kind, never on dtype. UINT8
    // (ElemKind::kUInt8) is deliberately NOT accepted: the kernel's grid is
    // symmetric (-127..127) and a [0,255] activation would need a zero-point
    // term the MMA has no room for. A per-tensor zero point of 0 turns a uint8
    // grid into a signed one, but that is the converter's job to prove, not
    // this test's.
    static bool i8_operands(const std::vector<std::shared_ptr<core::ITensor>> &in) {
        if (in.size() < 3 || !in[0] || !in[1] || !in[2]) return false;
        const auto k = in[0]->elem_kind();
        if (k != core::ElemKind::kInt8) return false;
        return in[1]->elem_kind() == k && in[2]->elem_kind() == k;
    }

    // Whether THIS shape is one the fragment build measured ahead on.
    //
    // The old pre-padding policy: the discriminator was the WORKGROUP COUNT,
    // not the KV length. Measured on b3 (16 heads, BR=64, before the STR=17
    // shared-stride padding):
    //
    //   case   wgs  kv-tiles   frag/shared
    //   s16     16      33     0.92x   <- loss before padding
    //   s32     16      33     0.92x   <- loss before padding
    //   s48     16      34     0.92x   <- loss before padding
    //   s64     16      34     0.92x   <- loss before padding
    //   s128    32      36     0.99x   <- flat
    //   s256    64       8     1.04x   <- win
    //   dit     512+    34     1.06x   <- win
    //
    // After the padding (commit 15b295c) the under-filled grids are 0.99-1.00x
    // and the rest 1.03-1.12x, so the gate is OFF by default: every shape the
    // device supports takes the fragment build. `bf16_frag_shape_gate=1` or
    // VKOP_ATTN_BF16_FRAG_GATE=1 re-enables the grid>=32 policy.
    bool frag_shape_ok(int base_wgs) const {
        if (!frag_shape_gate_) return true;
        return base_wgs >= kFragMinWgs;
    }
    // 32 = 2x the largest workgroup count measured at a loss (16). The band
    // between 16 and 32 was not swept (s128, at 32, is flat), so the constant
    // is deliberately conservative rather than tuned.
    static constexpr int kFragMinWgs = 32;

    // The BF16 16x16x16 cooperative-matrix flash build (attention_flash_bf16_
    // coop.comp) serves the cache-less prefill form only: that is the whole DiT
    // Attention of MiniMax-H3 (52 calls at 1080p, no KV cache). The cache form
    // keeps whatever kernel it had (the SIMT flash / row kernel), because the
    // new module does not implement copy_cache.

    // The SIMT tiled kernel is built per head-dim envelope (see ATTN_HD_MAX in
    // attention_flash.comp): the output accumulator is a compile-time register
    // tile and sV is sized by the row width, so the <=128 build stays as lean
    // as it was and a 256-wide model (Qwen3.5-27B) takes its own. The coop8 /
    // bf16-coop builds below have a single fixed envelope and serve only
    // head_dim <= 128, so a wider head_dim skips straight to the SIMT pair.
    // One op instance normally has one head_dim for the life of the graph, but
    // the cache is keyed on the envelope anyway: if a second shape ever asked
    // for the other build, reusing this module would read past its V stage and
    // output tile. flash_pipe_wide_ says which envelope flash_pipe_ is.
    // Opt-in ATTN_FAST SIMT build (shaders/buffer/attention_flash.comp):
    // resident Q, double-buffered K and 16-lane subgroup row reductions. Its
    // 36.25 KB of shared memory fits discrete GPUs but not Apple's 32 KB
    // per-workgroup cap, and the reductions need subgroup_size >= 16.
    // ATTN_SG is the reduction-only subset (20.1 KB), and ATTN_BR32 is the
    // 32-row tile (2 rows per lane) that is now the default for fp16 storage at
    // head_dim <= 128. VKOP_ATTN_BR32=0 is the kill switch; with it set, the
    // SG / FAST experiments can still be selected for A/B.
    // BR32 keeps the shared sRow tree instead of the 16-lane shuffles: the
    // distance-8 step of that butterfly is silently dropped on this Intel
    // (Mesa) part, which halves the row sum and doubles the affected rows
    // (see the reduction note at the top of attention_flash.comp).
    //   0 = shipped build, 1 = ATTN_FAST, 2 = ATTN_SG, 3 = ATTN_BR32,
    //   4 = ATTN_BR16
    static int attn_simt_mode() {
        static const int mode = [] {
            const char *b16 = std::getenv("VKOP_ATTN_BR16");
            if (b16 != nullptr && b16[0] != '\0' && b16[0] != '0') return 4;
            const char *br = std::getenv("VKOP_ATTN_BR32");
            if (br != nullptr && br[0] == '0' && br[1] == '\0') {
                const char *sg = std::getenv("VKOP_ATTN_SG");
                if (sg != nullptr && sg[0] != '\0' && sg[0] != '0') return 2;
                const char *f = std::getenv("VKOP_ATTN_FAST");
                return (f != nullptr && f[0] != '\0' && f[0] != '0') ? 1 : 0;
            }
            return 3;
        }();
        return mode;
    }
    static const char *flash_simt_key(bool bf16_act, int head_dim,
                                      int mode = 0, int rows = 64) {
        if (head_dim > 128) return bf16_act ? "buffer_attention_flash_bf16_hd256"
                                            : "buffer_attention_flash_fp16_hd256";
        if (mode == 1 && !bf16_act) return "buffer_attention_flash_fp16_fast";
        if (mode == 2 && !bf16_act) return "buffer_attention_flash_fp16_sg";
        if ((mode == 3 || mode == 4) && !bf16_act) {
            return rows == 16 ? "buffer_attention_flash_fp16_br16"
                              : "buffer_attention_flash_fp16_br32";
        }
        return bf16_act ? "buffer_attention_flash_bf16"
                        : "buffer_attention_flash_fp16";
    }

    VulkanPipeline *flash_pipeline(int head_dim, int rows) {
        const bool wide = head_dim > 128;
        if (flash_pipe_) {
            if (flash_pipe_wide_ == wide && flash_pipe_rows_ == rows &&
                flash_pipe_set_ == flash_this_round_set_ &&
                (flash_pipe_set_ != OperandSet::kHalf ||
                 flash_pipe_bc64_ == (flash_bf16_bc_ == 64)))
                return flash_pipe_.get();
            // A chunk-size change (or an fp8/fp16 operand switch) swaps the
            // tile build; the descriptor layout is identical, so the existing
            // sets stay valid.
            flash_pipe_.reset();
        }
        if (flash_unavailable_ || m_dev_ == nullptr) return nullptr;
        const bool fp8 = flash_this_round_set_ == OperandSet::kFp8;
        const bool i8 = flash_this_round_set_ == OperandSet::kI8;
        // A wide head_dim cannot use the coop8 / bf16-coop / fp8-coop builds
        // (they all assume the <=128 envelope), so it goes directly to the
        // SIMT pair below.
        const bool use_uab = update_after_bind_ &&
                             m_dev_->is_support_descriptor_update_after_bind();
        // The fp8 (E4M3) cooperative-matrix flash attention -- the attention
        // half of the fp8a8 route. Its operands ARE the bytes, so unlike every
        // other build here it is selected by the Q/K/V element kind rather than
        // by an op attribute: fp8_operands() already proved all three are
        // E4M3. `flash_this_round_set_` is set by execute() before the route is
        // planned, so this test and flash_route()'s agree.
        //
        // The kernel assumes head_dim % 32 == 0 (its Q.K^T walks D in 32-element
        // blocks and its P.V uses the whole BC = 32 tile as one A fragment);
        // the gate below is stricter than flash_route's 16 for that reason.
        if (!wide && fp8 && !has_cache_ && flash_fp8_coop_ &&
            (head_dim % 32) == 0 && flash_fp8_device_ok()) {
            // Two keys for the mask dtype: Q/K/V are E4M3 but the additive bias
            // keeps the activation dtype (fp16 by default, bf16 for the H3
            // domain), and the two decode differently in hardware.
            const char *key = fp16_ == 2 ? "buffer_attention_flash_fp8_coop_bf16"
                                         : "buffer_attention_flash_fp8_coop";
            std::pair<const uint32_t *, uint32_t> bc{nullptr, 0};
            try {
                bc = resolve_spv(key);
            } catch (const std::exception &) {
                // An archive built without the fp8 attention key: fall through
                // to the SIMT kernel, which cannot run an fp8 Q at all -- so
                // flash_route() will refuse the shape and the row kernel (which
                // also cannot) leaves the op to throw. Say so once.
            }
            if (bc.first != nullptr) try {
                require_seq_mask_support(bc, key);
                flash_wg_base_ = spv_names(bc, "wg_base");
                flash_pipe_ = std::make_unique<VulkanPipeline>(
                    m_dev_->getLogicalDevice(), types_, sizeof(AttentionPC),
                    bc.first, static_cast<int>(bc.second), use_uab, 0,
                    pipeline_cache_);
                flash_is_fp8_coop_ = true;
                flash_pipe_wide_ = wide;
                flash_pipe_rows_ = rows;
                flash_pipe_set_ = OperandSet::kFp8;
                return flash_pipe_.get();
            } catch (const std::exception &e) {
                flash_pipe_.reset();
                std::fprintf(stderr,
                             "[vkop] fp8 coopmat tiled Attention (%s) rejected "
                             "(%s)\n",
                             key, e.what());
                flash_is_fp8_coop_ = false;
            }
        }
        flash_is_fp8_coop_ = false;
        // The int8 (SINT8) cooperative-matrix flash attention -- the attention
        // half of the w8a8 route. Selected by Q/K/V's element kind for the same
        // reason as the fp8 branch above: i8_operands() already proved all three
        // are signed bytes, and no other kernel in this family can read them
        // (the row and SIMT kernels decode halves).
        //
        // Same shape gate as fp8 (head_dim % 32 == 0, <= 128) because it is the
        // same tiling, and the SAME absence of a cache path. The tile gate is
        // flash_i8_tile(), which asks the driver rather than the SPIR-V, and it
        // also picks WHICH build: 8x8x32 (ARL) or 16x16x32 (Ada). Both are
        // compiled from one source, and each has its own archive key because
        // dispatching a tile the device does not list returns zeros.
        const int i8_tile = (i8 && !wide && !has_cache_ && flash_i8_coop_ &&
                             (head_dim % 32) == 0)
                                ? flash_i8_tile()
                                : 0;
        if (i8_tile != 0) {
            const char *key =
                i8_tile == 16
                    ? (fp16_ == 2 ? "buffer_attention_flash_i8_coop_16x16x32_bf16"
                                  : "buffer_attention_flash_i8_coop_16x16x32")
                    : (fp16_ == 2 ? "buffer_attention_flash_i8_coop_8x8x32_bf16"
                                  : "buffer_attention_flash_i8_coop_8x8x32");
            std::pair<const uint32_t *, uint32_t> bc{nullptr, 0};
            try {
                bc = resolve_spv(key);
            } catch (const std::exception &) {
                // Archive without the int8 attention key: flash_route() then
                // refuses an int8 shape (no module resolves) and execute()
                // throws with the key named -- same contract as fp8.
            }
            if (bc.first != nullptr) try {
                require_seq_mask_support(bc, key);
                flash_wg_base_ = spv_names(bc, "wg_base");
                flash_pipe_ = std::make_unique<VulkanPipeline>(
                    m_dev_->getLogicalDevice(), types_, sizeof(AttentionPC),
                    bc.first, static_cast<int>(bc.second), use_uab, 0,
                    pipeline_cache_);
                flash_is_i8_coop_ = true;
                flash_pipe_wide_ = wide;
                flash_pipe_rows_ = rows;
                flash_pipe_set_ = OperandSet::kI8;
                return flash_pipe_.get();
            } catch (const std::exception &e) {
                flash_pipe_.reset();
                std::fprintf(stderr,
                             "[vkop] int8 coopmat tiled Attention (%s) rejected "
                             "(%s)\n",
                             key, e.what());
                flash_is_i8_coop_ = false;
            }
        }
        flash_is_i8_coop_ = false;
        // A byte operand set has no answer below this line: every remaining
        // build decodes halves. Returning null here is what makes flash_route()
        // refuse the shape and execute() throw with the missing key named --
        // without it the SIMT module resolves, flash_route() says yes, and the
        // op dispatches a half-operand kernel onto int8/fp8 bytes (silent
        // garbage, and the exact failure the route's throw exists to prevent).
        if (fp8 || i8) return nullptr;
        // Record what the builds below are: every one of them is a HALF-operand
        // kernel, so the next call's cache check must compare against kHalf and
        // not against a byte set this call declined. (Reading the record here
        // is safe because reaching this line means the cache check above did
        // not return, so flash_pipe_ is null and the old value is moot.)
        flash_pipe_set_ = OperandSet::kHalf;
        // NVIDIA's native BF16 cooperative-matrix flash attention. Gated on the
        // same capability set matmul_bf16_w4_coop uses (VK_KHR_cooperative_
        // matrix, VK_KHR_shader_bfloat16 + its coopmat feature, the 16x16x16
        // BF16 x BF16 -> FP32 tile, vulkanMemoryModel, a 32-wide subgroup) plus
        // a bf16 activation (fp16_ == 2) and the archive's key. A missing key
        // or a refused pipeline falls through to the Apple coop8 build and then
        // the SIMT tiled kernel, so a non-supporting device is unaffected.
        if (!wide && flash_bf16_coop_ && fp16_ == 2 && !has_cache_ &&
            bf16_coop_device_ok()) {
            // Two archive keys for one source. The fragment build is a separate
            // module because its OpCapability set is wider (maintenance1's
            // reductions / perElement / conversions), so it can only be handed
            // to a device that enabled those. Prefer it only when the device
            // has them AND the archive carries it; a driver that refuses it
            // falls through to the shared-memory build of the SAME kernel, not
            // to a different algorithm, so the fallback is still the right
            // answer numerically.
            // The tile build is chosen by `rows` (flash_rows ->
            // effective_bf16_br): 64 has the shipped shared + fragment keys,
            // 128 has both, 256 has only the fragment build. The fragment
            // key is preferred only when the device has maintenance1 and the
            // shape gate admits it; the shared build of the SAME tile is the
            // fallback, so the grid never disagrees with the kernel.
            const char *keys[3] = {nullptr, nullptr, nullptr};
            // BC=64 has only the in-fragment builds (the shared-softmax pool
            // would exceed the workgroup limit), at BR=64 and BR=128.
            const bool want_bc64 = flash_bf16_bc_ == 64;
            if (rows == 256) {
                keys[0] = "buffer_attention_flash_bf16_coop_frag_br256";
            } else if (rows == 128) {
                keys[0] = want_bc64
                              ? "buffer_attention_flash_bf16_coop_frag_br128_bc64"
                              : "buffer_attention_flash_bf16_coop_frag_br128";
                keys[1] = want_bc64
                              ? "buffer_attention_flash_bf16_coop_frag_br128"
                              : "buffer_attention_flash_bf16_coop_br128";
                keys[2] = want_bc64
                              ? "buffer_attention_flash_bf16_coop_br128"
                              : nullptr;
            } else if (want_bc64) {
                keys[0] = "buffer_attention_flash_bf16_coop_frag_bc64";
                // Fall back to the shipped BC=32 builds if the bc64 key is
                // absent (archive built without it or an old config).
                keys[1] = "buffer_attention_flash_bf16_coop_frag";
                keys[2] = "buffer_attention_flash_bf16_coop";
            } else {
                keys[0] = "buffer_attention_flash_bf16_coop_frag";
                keys[1] = "buffer_attention_flash_bf16_coop";
            }
            // BR=256 has no shared build, so the shape gate is not applied
            // there: choosing it is already the explicit opt-in.
            const bool frag_ok = bf16_frag_device_ok() && flash_bf16_frag_ &&
                                 (rows == 256 ||
                                  frag_shape_ok(flash_base_wgs_));
            for (int k = 0; k < 3; ++k) {
                if (keys[k] == nullptr) continue;
                const bool is_frag = std::strstr(keys[k], "frag") != nullptr;
                if (is_frag && !frag_ok) continue;
                std::pair<const uint32_t *, uint32_t> bc{nullptr, 0};
                try {
                    bc = resolve_spv(keys[k]);
                } catch (const std::exception &) {
                    // Archive built by an older glslc or without the fragment
                    // build: no key, try the next one.
                    continue;
                }
                if (bc.first == nullptr) continue;
                try {
                    require_seq_mask_support(bc, keys[k]);
                    flash_wg_base_ = spv_names(bc, "wg_base");
                    flash_pipe_ = std::make_unique<VulkanPipeline>(
                        m_dev_->getLogicalDevice(), types_, sizeof(AttentionPC),
                        bc.first, static_cast<int>(bc.second), use_uab, 0,
                        pipeline_cache_);
                    flash_is_bf16_coop_ = true;
                    flash_bf16_is_frag_ = is_frag;
                    flash_bf16_bc64_ =
                        want_bc64 && std::strstr(keys[k], "_bc64") != nullptr;
                    // Record what the pipeline cache check compares: the
                    // REQUESTED BC (not whether the bc64 key resolved), so a
                    // fallback to BC=32 on an archive without the key is
                    // reused instead of rebuilt every call.
                    flash_pipe_bc64_ = want_bc64;
                    flash_bf16_rows_ = rows;
                    flash_pipe_wide_ = wide;
                    flash_pipe_rows_ = rows;
                    return flash_pipe_.get();
                } catch (const std::exception &e) {
                    flash_pipe_.reset();
                    std::fprintf(stderr,
                                 "[vkop] BF16 coopmat tiled Attention (%s) "
                                 "rejected (%s); trying the next build\n",
                                 keys[k], e.what());
                    flash_is_bf16_coop_ = false;
                    flash_bf16_is_frag_ = false;
                    flash_bf16_bc64_ = false;
                    flash_bf16_rows_ = kFlashRows;
                }
            }
            // A BR>64 build the archive advertised but the driver refused:
            // the grid was already planned for `rows`, so this round must
            // not fall through to a 64-row kernel (half the rows would go
            // unwritten). Refuse the tiled route for this round; the latch
            // makes the next round plan the 64-row tile.
            if (rows != kFlashRows) {
                bf16_br_reject_ = rows;
                return nullptr;
            }
        }
        // MoltenVK does not advertise VK_KHR_cooperative_matrix but lowers an
        // 8x8 coopmat to simdgroup_matrix (see matmul_coop8.comp). That is an
        // Apple-GPU capability, so the coopmat build is chosen by device
        // (MoltenVK + vendor 0x106B); a missing key or a refused pipeline
        // falls through to the SIMT tiled kernel.
        // A bf16 activation (fp16_ == 2) takes the -DACT_BF16 build: it
        // stages Q/K/V as fp16 fragments after a power-of-two range scale
        // per Q block / K,V tile (undone on the fp32 scores and on O), so
        // bf16 values past 65504 stay exact to fp16 precision. A model
        // converted before that key existed keeps the SIMT -DBF16 kernel.
        if (!wide && flash_coop8_ &&
            core::device_supports_apple_coop8(m_dev_->device_traits())) {
            std::pair<const uint32_t *, uint32_t> c8{nullptr, 0};
            try {
                c8 = resolve_spv(fp16_ == 2
                                     ? "buffer_attention_flash_coop8_bf16"
                                     : "buffer_attention_flash_coop8");
            } catch (const std::exception &) {
                // A model converted before the key existed: quietly keep
                // the SIMT tiled kernel.
            }
            if (c8.first != nullptr) try {
                require_seq_mask_support(
                    c8, fp16_ == 2 ? "buffer_attention_flash_coop8_bf16"
                                   : "buffer_attention_flash_coop8");
                flash_wg_base_ = spv_names(c8, "wg_base");
                flash_kv16_ = fp16_ == 2 && spv_names(c8, "kv16_flag");
                flash_pipe_ = std::make_unique<VulkanPipeline>(
                    m_dev_->getLogicalDevice(), types_, sizeof(AttentionPC),
                    c8.first, static_cast<int>(c8.second), use_uab, 0,
                    pipeline_cache_);
                flash_is_coop8_ = true;
                return flash_pipe_.get();
            } catch (const std::exception &e) {
                flash_pipe_.reset();
                std::fprintf(stderr,
                             "[vkop] coopmat tiled Attention rejected (%s); "
                             "using the SIMT tiled kernel\n",
                             e.what());
            }
        }
        int smode =
            (fp16_ == 1 && !wide && m_dev_ != nullptr &&
             m_dev_->device_traits().subgroup_size >= 16)
                ? attn_simt_mode()
                : 0;
        // The 32-row module only exists in the <= 128 envelope; its tile size
        // also drives the host grid, so it must never be selected here for a
        // wider head_dim.
        if (smode == 3 && head_dim > 128) smode = 0;
        auto build_simt = [&](const char *key) {
            std::pair<const uint32_t *, uint32_t> s = resolve_spv(key);
            require_seq_mask_support(s, key);
            flash_wg_base_ = spv_names(s, "wg_base");
            flash_kvq_ = spv_names(s, "kvq_word");
            flash_pipe_ = std::make_unique<VulkanPipeline>(
                m_dev_->getLogicalDevice(), types_, sizeof(AttentionPC), s.first,
                static_cast<int>(s.second), use_uab, 0, pipeline_cache_);
            flash_pipe_wide_ = wide;
            flash_pipe_rows_ = rows;
        };
        try {
            build_simt(flash_simt_key(fp16_ == 2, head_dim, smode, rows));
        } catch (const std::exception &e) {
            // ATTN_BR32 changes the tile size, and the host grid is derived
            // from the requested mode; falling back to the 64-row module here
            // would dispatch half the rows. Latch to the row kernel instead.
            if (smode == 1 || smode == 2) {
                // A device or archive that cannot take the experimental build
                // keeps the shipped one; the route is the same kernel.
                try {
                    build_simt(flash_simt_key(fp16_ == 2, head_dim, 0));
                    std::fprintf(stderr,
                                 "[vkop] %s rejected (%s); using the default "
                                 "tiled kernel\n",
                                 smode == 1 ? "ATTN_FAST" : "ATTN_SG", e.what());
                    return flash_pipe_.get();
                } catch (const std::exception &) {
                    // Fall through to the latch below.
                }
            }
            // The key for this head_dim envelope is missing from the archive
            // (a model converted before that build shipped). head_dim is fixed
            // for the life of the op, so this really is the row kernel for
            // this shape; latch it off rather than retry per round.
            flash_unavailable_ = true;
            flash_pipe_.reset();
            std::fprintf(stderr,
                         "[vkop] %s\n[vkop] Attention keeps the row kernel for "
                         "prefill (reconvert to ship the tiled one)\n",
                         e.what());
            return nullptr;
        }
        if (smode != 0)
            std::fprintf(
                stderr, "[vkop] tiled Attention: %s build%s\n",
                smode == 1 ? "ATTN_FAST"
                           : (smode == 2 ? "ATTN_SG"
                                         : (smode == 3 ? "ATTN_BR32"
                                                       : "ATTN_BR16")),
                smode == 1
                    ? " (Q resident, K double-buffered, subgroup row reductions)"
                    : (smode == 2
                           ? " (subgroup row reductions)"
                           : (smode == 3
                                  ? " (32-row tile, 2 rows/lane, shared row "
                                    "reductions)"
                                  : " (16-row tile, 1 row/lane, shared row "
                                    "reductions)")));
        return flash_pipe_.get();
    }

    // ---- tiled KV-split (ATTN_BR32 + FLASH_SPLIT) ---------------------------
    // Phase 1 is the same 32-row kernel, one KV slice per workgroup, writing
    // (m, l, o[D]) to split_buf_; phase 2 is attention.comp's combine. Used
    // only when the tiled grid is too small to fill the device, so the extra
    // pass and the partial traffic stay off the large prefill shapes.
    static bool flash_split_enabled() {
        static const bool on = [] {
            const char *e = std::getenv("VKOP_ATTN_FLASH_SPLIT");
            return !(e != nullptr && e[0] == '0' && e[1] == '\0');
        }();
        return on;
    }

    VulkanPipeline *flash_split_pipeline(int rows) {
        if (flash_split_pipe_ && flash_split_pipe_rows_ == rows) {
            return flash_split_pipe_.get();
        }
        if (flash_split_unavailable_ || m_dev_ == nullptr) return nullptr;
        if (m_dev_->device_traits().subgroup_size < 16) return nullptr;
        flash_split_pipe_.reset();
        flash_split_pipe_rows_ = rows;
        const bool use_uab = update_after_bind_ &&
                             m_dev_->is_support_descriptor_update_after_bind();
        try {
            auto spv = resolve_spv(rows == 16
                                       ? "buffer_attention_flash_fp16_br16_split"
                                       : "buffer_attention_flash_fp16_split");
            require_seq_mask_support(
                spv, rows == 16 ? "buffer_attention_flash_fp16_br16_split"
                                : "buffer_attention_flash_fp16_split");
            flash_split_pipe_ = std::make_unique<VulkanPipeline>(
                m_dev_->getLogicalDevice(), types_, sizeof(AttentionPC),
                spv.first, static_cast<int>(spv.second), use_uab, 0,
                pipeline_cache_);
            return flash_split_pipe_.get();
        } catch (const std::exception &e) {
            flash_split_unavailable_ = true;
            std::fprintf(stderr,
                         "[vkop] tiled Attention KV-split rejected (%s); the "
                         "tiled kernel keeps the full KV range\n",
                         e.what());
            return nullptr;
        }
    }

    // Whether the split module can run this shape at all (no size gate on the
    // grid); the route decision uses it to rescue grids below flash_min_wgs_.
    // Phase 2 (combine_partials in attention.comp) packs several query rows
    // into one workgroup so all 256 lanes work; the grid must match.
    static int combine_rows_per_wg(int head_dim) {
        const int half = head_dim >> 1;
        const int lpr = half <= 32 ? 32 : (half <= 64 ? 64 : 128);
        return 256 / lpr;
    }

    bool flash_split_possible(int base_wgs, bool has_cache, int head_dim,
                              int kv_len, int rows) {
        if (!flash_split_enabled() || !has_cache || fp16_ != 1 ||
            head_dim > 128 || base_wgs <= 0) {
            return false;
        }
        if ((kv_len + 63) / 64 < 4) return false; // nothing to cut
        return flash_split_pipeline(rows) != nullptr &&
               split_pipeline() != nullptr;
    }

    bool flash_cache_split_eligible(bool has_cache, int head_dim, int base_wgs,
                                    int kv_len, int rows) {
        if (!flash_split_possible(base_wgs, has_cache, head_dim, kv_len, rows)) {
            return false;
        }
        // Only when the single-pass grid is genuinely short (half the target);
        // s64 at 32 blocks keeps the single pass, which measured faster there.
        return base_wgs * 2 < split_target_wgs();
    }

    int flash_splits_for(int base_wgs, int kv_len) const {
        const int total_tiles = (kv_len + 63) / 64;
        int ks = (split_target_wgs() + base_wgs - 1) / base_wgs;
        const int max_by_tiles = total_tiles / 2; // >= 2 tiles per slice
        if (ks > max_by_tiles) ks = max_by_tiles;
        if (ks > 64) ks = 64;
        return ks < 2 ? 0 : ks;
    }

    void submit_flash_split(AttentionPC *pc, int grid, int rows, int ks) {
        (void)ks; // slice count travels in RoundState (dyn_kv_splits)
        VulkanPipeline *fp =
            flash_split_pipeline(flash_rows(pc->seq, pc->head_dim));
        VulkanPipeline *sp = split_pipeline();
        if (fp == nullptr || sp == nullptr) return; // gated by eligibility
        if (!flash_split_ds_[m_id_]) {
            flash_split_ds_[m_id_] = fp->allocDescriptorSets();
        }
        fillWriteDescriptorSets(flash_split_ds_[m_id_]);
        fp->updateDescriptorSets(writes_);
        m_cmd_->bind(*fp, flash_split_ds_[m_id_]);
        pc->split_phase = 1;
        pc->wg_base = 0;
        m_cmd_->push_constants(*fp, static_cast<uint32_t>(sizeof(*pc)), pc);
        dispatch_and_record(grid, 1, 1, pc);
        split_buf_->shaderWriteBarrier(m_cmd_->get());
        if (!split_ds_[m_id_]) {
            split_ds_[m_id_] = sp->allocDescriptorSets();
        }
        fillWriteDescriptorSets(split_ds_[m_id_]);
        sp->updateDescriptorSets(writes_);
        m_cmd_->bind(*sp, split_ds_[m_id_]);
        pc->split_phase = 2;
        m_cmd_->push_constants(*sp, static_cast<uint32_t>(sizeof(*pc)), pc);
        const int crpw = combine_rows_per_wg(pc->head_dim);
        dispatch_and_record((rows + crpw - 1) / crpw, 1, 1, pc);
    }

    // Bind / push / dispatch on the tiled module. Same descriptor layout and
    // PC as the row kernel, so objs_ and the PC are reused as built; only the
    // pipeline and its descriptor set differ. Indirect (grid from the
    // parameter SSBO) when the round is on the dynamic form, direct otherwise.
    // Returns whether the dispatch was chunked (direct, this round's grid).
    bool submit_flash(AttentionPC *pc, bool indirect, int grid, int rows,
                      int kv_len = 0) {
        VulkanPipeline *pipe = flash_pipeline(pc->head_dim, rows);
        if (pipe == nullptr) return false;
        if (!flash_ds_[m_id_]) {
            flash_ds_[m_id_] = pipe->allocDescriptorSets();
        }
        fillWriteDescriptorSets(flash_ds_[m_id_]);
        pipe->updateDescriptorSets(writes_);
        // A long attention (MiniMax-H3 at 1080p: ~3.8 s for one layer) is
        // dispatched in chunks of workgroups, each ending its command buffer
        // (segment_break_hook), so no Metal command buffer runs long enough to
        // trip the GPU watchdog (kIOGPUCommandBufferCallbackErrorTimeout).
        // Cost estimate 4*B*H*S*kv*D FLOP at ~8 TFLOP/s; chunk target
        // VKOP_ATTN_CHUNK_MS (default 250, 0 = never chunk).
        pc->wg_base = 0;
        // The dynamic (indirect) form is chunked too, with direct dispatches
        // of this round's grid: kv_len & co. still come from the parameter
        // SSBO the round already wrote.
        if (pc->has_cache == 0 && grid > 1) {
            static const double target_ms = [] {
                const char *e = std::getenv("VKOP_ATTN_CHUNK_MS");
                return e ? std::atof(e) : 250.0;
            }();
            const int est_kv = kv_len > 0 ? kv_len : last_kv_len_;
            const double est_ms = 4.0 * pc->batch * pc->heads *
                                  static_cast<double>(pc->seq) * est_kv *
                                  pc->head_dim / 8.0e9;
            int chunks =
                target_ms > 0 ? static_cast<int>(std::ceil(est_ms / target_ms)) : 1;
            if (chunks > 1 && !flash_wg_base_) {
                // A model whose embedded shader predates the wg_base field
                // would run every chunk from workgroup 0 -- silently wrong.
                // Dispatch it whole (correct; long rounds may hit the
                // watchdog).
                static bool warned = false;
                if (!warned) {
                    warned = true;
                    std::fprintf(stderr,
                                 "[vkop] Attention: this model's flash shader has "
                                 "no wg_base field, so long attention is not "
                                 "chunked; update it with "
                                 "tools/patch_model_shaders.py\n");
                }
                chunks = 1;
            }
            if (chunks > 1) {
                const int per = (grid + chunks - 1) / chunks;
                for (int base = 0; base < grid; base += per) {
                    static const bool nobreak =
                        std::getenv("VKOP_ATTN_CHUNK_NOBREAK") != nullptr;
                    if (base > 0 && !nobreak &&
                        VulkanCommandBuffer::segment_break_hook)
                        VulkanCommandBuffer::segment_break_hook();
                    pc->wg_base = base;
                    m_cmd_->bind(*pipe, flash_ds_[m_id_]);
                    m_cmd_->push_constants(*pipe,
                                           static_cast<uint32_t>(sizeof(*pc)), pc);
                    dispatch_and_record(std::min(per, grid - base), 1, 1, pc);
                }
                pc->wg_base = 0;
                return true;
            }
        }
        m_cmd_->bind(*pipe, flash_ds_[m_id_]);
        m_cmd_->push_constants(*pipe, static_cast<uint32_t>(sizeof(*pc)), pc);
        if (indirect) {
            m_cmd_->dispatch_indirect(state_buf_->getBuffer(), 16);
            if (replay_enabled_) {
                record_fingerprint(pc, 0, 0, 0);
            }
        } else {
            dispatch_and_record(grid, 1, 1, pc);
        }
        return false;
    }

    bool try_metal4(const std::vector<std::shared_ptr<core::ITensor>> &outputs,
                    const AttentionPC &pc, bool rank3, bool seq_major,
                    bool has_cache, bool has_mask, int v_comp_count, int batch,
                    int heads, int kv_heads, int seq, int kv_len, int head_dim,
                    int kv_past) {
        static const int min_rows = [] {
            const char *e = std::getenv("VKOP_METAL4_ATTN_MIN_ROWS");
            return e ? std::atoi(e) : 256;
        }();
        const core::ElemKind ek = outputs[0]->elem_kind();
        const bool half16 = ek == core::ElemKind::kFloat16;
        // seq_major rank 3 is [S,H,D] (batch 1); a rank-3 [B*H,S,D] is not
        // taken. A cache must be the activation's own 16-bit type (no fp8
        // bytes), unrotated (no ring).
        if (!VulkanCommandBuffer::foreign_queue_hook ||
            fp16_ != (half16 ? 1 : 2) ||
            !(half16 || ek == core::ElemKind::kBFloat16) ||
            mixed_seq_major() || (has_cache && seq_major) ||
            (rank3 && !seq_major) || (rank3 && batch != 1) ||
            v_comp_count != 0 || v_combined_ != 0 || pc.paged != 0 ||
            kv_heads <= 0 || heads % kv_heads != 0 ||
            (!has_cache && kv_len != seq) ||
            (has_cache && (pc.cache_fp8 != 0 || pc.ring != 0 || batch != 1 ||
                           pc.dst_stride < kv_len ||
                           (pc.inplace == 0 && pc.src_stride < kv_past))) ||
            seq < min_rows ||
            !metal4::attention_eligible(m_dev_.get(), batch * heads, seq, head_dim)) {
            return false;
        }
        // objs_ = Y, Q, K, V, mask|dummy, cache_in|dummy, cache_out|dummy
        // (bound above).
        auto buf = [&](int i) {
            return std::dynamic_pointer_cast<VulkanBuffer>(objs_[i]);
        };
        const int D = head_dim;
        metal4::Attn a;
        a.y = buf(0);
        a.q = buf(1);
        a.B = batch;
        a.H = heads;
        a.rep = heads / kv_heads;
        a.S = seq;
        a.kv = kv_len;
        a.D = D;
        a.scale = scale_;
        a.half = half16;
        a.causal = causal_ != 0 || mask_causal_ != 0;
        if (has_mask) {
            a.mask = buf(4);
            if (!a.mask) return false;
        }
        a.q_rs = seq_major ? heads * D : D;
        a.q_hs = seq_major ? D : long(seq) * D;
        a.q_bs = long(heads) * seq * D;
        if (has_cache) {
            // present ([2, Hkv, dst_stride, D]) receives the fresh rows (and
            // the history when it is not the past buffer), then serves K/V.
            a.k = a.v = buf(6);
            a.kn = buf(2);
            a.vn = buf(3);
            if (!a.kn || !a.vn) return false;
            if (pc.inplace == 0) {
                a.old = buf(5);
                if (!a.old) return false;
            }
            a.append = true;
            a.Hkv = kv_heads;
            a.past = kv_past;
            a.dcap = pc.dst_stride;
            a.scap = pc.src_stride;
            a.s_rs = (seq_major ? kv_heads * D : D) / 2;
            a.s_hs = (seq_major ? D : seq * D) / 2;
            a.k_rs = D;
            a.k_hs = long(pc.dst_stride) * D;
            a.k_bs = 0;
            a.v_off = long(kv_heads) * pc.dst_stride * D;
        } else {
            a.k = buf(2);
            a.v = buf(3);
            a.k_rs = seq_major ? kv_heads * D : D;
            a.k_hs = seq_major ? D : long(kv_len) * D;
            a.k_bs = long(kv_heads) * kv_len * D;
        }
        if (!a.q || !a.k || !a.v || !a.y) return false;
        VulkanDevice *dev = m_dev_.get();
        VulkanCommandBuffer::foreign_queue_hook(
            [&](VkSemaphore after, uint64_t after_val, VkSemaphore *done,
                uint64_t *done_val) {
                metal4::attention(dev, a, after, after_val, done, done_val);
            });
        // Encoded on the host every round: never replay a segment that
        // assumes it is in the Vulkan recording (did_host_work_last_round).
        metal_last_ = true;
        route_tag_ = "metal4";
        splits_last_ = 0;
        return true;
    }

    // ---- Metal 3 SIMT flash attention (core/Metal3Bridge) ----------------
    // The same contract as try_metal4 in plain MSL 3 compute, for the Macs
    // whose SDK/GPU has no Metal 4 tensor ops: every Intel Mac with an AMD /
    // Intel GPU, and any macOS before 26. A lane group (8 / 16 / 32 threads)
    // owns one query row and runs FA2's online softmax in registers while it
    // streams 32-row K/V tiles; a decode round (S <= 16) splits the kv range
    // across threadgroups -- S = 1 leaves only B*H of them -- and merges the
    // fp32 partials with a combine pass.
    //
    // Shape policy: the Metal 3 build wins where the Vulkan kernel is
    // bandwidth-starved (decode, and the short speculative-verify chunks);
    // prefill keeps the Vulkan tiled kernel unless
    // VKOP_METAL3_ATTN_MAX_ROWS raises the ceiling. VKOP_METAL3=0 / =1 force
    // the route off / on, VKOP_METAL3_ATTN=0 disables the kernels.
    bool try_metal3(const std::vector<std::shared_ptr<core::ITensor>> &outputs,
                    const AttentionPC &pc, bool rank3, bool seq_major,
                    bool has_cache, bool has_mask, int v_comp_count, int batch,
                    int heads, int kv_heads, int seq, int kv_len, int head_dim,
                    int kv_past) {
        static const int mode = [] {
            const char *e = std::getenv("VKOP_METAL3");
            return e ? std::atoi(e) : -1;
        }();
        static const int max_rows = [] {
            const char *e = std::getenv("VKOP_METAL3_ATTN_MAX_ROWS");
            return e ? std::atoi(e) : 16;
        }();
        const core::ElemKind ek = outputs[0]->elem_kind();
        const bool half16 = ek == core::ElemKind::kFloat16;
        // An fp8 (E4M3 + per-tensor cache_scale) KV cache is implemented and
        // verified (metal3_attn_probe's "cache f8" cases check the decode, the
        // scale folding and the append's encode byte for byte), but this SIMT
        // kernel decodes per load and is ALU bound once a threadgroup carries
        // several query rows, so halving the bytes buys nothing: measured on
        // the 560X with this probe, decode@4k 0.319 vs 0.326 ms for the 16-bit
        // cache (a wash), S = 16 0.984 vs 0.607, S = 64 3.376 vs 2.038. Off by
        // default; VKOP_METAL3_ATTN_F8=1 opts in.
        static const bool f8_cache = [] {
            const char *e = std::getenv("VKOP_METAL3_ATTN_F8");
            return e && e[0] == '1';
        }();
        const bool cache_ok = pc.cache_fp8 == 0 || (pc.cache_fp8 == 1 && f8_cache);
        if (mode == 0 || !VulkanCommandBuffer::foreign_queue_hook) return false;
        // On a device the tensor-op bridge serves, keep its attention (and
        // Vulkan's decode) unless VKOP_METAL3=1 asks for this route: the MSL 3
        // kernel is tuned from the AMD numbers below.
        if (mode < 0 && metal4::supported(m_dev_.get())) return false;
        if (fp16_ != (half16 ? 1 : 2) ||
            !(half16 || ek == core::ElemKind::kBFloat16) ||
            mixed_seq_major() || (has_cache && seq_major) ||
            (rank3 && !seq_major) || (rank3 && batch != 1) ||
            v_comp_count != 0 || v_combined_ != 0 || pc.paged != 0 ||
            kv_heads <= 0 || heads % kv_heads != 0 ||
            (!has_cache && kv_len != seq) ||
            (has_cache && (!cache_ok || pc.ring != 0 || batch != 1 ||
                           pc.dst_stride < kv_len ||
                           (pc.inplace == 0 && pc.src_stride < kv_past))) ||
            seq > max_rows ||
            !metal3::attention_eligible(m_dev_.get(), batch * heads, seq,
                                        head_dim)) {
            return false;
        }
        // objs_ = Y, Q, K, V, mask|dummy, cache_in|dummy, cache_out|dummy
        // (bound above).
        auto buf = [&](int i) {
            return std::dynamic_pointer_cast<VulkanBuffer>(objs_[i]);
        };
        const int D = head_dim;
        metal3::Attn a;
        a.y = buf(0);
        a.q = buf(1);
        a.B = batch;
        a.H = heads;
        a.rep = heads / kv_heads;
        a.S = seq;
        a.kv = kv_len;
        a.D = D;
        a.scale = scale_;
        a.half = half16;
        a.causal = causal_ != 0 || mask_causal_ != 0;
        if (has_mask) {
            a.mask = buf(4);
            if (!a.mask) return false;
        }
        a.q_rs = seq_major ? heads * D : D;
        a.q_hs = seq_major ? D : long(seq) * D;
        a.q_bs = long(heads) * seq * D;
        if (has_cache) {
            // present ([2, Hkv, dst_stride, D]) receives the fresh rows (and
            // the history when it is not the past buffer), then serves K/V.
            a.k = a.v = buf(6);
            a.kn = buf(2);
            a.vn = buf(3);
            if (!a.kn || !a.vn) return false;
            if (pc.inplace == 0) {
                a.old = buf(5);
                if (!a.old) return false;
            }
            a.append = true;
            a.Hkv = kv_heads;
            a.past = kv_past;
            a.dcap = pc.dst_stride;
            a.scap = pc.src_stride;
            // An E4M3 cache: one byte per element, the per-tensor cache_scale
            // as its dequant factor (the Vulkan fp8 cache's contract).
            a.kv_fmt = pc.cache_fp8 == 1 ? 1 : 0;
            a.kv_scale = pc.cache_scale;
            a.s_rs = (seq_major ? kv_heads * D : D) / 2;
            a.s_hs = (seq_major ? D : seq * D) / 2;
            a.k_rs = D;
            a.k_hs = long(pc.dst_stride) * D;
            a.k_bs = 0;
            a.v_off = long(kv_heads) * pc.dst_stride * D;
        } else {
            a.k = buf(2);
            a.v = buf(3);
            a.k_rs = seq_major ? kv_heads * D : D;
            a.k_hs = seq_major ? D : long(kv_len) * D;
            a.k_bs = long(kv_heads) * kv_len * D;
        }
        if (!a.q || !a.k || !a.v || !a.y) return false;
        // The kernel moves NV*2 >= 8 B from every operand base (part * NV
        // elements in), so a view offset that breaks 8 B would fault instead
        // of being slow: refuse it here.
        for (auto *b : {a.q.get(), a.k.get(), a.v.get(), a.y.get(),
                        a.mask.get(), a.kn.get(), a.vn.get(), a.old.get()}) {
            if (b && (b->abs_offset() % 8) != 0) return false;
        }
        VulkanDevice *dev = m_dev_.get();
        VulkanCommandBuffer::foreign_queue_hook(
            [&](VkSemaphore after, uint64_t after_val, VkSemaphore *done,
                uint64_t *done_val) {
                metal3::attention(dev, a, after, after_val, done, done_val);
            });
        // Encoded on the host every round, like try_metal4.
        metal_last_ = true;
        route_tag_ = "metal3";
        splits_last_ = 0;
        return true;
    }

    // ---- H3 fp8 (E4M3) self-attention route ----
    // Contract (converter attribute attn_quant="fp8row448"): only the cache-less
    // bf16 self-attention shape is admitted, and when the attribute is set a
    // call that does not qualify THROWS rather than silently running bf16 --
    // the model's numerics were decided for the E4M3 arithmetic.
    //
    // The route is three ordered launches on the libcuda fallback stream
    // (quant Q/K rows, quant V tile-transposed, attention). Scratch buffers
    // live on this op; the layout is the kernel's private contract
    // (see kernels/attn_flash_h3f8.cu): qb/kb [S][H][D] bytes, vtb
    // [H][D][S_stride], sq/sk [S][H] f32, svt [ceil(S/64)][H] f32.
    bool try_cuda_h3f8(const std::vector<std::shared_ptr<core::ITensor>> &outputs,
                       bool rank3, bool seq_major, bool has_cache,
                       bool has_mask, int v_comp_count, int batch, int heads,
                       int kv_heads, int seq, int kv_len, int head_dim,
                       int kv_past, bool bf16_ops) {
        (void)outputs;
        (void)has_mask;
        if (!attn_quant_) return false;
        // Fail-closed contract gate.
        const auto fail = [&](const char *why) {
            throw std::runtime_error(
                std::string("Attention: attn_quant=fp8row448 requires ") + why);
        };
        if (!bf16_ops) fail("bf16 Q/K/V (fp16 operands are a different route)");
        if (has_cache) fail("no KV cache");
        if (rank3 || !seq_major) fail("seq_major rank-4 [1,S,H,D] operands");
        if (seq != kv_len || kv_past != 0) fail("kv_len == seq (cache-less)");
        if (batch != 1) fail("batch 1");
        if (heads != kv_heads) fail("MHA (Hq == Hkv)");
        if (head_dim != 128) fail("head_dim 128");
        if (v_comp_count != 0 || v_combined_) fail("plain V operand");
        if (causal_ != 0 || mask_causal_ != 0)
            fail("a non-causal mask-free call (causal / mask_causal set)");
        // No extra cuda_fb gate: the quantization contract itself is the
        // opt-in, and attn_h3f8_available() checks VKOP_CUDA_FALLBACK +
        // exportable allocations + the embedded blob.
        if (!cuda::attn_h3f8_available(m_dev_.get()))
            fail("a device with VKOP_CUDA_FALLBACK, exportable allocations and "
                 "the embedded h3f8 blob");
        if (seq <= 0 || heads <= 0) fail("positive seq/heads");
        // Scratch buffers: shared by every Attention op of the process (they
        // are serialized by the full barriers between levels, so one set
        // covers all 52 H3 blocks; per-op copies were 52 x 1.7 GB).
        struct Shared {
            std::weak_ptr<VulkanBuffer> qb, kb, vtb, sq, sk, svt;
            int s = 0;
        };
        static Shared shared;
        const int S_stride = ((seq + 15) / 16) * 16;
        const int ntiles = (seq + 63) / 64;
        const size_t bytes_nd = (size_t)seq * heads * head_dim;
        const size_t bytes_v = (size_t)heads * head_dim * S_stride;
        const size_t bytes_s = (size_t)seq * heads * sizeof(float);
        const size_t bytes_svt = (size_t)ntiles * heads * sizeof(float);
        if (shared.s < seq || shared.qb.expired()) {
            const VkBufferUsageFlags u = STORAGE | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            auto alloc = [&](size_t n) {
                return std::make_shared<VulkanBuffer>(
                    m_dev_, n, u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            };
            // Strong refs live in the op members; the static table only
            // holds weak refs (a weak_ptr assigned from a temporary would
            // expire at once).
            h3f8_qb_ = alloc(bytes_nd);
            h3f8_kb_ = alloc(bytes_nd);
            h3f8_vtb_ = alloc(bytes_v);
            h3f8_sq_ = alloc(bytes_s);
            h3f8_sk_ = alloc(bytes_s);
            h3f8_svt_ = alloc(bytes_svt);
            shared.qb = h3f8_qb_;
            shared.kb = h3f8_kb_;
            shared.vtb = h3f8_vtb_;
            shared.sq = h3f8_sq_;
            shared.sk = h3f8_sk_;
            shared.svt = h3f8_svt_;
            shared.s = seq;
        } else {
            h3f8_qb_ = shared.qb.lock();
            h3f8_kb_ = shared.kb.lock();
            h3f8_vtb_ = shared.vtb.lock();
            h3f8_sq_ = shared.sq.lock();
            h3f8_sk_ = shared.sk.lock();
            h3f8_svt_ = shared.svt.lock();
        }
        if (!h3f8_qb_ || !h3f8_kb_ || !h3f8_vtb_ || !h3f8_sq_ || !h3f8_sk_ ||
            !h3f8_svt_)
            fail("shared scratch buffers");
        auto buf = [&](int i) -> std::shared_ptr<VulkanBuffer> {
            if (i < 0 || static_cast<size_t>(i) >= objs_.size() || !objs_[i])
                return nullptr;
            return std::dynamic_pointer_cast<VulkanBuffer>(objs_[i]);
        };
        cuda::AttnH3F8 a{};
        a.q_buf = buf(1); a.k_buf = buf(2); a.v_buf = buf(3); a.out_buf = buf(0);
        if (!a.q_buf || !a.k_buf || !a.v_buf || !a.out_buf)
            fail("bound Q/K/V/Y buffers");
        a.qb_buf = h3f8_qb_; a.kb_buf = h3f8_kb_; a.vtb_buf = h3f8_vtb_;
        a.sq_buf = h3f8_sq_; a.sk_buf = h3f8_sk_; a.svt_buf = h3f8_svt_;
        a.H = heads; a.S = seq; a.S_stride = S_stride;
        a.scale = scale_;
        a.rot = attn_rot_;
        // The attention launch bakes this round's shape; mark the op as
        // per-round host work so segment replay re-records (same contract as
        // the other CUDA decode routes).
        cuda_attn_last_ = true;
        cuda_fb_last_ = true;
        dyn_live_ = false;
        dyn_this_round_ = false;
        route_tag_ = attn_rot_ ? "cuda_flash_h3f8_rot" : "cuda_flash_h3f8";
        if (!cuda::attn_h3f8_fallback(m_dev_.get(), a, m_cmd_->get())) {
            throw std::runtime_error(
                "Attention: attn_quant=fp8row448: the h3f8 fallback launch "
                "failed");
        }
        set_did_host_work_last_round(true);
        m_cmd_->fullMemoryBarrier();
        splits_last_ = 0;
        return true;
    }

    // ---- decode attention through VK_NV_cuda_kernel_launch ----
    // q_len == 1 over a long history is a GEMV whose whole cost is streaming K
    // and V, and the Vulkan row kernel spends that budget at 50-91 GB/s against
    // a 294 GB/s cold-cache ceiling (measured on b3, L=512..4096). The CUDA
    // kernel serves a KV head's whole GQA group from one workgroup and reaches
    // 90-98% of the ceiling -- 3.3x the row kernel at L=4096.
    //
    // The eligibility is a pure function of the shapes plus the device, so the
    // plan (refresh_dynamic_params) and the recording agree; what moves between
    // rounds is only kv_len, which this kernel takes from the LIVE cache shape.
    //
    // The generalised semantics (see tools/probes/cuda_launch/kernels/
    // attn_decode_f16.cu): row form for q_len == 1 and when `flash=0`; tiled
    // flash form for q_len > 1 (one workgroup per BR-row tile); paged KV pool
    // addressing through the device-local page table; cache-less K/V; E4M3
    // operand (MODE 2) and E4M3 cache (MODE 1) entry points. Fresh K/V rows are
    // ALWAYS read directly from the K_new/V_new inputs (positions >= kv_past),
    // so attention never waits on the cache append; one designated workgroup
    // per kv head writes the fresh rows into the cache/pool for next round.
    // The cache arm therefore requires present == past (pc.inplace): when the
    // two differ the history would have to be copied first, which this kernel
    // does not do (Vulkan keeps that form).
    //
    // The per-round numbers (kv_len, kv_past, splits, qrows, strides, pointers)
    // are baked into the CUDA launch, so a CACHED replay hit with stale
    // arguments would be silently wrong. Every successful launch records a
    // fingerprint of all of them when replay is enabled, so per-op replay only
    // hits when the arguments are byte-identical.
    bool try_cuda_decode(const std::vector<std::shared_ptr<core::ITensor>> &outputs,
                         const AttentionPC &pc, bool rank3, bool seq_major,
                         bool has_cache, bool has_mask, int v_comp_count,
                         int batch, int heads, int kv_heads, int seq,
                         int kv_len, int head_dim, int kv_past,
                         bool fp8_ops = false) {
        if (!cuda_attn_enabled_ || cuda_attn_unavailable_) return false;
        const auto ek = outputs[0]->elem_kind();
        const bool cache_f8 = has_cache && pc.cache_fp8 == kCacheF8;
        // bf16 operands (cache-less flash only): H3's bf16 self-attention,
        // compiled in its own PTX with ATTN_REP=1 (MHA). Everything else
        // follows the fp16 route below.
        const bool bf16_ops = fp16_ == 2 && ek == core::ElemKind::kBFloat16;
        const bool fp16_ops = fp16_ == 1 && ek == core::ElemKind::kFloat16;
        // This route serves batch-1 fp16-operand attention (or E4M3 Q/K/V
        // operands via the fp8 entry points). A rank-3 operand needs seq_major:
        // it is [S,H,D] there, whose addressing is the [1,S,H,D] form. A ring
        // rotates the addressing and an NVFP4 cache changes the row width, so
        // both keep the Vulkan kernel.
        if (!(fp16_ops || bf16_ops) || batch != 1 ||
            (rank3 && !seq_major) || v_comp_count != 0 || ring_ != 0 ||
            pc.ring != 0 || kv_heads <= 0 || heads % kv_heads != 0 ||
            head_dim != 128 || seq <= 0 || kv_len <= 0 || kv_past < 0) {
            return false;
        }
        if (bf16_ops && (has_cache || fp8_ops)) return false;
        if (fp8_ops) {
            // Cache-less E4M3 Q/K/V: K/V hold kv_len rows (kv_new == seq).
            // Combined V is addressed only in MODE 0/1; MODE 2 ignores it.
            if (has_cache || kv_len != seq || v_combined_) {
                return false;
            }
        } else if (has_cache) {
            // The cache arms append fresh rows in place and read history from
            // the same buffer. NVFP4 is a different row layout (Vulkan's).
            if (pc.cache_fp8 != 0 && !cache_f8) return false;
            if (pc.inplace == 0 || pc.src_stride <= 0) return false;
            if (kv_past > pc.src_stride) return false;
            if (v_combined_ && v_combined_stride_ <= 0) return false;
            // CUDA MODE 1 matches the Vulkan kernels' fp8-cache contract:
            // history rows are decoded and multiplied by cache_scale in the
            // kernel, fresh rows are read raw as fp16 for this round (and
            // encoded only when appended), and a.scale/a.vscale carry no
            // cache_scale. That makes S > 1 prefill rounds safe on the same
            // route as S == 1 decode.
            if (pc.paged != 0) {
                if (paged_ == 0) return false;
                if (!page_view_ || !page_view_->hasDeviceAddress()) return false;
                if (!page_view_->getDeviceAddress()) return false;
            } else if (paged_ != 0) {
                return false;
            }
        } else {
            // Cache-less plain fp16 operands (K/V hold kv_len rows).
            if (pc.cache_fp8 != 0 || paged_ != 0 || pc.paged != 0) return false;
            if (kv_past != 0) return false;
            if (v_combined_ && v_combined_stride_ <= 0) return false;
        }
        if ((fp8_ops || cache_f8) &&
            !cuda::attn_decode_fp8_available(m_dev_.get())) {
            return false;
        }
        // The capability/shape gate. Only a missing extension / module is
        // latched off for good: a shape or GQA mismatch (heads/kv_heads vs the
        // compiled ATTN_REP) is a property of this call, not of the device.
        bool nvx_bf16_ok = false;
        bool fb_ok = false;
        if (bf16_ops) {
            const bool nvx_ok = cuda::attn_bf16_eligible(
                m_dev_.get(), heads, kv_heads, kv_len, head_dim);
            nvx_bf16_ok = cuda::attn_flash_bf16_available(m_dev_.get());
            // The dbuf fallback (libcuda, 69632 B smem) can serve the bf16
            // cache-less flash even when the NVX bf16 module is absent; shape
            // gates (D == 128, Hq == Hkv) are shared by both paths.
            const bool fb_shape = head_dim == 128 && heads == kv_heads &&
                                  kv_len > 0 && batch == 1 && !has_cache &&
                                  !fp8_ops && !v_combined_;
            fb_ok = fb_shape && cuda_fb_enabled_ &&
                    cuda::attn_bf16_fallback_available(m_dev_.get());
            if (!nvx_ok && !fb_ok) {
                if (!m_dev_ || !m_dev_->is_support_cuda_kernel_launch()) {
                    cuda_attn_unavailable_ = true;
                }
                return false;
            }
        } else if (!cuda::attn_decode_eligible(m_dev_.get(), heads, kv_heads,
                                               kv_len, head_dim)) {
            if (!m_dev_ || !m_dev_->is_support_cuda_kernel_launch()) {
                cuda_attn_unavailable_ = true;
            }
            return false;
        }
        // bf16 has only the flash entry (no row kernel in its blob). The
        // libcuda fallback also serves the bf16 flash entry (dbuf kernel).
        const bool use_flash =
            bf16_ops ? (flash_enabled_ &&
                        (cuda::attn_flash_bf16_available(m_dev_.get()) ||
                         fb_ok))
                     : (seq > 1 && flash_enabled_ &&
                        cuda::attn_flash_available(m_dev_.get()));
        if (bf16_ops && !use_flash) return false;
        // objs_ = Y, Q, K, V, mask|dummy, [cache_in, cache_out, ..., page view]
        // (bound above; the cache-less call site has only 0..4 bound).
        auto buf = [&](int i) -> std::shared_ptr<VulkanBuffer> {
            if (i < 0 || static_cast<size_t>(i) >= objs_.size() || !objs_[i])
                return nullptr;
            return std::dynamic_pointer_cast<VulkanBuffer>(objs_[i]);
        };
        auto addr = [&](int i) -> VkDeviceAddress {
            auto b = buf(i);
            if (!b || !b->hasDeviceAddress()) return 0;
            return b->getDeviceAddress();
        };
        cuda::AttnDecodeF16 a{};
        a.q = addr(1);
        a.out = addr(0);
        if (!a.q || !a.out) return false;
        a.Hq = heads;
        a.Hkv = kv_heads;
        a.L = kv_len;
        a.D = head_dim;
        a.qrows = seq;
        a.S = seq;
        // mask_causal declares that the bound additive mask IS the standard
        // causal mask (0 at j <= kv_len - seq + s, fp16 min above): the CUDA
        // kernels can apply causality directly (causal limit + tile skip) and
        // skip reading the mask. That is the production graph form (causal=0,
        // mask_causal=1, where the mask is what carries causality); with
        // causal=1 too the declaration is equally valid and the mask is just
        // redundant.
        const bool mask_is_causal = has_mask && mask_causal_ != 0;
        a.causal = (causal_ != 0 || mask_is_causal) ? 1 : 0;
        a.flash = use_flash ? 1 : 0;
        a.bf16 = bf16_ops ? 1 : 0;
        // Per-operand layout strides (shaders/common/seq_layout.comp): a row is
        // D contiguous elements in either [B,H,S,D] or [B,S,H,D]. Fresh K/V
        // row count is `seq` with a cache (kv_past history + fresh rows) and
        // `kv_len` without one.
        const bool q_sm = q_seq_major();
        const bool k_sm = k_seq_major();
        const bool v_sm = v_seq_major();
        const bool y_sm = y_seq_major();
        const int kv_new = has_cache ? seq : kv_len;
        a.q_row_off = q_sm ? heads * head_dim : head_dim;
        a.q_head_off = q_sm ? head_dim : seq * head_dim;
        a.k_row_off = k_sm ? kv_heads * head_dim : head_dim;
        a.k_head_off = k_sm ? head_dim : kv_new * head_dim;
        a.v_row_off = v_sm ? kv_heads * head_dim : head_dim;
        a.v_head_off = v_sm ? head_dim : kv_new * head_dim;
        a.y_row_off = y_sm ? heads * head_dim : head_dim;
        a.y_head_off = y_sm ? head_dim : seq * head_dim;
        a.vnew_stride = v_combined_ ? v_combined_stride_ : 0;
        a.vnew_off = v_combined_ ? v_combined_offset_ : 0;
        if (fp8_ops) {
            // No cache: K and V are the byte operands themselves; k/v are
            // byte pointers with k_row_off/k_head_off strides. MODE 2 has no
            // cache append and no history.
            a.k = addr(2);
            a.v = addr(3);
            if (!a.k || !a.v) return false;
            a.hpitch = head_dim;
            a.knew = a.vnew = 0;
            a.S = 0;
            a.kv_past = 0;
            a.has_cache = 0;
            a.paged = 0;
            a.page = 0;
            a.vnew_stride = 0;
            a.vnew_off = 0;
            a.scale = pc.scale;
            a.vscale = pc.cache_scale;
            a.fp8_operands = 1;
            a.cache_fp8 = 0;
            a.cache_scale = 1.0f;
        } else if (!has_cache) {
            // Cache-less plain fp16: all KV rows come from K/V (knew/vnew),
            // kv_past is 0 and nothing is appended.
            a.k = a.v = 0;
            a.knew = addr(2);
            a.vnew = addr(3);
            if (!a.knew || !a.vnew) return false;
            a.hpitch = 0;
            a.S = kv_len;
            a.kv_past = 0;
            a.has_cache = 0;
            a.paged = 0;
            a.page = 0;
            a.cache_fp8 = 0;
            a.cache_scale = 1.0f;
            a.scale = scale_;
            a.vscale = 1.0f;
        } else {
            // Cache form: present IS the past buffer (pc.inplace), so the cache
            // the fresh rows are appended into is the one attention reads. K
            // and V live in the two halves of the cache's dim-1 axis; paged
            // pools use one base for both halves.
            auto cache = buf(6);
            if (!cache) return false;
            a.k = addr(6);
            if (!a.k) return false;
            if (pc.paged != 0) {
                a.v = a.k; // pool layout: channel selects the half in-kernel
                a.hpitch = 0;
                a.page = page_view_->getDeviceAddress();
                if (!a.page) return false;
                a.paged = 1;
                // The scale/vscale/cache_scale defaults the contiguous arm
                // below applies unconditionally: the paged arm used to leave
                // them zeroed (uniform softmax times vscale 0).
                if (cache_f8) {
                    a.cache_fp8 = 1;
                    a.cache_scale = pc.cache_scale;
                    a.scale = scale_;
                    a.vscale = 1.0f;
                } else {
                    a.cache_fp8 = 0;
                    a.cache_scale = 1.0f;
                    a.scale = scale_;
                    a.vscale = 1.0f;
                }
            } else {
                // `src_stride` is the cache's row CAPACITY in ROWS; the kernel
                // indexes an fp16 cache in ELEMENTS (capacity*D halves) and an
                // fp8 cache in BYTES (capacity*D bytes). Passing the row count
                // would make every head past the first read at a wrong offset.
                const long cap_rows = pc.src_stride;
                a.paged = 0;
                a.page = 0;
                if (cache_f8) {
                    const long hpitch_bytes = cap_rows * head_dim;
                    a.v = a.k +
                          (VkDeviceAddress)((long)kv_heads * hpitch_bytes);
                    a.hpitch = (int)hpitch_bytes;
                    a.cache_fp8 = 1;
                    a.cache_scale = pc.cache_scale;
                    // History decode applies cache_scale in-kernel; fresh rows
                    // are raw fp16 for this round. a.scale/a.vscale stay raw.
                    a.scale = scale_;
                    a.vscale = 1.0f;
                } else {
                    const long hpitch_elems = cap_rows * head_dim;
                    a.v = a.k + (VkDeviceAddress)((long)kv_heads * hpitch_elems *
                                                  (long)sizeof(uint16_t));
                    a.hpitch = (int)hpitch_elems;
                    a.cache_fp8 = 0;
                    a.cache_scale = 1.0f;
                    a.scale = scale_;
                    a.vscale = 1.0f;
                }
            }
            a.knew = addr(2);
            a.vnew = addr(3);
            if (!a.knew || !a.vnew) return false;
            a.kv_past = kv_past;
            a.has_cache = 1;
        }
        // The additive mask [B,S,kv] flat (B == 1), one row of addends per
        // query row, indexed s*L + j by the kernel. A declared-causal mask is
        // redundant with the causal limit the kernel applies itself, so skip
        // the mask loads (saves 32 mask reads + predicates per flash tile and
        // enables the mask-free interior-tile fast path). The mask is only
        // dropped when mask_causal declared it standard causal; with causal_
        // set as well the kernel already applies both the limit and the mask.
        a.mask = 0;
        a.has_mask = 0;
        if (has_mask && mask_causal_ == 0) {
            auto mb = buf(4);
            if (!mb || !mb->hasDeviceAddress()) return false;
            a.mask = mb->getDeviceAddress();
            if (!a.mask) return false;
            a.has_mask = 1;
        }
        // Operand buffers for the libcuda fallback (dmabuf import). Only the
        // cache-less path can take it; NVX ignores these.
        if (!has_cache) {
            a.q_buf = buf(1);
            a.k_buf = buf(2);
            a.v_buf = buf(3);
            a.out_buf = buf(0);
            if (a.has_mask) a.mask_buf = buf(4);
        }
        // The split count fills the device; its partials are device-local and
        // sized per (split, hq, qrow).
        const int br = bf16_ops ? cuda::attn_flash_br_bf16()
                                : use_flash ? cuda::attn_flash_br() : 1;
        const int tiles = use_flash ? (seq + br - 1) / br : seq;
        const int units = kv_heads * (tiles > 0 ? tiles : 1);
        const int sms = device_sm_estimate();
        a.splits = use_flash
                       ? cuda::attn_flash_splits(units, kv_len, sms)
                       : cuda::attn_decode_splits(units, kv_len, sms);
        if (a.splits > 1) {
            const size_t need = (size_t)a.splits * (size_t)heads *
                                (size_t)seq * (size_t)(head_dim + 2) *
                                sizeof(float);
            if (!cuda_attn_part_ || cuda_attn_part_bytes_ < need) {
                cuda_attn_part_ = std::make_shared<VulkanBuffer>(
                    m_dev_, need, STORAGE | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                cuda_attn_part_bytes_ = need;
            }
            if (!cuda_attn_part_ || !cuda_attn_part_->hasDeviceAddress())
                return false;
            a.part = cuda_attn_part_->getDeviceAddress();
            if (!a.part) return false;
            // Per-(hq, qrow) split counters for the fused combine. The kernel's
            // last split resets every counter to 0, so a buffer zeroed once at
            // allocation stays valid across every later launch and replay.
            const size_t cnt_elems = (size_t)heads * (size_t)seq;
            const size_t cnt_bytes = cnt_elems * sizeof(uint32_t);
            if (!cuda_attn_cnt_ || cuda_attn_cnt_bytes_ < cnt_bytes) {
                cuda_attn_cnt_ = std::make_shared<VulkanBuffer>(
                    m_dev_, cnt_bytes,
                    STORAGE | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                if (!cuda_attn_cnt_) return false;
                // Zero the whole counter array once: a fresh device-local
                // buffer holds undefined bytes and a split that bumps a stale
                // large value would never see old == splits-1 (no combine).
                // Borrow a command pool (m_cmd_ is still recording and cannot
                // be submitted here) and wait, as the CUDA GEMM workspace does.
                // Under graph-submit mode the op is recording into the
                // Runtime's shared command buffer, so that buffer is NOT
                // touched: a one-shot command of its own is submitted and
                // waited on, which the driver orders ahead of any later
                // submission.
                auto vkcmdbuf = m_cmd_ && m_cmd_->get()
                                   ? m_cmd_->getCommandPool()
                                   : m_cmdpool_;
                if (!vkcmdbuf) return false;
                VulkanCommandBuffer zero_cmd(vkcmdbuf);
                zero_cmd.begin();
                cuda_attn_cnt_->fillBuffer(zero_cmd.get(), 0, cnt_bytes);
                zero_cmd.end();
                zero_cmd.submit(m_dev_->getComputeQueue());
                zero_cmd.wait();
                cuda_attn_cnt_bytes_ = cnt_bytes;
                // A pool wait inside the round is real host work; report it so
                // any replay/caching layer dirties this round.
                set_did_host_work_last_round(true);
            }
            if (!cuda_attn_cnt_ || !cuda_attn_cnt_->hasDeviceAddress())
                return false;
            a.cnt = cuda_attn_cnt_->getDeviceAddress();
            if (!a.cnt) return false;
        }
        // The paged page table was written by this round's recorded staging
        // copy; a vkCmdPipelineBarrier does not order a CUDA launch after a
        // transfer (same reason the split combine barrier below exists), so
        // put an all-command barrier ahead of the launch.
        if (pc.paged != 0) {
            m_cmd_->fullMemoryBarrier();
        }
        // libcuda fallback (dbuf kernel, 69632 B smem) for the bf16 cache-less
        // flash when splits == 1. Splits > 1 stays on NVX (the dbuf kernel
        // supports it, but the fallback's import path and shape contract are
        // kept to the single-split H3/dit form). When the fallback runs it
        // records nothing into the Vulkan command buffer, so leave the
        // per-op fingerprint empty (never CACHED; see the comment above).
        // When the NVX bf16 module is absent the fallback is the ONLY route:
        // if it declines (or splits > 1, which it does not serve) return false
        // instead of falling through to a no-op attn_decode_f16.
        const bool want_fallback = bf16_ops && cuda_fb_enabled_ && a.splits == 1;
        bool via_fallback = false;
        if (want_fallback) {
            via_fallback =
                cuda::attn_decode_f16_fallback(m_dev_.get(), a, m_cmd_->get());
        }
        if (bf16_ops && !nvx_bf16_ok && !via_fallback) return false;
        if (replay_enabled_ && pc.paged == 0 && !via_fallback) {
            // The CUDA launch bakes every per-round value into its kernel
            // arguments. Fingerprint them exactly so per-op replay only hits
            // when a re-recording would produce the identical launch. A paged
            // launch is deliberately left out: its page table lives in the
            // caller's host-side input data, which a CACHED hit (execute()
            // skipped) would never re-read, so a table change between rounds
            // could replay the old mapping. Recording no fingerprint there
            // makes the op re-record every round instead.
            struct CudaAttnArgs {
                VkDeviceAddress q, k, v, mask, out, part, cnt, knew, vnew,
                    page;
                int Hq, Hkv, L, D, hpitch, S, kv_past, splits, has_mask;
                int has_cache, qrows, q_row_off, q_head_off, k_row_off,
                    k_head_off, v_row_off, v_head_off, y_row_off, y_head_off;
                int causal, paged, flash, fp8_operands, cache_fp8, bf16;
                int vnew_stride, vnew_off;
                float scale, vscale, cache_scale;
            } fp{};
            std::memset(&fp, 0, sizeof(fp));
            fp.q = a.q; fp.k = a.k; fp.v = a.v; fp.mask = a.mask;
            fp.out = a.out; fp.part = a.part; fp.knew = a.knew;
            fp.vnew = a.vnew; fp.page = a.page; fp.cnt = a.cnt;
            fp.Hq = a.Hq; fp.Hkv = a.Hkv; fp.L = a.L; fp.D = a.D;
            fp.hpitch = a.hpitch; fp.S = a.S; fp.kv_past = a.kv_past;
            fp.splits = a.splits; fp.has_mask = a.has_mask;
            fp.has_cache = a.has_cache; fp.qrows = a.qrows;
            fp.q_row_off = a.q_row_off; fp.q_head_off = a.q_head_off;
            fp.k_row_off = a.k_row_off; fp.k_head_off = a.k_head_off;
            fp.v_row_off = a.v_row_off; fp.v_head_off = a.v_head_off;
            fp.y_row_off = a.y_row_off; fp.y_head_off = a.y_head_off;
            fp.causal = a.causal; fp.paged = a.paged; fp.flash = a.flash;
            fp.fp8_operands = a.fp8_operands; fp.cache_fp8 = a.cache_fp8;
            fp.bf16 = a.bf16;
            fp.vnew_stride = a.vnew_stride; fp.vnew_off = a.vnew_off;
            fp.scale = a.scale; fp.vscale = a.vscale;
            fp.cache_scale = a.cache_scale;
            record_fingerprint(&fp, 1, 1, 1, sizeof(fp));
        }
        if (!via_fallback) {
            cuda::attn_decode_f16(m_dev_.get(), a, m_cmd_->get());
        } else {
            set_did_host_work_last_round(true);
        }
        cuda_fb_last_ = via_fallback;
        m_cmd_->fullMemoryBarrier();
        cuda_attn_last_ = true;
        // The CUDA launch bakes this round's numbers; there is no RoundState
        // refresh for a CACHED replay to carry, so latch the dynamic form off
        // and let did_host_work_last_round / recording_changes_per_round mark
        // the op per-round (segment replay re-records it).
        dyn_live_ = false;
        dyn_this_round_ = false;
        const bool fp8_entry = fp8_ops || cache_f8;
        if (bf16_ops) {
            route_tag_ = "cuda_flash_bf16";
        } else if (seq == 1) {
            route_tag_ = fp8_entry ? "cuda_decode_fp8" : "cuda_decode";
        } else if (use_flash) {
            route_tag_ = fp8_entry ? "cuda_flash_fp8" : "cuda_flash";
        } else {
            route_tag_ = fp8_entry ? "cuda_row_fp8" : "cuda_row";
        }
        splits_last_ = a.splits > 1 ? a.splits : 0;
        return true;
    }

    // How many workgroups the split should aim the grid at: the driver-
    // reported SM count (VK_NV_shader_sm_builtins; b3 48, L20 92), else 48
    // (b3, where the split was measured). VKOP_CUDA_ATTN_SMS still overrides
    // for A/B runs. Too high only adds combine traffic (one pass over Hq*D
    // floats) and too low leaves SMs idle, so an approximate count is not a
    // correctness risk either way.
    int device_sm_estimate() const {
        static const int env_sms = [] {
            const char *e = std::getenv("VKOP_CUDA_ATTN_SMS");
            return e ? std::atoi(e) : 0;
        }();
        if (env_sms > 0) return env_sms;
        if (m_dev_ != nullptr) {
            const uint32_t n = m_dev_->device_traits().sm_count;
            if (n > 0) return static_cast<int>(n);
        }
        return 48;
    }

    // ---- kv16: K/V converted to fp16 once, before the bf16 flash kernel ----
    // The flash kernel stages each 32-row K/V tile once per 64-row Q block,
    // and under -DACT_BF16 every staging decodes bf16, scans the tile max
    // (a workgroup reduction with a barrier) and range-scales into fp16. At
    // MiniMax-H3 1080p (34919 rows) that is 546 restagings of every tile.
    // attention_kv_f16.comp converts K and V once into a scratch buffer bound
    // at binding 5 (the cache slot, unused without a cache) and the kernel
    // stages those words directly. A value outside fp16's range sets a flag
    // the kernel reads, and then it stages from the bf16 tensors as before:
    // the result never depends on the fast path being safe.
    //
    // The scratch is shared by every Attention op of the process (each one
    // re-acquires it per round; 1 GB at 1080p would otherwise be per layer).
    // Ops in one recording are serialized on it by full memory barriers.
    // VKOP_ATTN_KV16=0 turns it off; VKOP_ATTN_KV16_MIN_ROWS (default 256)
    // is the smallest query length that uses it: the conversion is O(kv),
    // the saving O(seq * kv / 64), and at 16 rows it is a loss.
    static std::weak_ptr<VulkanBuffer> &kv16_shared() {
        static std::weak_ptr<VulkanBuffer> buf;
        return buf;
    }

    bool prepare_kv16(AttentionPC *pc,
                      const std::shared_ptr<core::ITensor> &K,
                      const std::shared_ptr<core::ITensor> &V, int seq,
                      int kv_past) {
        static const bool enabled = [] {
            const char *e = std::getenv("VKOP_ATTN_KV16");
            return !(e && e[0] == '0');
        }();
        static const int min_rows = [] {
            const char *e = std::getenv("VKOP_ATTN_KV16_MIN_ROWS");
            return e ? std::atoi(e) : 256;
        }();
        if (!enabled || !flash_is_coop8_ || !flash_kv16_ || kv16_unavailable_ ||
            seq < min_rows || kv_past != 0 || pc->paged != 0 ||
            v_combined_ != 0 || pc->v_base_extra != 0 ||
            pc->v_step_extra != 0 || objs_.size() < 6) {
            return false;
        }
        const int64_t ke = total_elems(K->dims());
        const int64_t ve = total_elems(V->dims());
        if (ke % 8 != 0 || ve % 8 != 0) return false;
        if (!kv16_pipe_) {
            if (!archive_has_spv("buffer_attention_kv_f16")) {
                kv16_unavailable_ = true;
                return false;
            }
            auto spv = resolve_spv("buffer_attention_kv_f16");
            kv16_pipe_ = std::make_unique<VulkanPipeline>(
                m_dev_->getLogicalDevice(),
                std::vector<VkDescriptorType>{DESCRIPTOR_TYPE_STORAGE,
                                              DESCRIPTOR_TYPE_STORAGE},
                sizeof(AttentionKvF16PC), spv.first,
                static_cast<int>(spv.second), false, 0, nullptr);
            for (auto &pair : kv16_ds_) {
                for (auto &ds : pair) ds = kv16_pipe_->allocDescriptorSets();
            }
        }
        const uint32_t kn = static_cast<uint32_t>(ke / 8);
        const uint32_t vn = static_cast<uint32_t>(ve / 8);
        const uint32_t v_off = (kn + 63u) & ~63u;
        const uint32_t flag_word = (v_off + vn) * 4u;
        const VkDeviceSize bytes =
            static_cast<VkDeviceSize>(v_off + vn) * 16 + 256;
        kv16_buf_ = kv16_shared().lock();
        if (!kv16_buf_ || kv16_buf_->getSize() < bytes) {
            kv16_buf_.reset();
            kv16_buf_ = std::make_shared<VulkanBuffer>(
                m_dev_, bytes, STORAGE, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            kv16_shared() = kv16_buf_;
        }
        std::shared_ptr<VulkanResource> scratch =
            std::static_pointer_cast<VulkanResource>(kv16_buf_);
        const std::shared_ptr<VulkanResource> src[2] = {objs_[2], objs_[3]};
        for (int t = 0; t < 2; ++t) {
            VkWriteDescriptorSet w[2] = {};
            const std::shared_ptr<VulkanResource> res[2] = {scratch, src[t]};
            for (int i = 0; i < 2; ++i) {
                w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                w[i].dstSet = kv16_ds_[m_id_][t];
                w[i].dstBinding = static_cast<uint32_t>(i);
                w[i].descriptorCount = 1;
                w[i].descriptorType = DESCRIPTOR_TYPE_STORAGE;
                w[i].pBufferInfo = std::get<VkDescriptorBufferInfo *>(
                    res[i]->getDescriptorInfo());
            }
            kv16_pipe_->updateDescriptorSets(w, 2);
        }
        // Earlier users of the shared scratch (another Attention in this
        // recording) are done reading it; then clear, convert, and publish.
        m_cmd_->fullMemoryBarrier();
        kv16_pc_[0] = {0u, 0u, flag_word, 1u};
        m_cmd_->bind(*kv16_pipe_, kv16_ds_[m_id_][0]);
        m_cmd_->push_constants(*kv16_pipe_, sizeof(AttentionKvF16PC),
                               &kv16_pc_[0]);
        dispatch_and_record(1, 1, 1, &kv16_pc_[0], sizeof(AttentionKvF16PC));
        m_cmd_->fullMemoryBarrier();
        kv16_pc_[1] = {kn, 0u, flag_word, 0u};
        kv16_pc_[2] = {vn, v_off, flag_word, 0u};
        for (int t = 0; t < 2; ++t) {
            const uint32_t n = kv16_pc_[1 + t].n;
            m_cmd_->bind(*kv16_pipe_, kv16_ds_[m_id_][t]);
            m_cmd_->push_constants(*kv16_pipe_, sizeof(AttentionKvF16PC),
                                   &kv16_pc_[1 + t]);
            dispatch_and_record(
                static_cast<int>(std::min<uint32_t>((n + 255) / 256, 4096u)), 1,
                1, &kv16_pc_[1 + t], sizeof(AttentionKvF16PC));
        }
        m_cmd_->fullMemoryBarrier();
        objs_[5] = scratch;
        pc->kv16 = 1;
        pc->kv16_k_off = 0;
        pc->kv16_v_off = static_cast<int>(v_off);
        pc->kv16_flag = static_cast<int>(flag_word);
        return true;
    }

    // ---- split-KV decode route (attention.comp -DKV_SPLIT) ----
    // Few query rows over a long history: the row kernel's grid is just the
    // rows (16 for a GQA-16 decode step), each walking every KV tile serially,
    // which measured ~1.05 ms/layer at a 12k context on the M5 Max -- ~10x the
    // bandwidth floor. Cutting each row's tiles into slices fills the GPU.
    static constexpr int kMaxSplits = 64;
    static constexpr int kTileKv = 256; // TILE_KV in the shader

    // Eligibility is a function of shapes that do not move between decode
    // rounds (cache form, row count), so a recorded segment stays on one route;
    // the slice count itself rides the parameter SSBO.
    bool split_route(int rows, int head_dim, bool has_cache, bool fp16) {
        if (!split_enabled_ || !has_cache || !fp16 || rows <= 0 ||
            rows > split_max_rows_ || head_dim > 256) {
            return false;
        }
        return split_pipeline() != nullptr;
    }

    int kv_splits_for(int rows, int kv_len, bool gqa_pair = false) const {
        const int n_tiles = (kv_len + kTileKv - 1) / kTileKv;
        // The head-pair form serves both q heads from one slice and writes
        // both q rows' partials in one workgroup, so there is no doubling of
        // the slice count: each workgroup is one slice of one kv head's pair.
        // One tile per slice keeps the grid (kv_heads * n_tiles) wide enough
        // for short decode histories (measured on b3 2026-12-17, H=16 Hkv=8
        // D=128: 1:1024 62 -> 48 us, 1:4096 94 -> 81 us). The cap is 2x the
        // plain form's because the pair form's grid is half as wide per slice.
        const int cap = gqa_pair ? kMaxSplits * 2 : kMaxSplits;
        int ks = gqa_pair ? n_tiles
                          : split_target_wgs() / (rows > 0 ? rows : 1);
        if (ks > n_tiles) ks = n_tiles;
        if (ks > cap) ks = cap;
        return ks < 1 ? 1 : ks;
    }

    // Slices stored per QUERY row in the partials. The head-pair form writes
    // each q row's own slice set from its workgroup, so the slice count is
    // the shader's KS either way -- no doubling.
    int split_slices(int base, bool gqa_pair) const {
        (void)gqa_pair;
        return base;
    }
    int split_buf_max_splits(bool gqa_pair) const {
        return kMaxSplits * (gqa_pair ? 2 : 1);
    }

    void ensure_split_buf(int rows, int head_dim,
                          int max_splits = kMaxSplits) {
        const VkDeviceSize need = static_cast<VkDeviceSize>(rows) * max_splits *
                                  (head_dim + 2) * sizeof(float);
        if (split_buf_ && split_buf_->getSize() >= need) return;
        split_buf_ = std::make_shared<VulkanBuffer>(
            m_dev_, need, STORAGE, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    }

    // Whether this op may take the GQA head-pair module. Three independent
    // things have to agree, and the PLAN must use the same answer: the split
    // kernel's grid is rows*base either way, but the merged form reinterprets
    // that grid as (rows/2) rows x 2x slices, so planning merged work for a
    // plain module (or the reverse) dispatches half the workgroups the shader
    // decodes and comes back wrong. Hence flag + fp16 activation + the device
    // profile's decision + an archive that actually carries the _gqa key (a
    // model converted before it existed keeps the plain module).
    bool gqa_pair_ok() const {
        // Memoized: static per op/device/archive once attributes are set.
        // Uses archive_has_spv (no throw) so an archive without the _gqa keys
        // costs one lookup, not a constructed-and-caught exception per call.
        if (gqa_pair_caps_ != 0) return gqa_pair_caps_ > 0;
        bool ok = false;
        if (gqa_merge_ && fp16_ == 1 && m_dev_ != nullptr &&
            m_dev_->device_profile().attn_gqa_merge) {
            const std::string base = "buffer_attention_split_fp16";
            if (m_dev_->supportsSubgroupArithmetic() &&
                archive_has_spv(base + "_sg_gqa")) {
                ok = true;
            } else {
                ok = archive_has_spv(base + "_gqa");
            }
        }
        gqa_pair_caps_ = ok ? 1 : -1;
        return ok;
    }

    VulkanPipeline *split_pipeline() {
        if (split_pipe_) return split_pipe_.get();
        if (split_unavailable_ || m_dev_ == nullptr) return nullptr;
        const bool use_uab = update_after_bind_ &&
                             m_dev_->is_support_descriptor_update_after_bind();
        // A bf16 activation (fp16_ == 2) takes the -DBF16 builds of the same
        // two modules (bf16 Q/K/V/mask decode, bf16 store).
        const std::string base = fp16_ == 2 ? "buffer_attention_split_bf16"
                                            : "buffer_attention_split_fp16";
        // The GQA head-pair form is a separate module, not a branch inside the
        // plain one: it carries 6 KiB of extra workgroup storage (both heads'
        // Q, scores and AV partials), which costs every workgroup of the
        // module whether or not the merge is selected. gqa_pair_ok() is the
        // single gate, shared with the grid plan in execute()/refresh.
        const bool want_gqa = gqa_pair_ok();
        std::vector<std::string> keys;
        if (want_gqa) {
            if (m_dev_->supportsSubgroupArithmetic()) {
                keys.emplace_back(base + "_sg_gqa");
            }
            keys.emplace_back(base + "_gqa");
        }
        if (m_dev_->supportsSubgroupArithmetic()) {
            keys.emplace_back(base + "_sg");
        }
        keys.emplace_back(base);
        for (const auto &key : keys) {
            std::pair<const uint32_t *, uint32_t> spv{nullptr, 0};
            try {
                spv = resolve_spv(key);
            } catch (const std::exception &) {
                continue; // converted before the key existed
            }
            if (spv.first == nullptr) continue;
            try {
                require_seq_mask_support(spv, key.c_str());
                split_pipe_ = std::make_unique<VulkanPipeline>(
                    m_dev_->getLogicalDevice(), types_, sizeof(AttentionPC),
                    spv.first, static_cast<int>(spv.second), use_uab, 0,
                    pipeline_cache_);
                return split_pipe_.get();
            } catch (const std::exception &e) {
                split_pipe_.reset();
                std::fprintf(stderr, "[vkop] %s rejected (%s)\n", key.c_str(),
                             e.what());
            }
        }
        split_unavailable_ = true;
        std::fprintf(stderr, "[vkop] Attention: no split-KV decode kernel in "
                             "this model (reconvert to ship it); decode keeps "
                             "the row kernel\n");
        return nullptr;
    }

    // Phase 1 (partials, grid from the parameter SSBO or `grid`), a
    // shader-write barrier on the partials, then phase 2 (one workgroup per
    // row). Both dispatches are fingerprinted, so a replayed segment carries
    // the pair.
    void submit_split(AttentionPC *pc, bool indirect, int grid, int rows) {
        VulkanPipeline *pipe = split_pipe_.get();
        if (!split_ds_[m_id_]) {
            split_ds_[m_id_] = pipe->allocDescriptorSets();
        }
        fillWriteDescriptorSets(split_ds_[m_id_]);
        pipe->updateDescriptorSets(writes_);
        m_cmd_->bind(*pipe, split_ds_[m_id_]);
        pc->split_phase = 1;
        m_cmd_->push_constants(*pipe, static_cast<uint32_t>(sizeof(*pc)), pc);
        if (indirect) {
            m_cmd_->dispatch_indirect(state_buf_->getBuffer(), 16);
            if (replay_enabled_) {
                record_fingerprint(pc, 0, 0, 0);
            }
        } else {
            dispatch_and_record(grid, 1, 1, pc);
        }
        split_buf_->shaderWriteBarrier(m_cmd_->get());
        pc->split_phase = 2;
        m_cmd_->push_constants(*pipe, static_cast<uint32_t>(sizeof(*pc)), pc);
        const int crpw = combine_rows_per_wg(pc->head_dim);
        dispatch_and_record((rows + crpw - 1) / crpw, 1, 1, pc);
    }

    // ---- device-local RoundState + PageTable with a host staging mirror ----
    //
    // The state buffer is DEVICE_LOCAL and holds RoundState words at byte 0
    // (8 uints, see shaders/common/attention_state.comp) and the page table
    // at byte `page_off_` (aligned for a descriptor view). The host writes a
    // HOST_VISIBLE|HOST_COHERENT staging buffer; the recorded dispatch carries
    // a vkCmdCopyBuffer staging -> device state before the shader/indirect
    // dispatch. A replay hit only rewrites staging (refresh_dynamic_params),
    // so no command is appended and the recording stays valid round to round.
    static constexpr int kStateWords = 8; // 32 bytes: 8 uints
    static constexpr size_t kStateHeaderBytes = kStateWords * 4;
    bool ensure_state(int max_pages) {
        if (max_pages < 1) max_pages = 1;
        if (state_buf_ && state_max_pages_ >= max_pages) return true;
        if (!m_dev_) return false;
        state_buf_.reset();
        staging_.reset();
        page_view_.reset();
        state_max_pages_ = 0;
        uint32_t align = 64;
        if (auto *dev = m_dev_.get()) {
            const uint32_t a = dev->minStorageBufferOffsetAlignment();
            if (a > align) align = a;
        }
        page_off_ = (static_cast<size_t>((align + 15) / 16) * 16);
        // Keep the offset a multiple of the descriptor alignment too (the
        // alignment above is already a power of two on every Vulkan device).
        page_bytes_ = (static_cast<size_t>(max_pages) * 4 + 15) & ~size_t(15);
        if (page_bytes_ < 16) page_bytes_ = 16;
        state_bytes_ = page_off_ + page_bytes_;
        state_buf_ = std::make_shared<VulkanBuffer>(
            m_dev_, state_bytes_,
            STORAGE | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        staging_ = std::make_shared<VulkanBuffer>(
            m_dev_, state_bytes_, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (!state_buf_ || !staging_ || !staging_->getMappedMemory()) {
            state_buf_.reset();
            staging_.reset();
            page_view_.reset();
            return false;
        }
        page_view_ = std::make_shared<VulkanBuffer>(state_buf_, page_off_,
                                                    page_bytes_);
        // Keep the page table valid for the identity default, preserving any
        // mapping already loaded (execute() loads it before publishing the
        // state, so reallocating the state must not wipe it back to identity).
        const size_t old_pages = page_table_.size();
        page_table_.resize(static_cast<size_t>(max_pages));
        for (size_t i = old_pages; i < page_table_.size(); ++i)
            page_table_[i] = static_cast<uint32_t>(i);
        state_max_pages_ = max_pages;
        return true;
    }

    // Write this round's numbers and page table into the staging mirror.
    // Called from execute() while recording and from the runtime on every
    // level of every round, hit or not (the recorded copy reads staging each
    // time the segment is re-submitted). Host-side only: no command is
    // recorded here.
    bool publish_state(int kv_len, int kv_past, int ring_head, int grid,
                       int splits = 0, int max_pages_hint = 0) {
        const int want_pages =
            max_pages_hint > 0 ? max_pages_hint : (state_max_pages_ > 0
                                                      ? state_max_pages_
                                                      : 1);
        if (!ensure_state(want_pages)) return false;
        auto *mem = static_cast<uint8_t *>(staging_->getMappedMemory());
        if (!mem) return false;
        auto *w = reinterpret_cast<uint32_t *>(mem);
        w[0] = static_cast<uint32_t>(kv_len);
        w[1] = static_cast<uint32_t>(kv_past);
        w[2] = static_cast<uint32_t>(ring_head);
        w[3] = static_cast<uint32_t>(splits);
        w[4] = static_cast<uint32_t>(grid);
        w[5] = 1;
        w[6] = 1;
        w[7] = 0;
        if (page_off_ > kStateHeaderBytes) {
            std::memset(mem + kStateHeaderBytes, 0,
                        page_off_ - kStateHeaderBytes);
        }
        auto *pw = reinterpret_cast<uint32_t *>(mem + page_off_);
        const int np = state_max_pages_;
        for (int i = 0; i < np; ++i) {
            pw[i] = static_cast<uint32_t>(i) < page_table_.size()
                        ? page_table_[static_cast<size_t>(i)]
                        : static_cast<uint32_t>(i);
        }
        staging_->flushMappedRange(0, state_bytes_);
        last_kv_len_ = kv_len;
        last_kv_past_ = kv_past;
        last_ring_head_ = ring_head;
        last_grid_ = grid;
        return true;
    }

    // Record the staging -> device copy (and its transfer->shader/indirect
    // barrier) into the open command buffer. Called once per execute() before
    // the first dispatch of the round.
    void record_state_copy() {
        if (!state_buf_ || !staging_ || !m_cmd_) return;
        state_buf_->copyStageToDeviceWithBarrier(
            m_cmd_->get(), staging_->getBuffer(), 0, state_bytes_);
    }

    // int32 input helpers: ring head is the 1-element int32 input; a paged
    // page table is an int32 input with >= 1 element (preferring a
    // multi-element one when both exist).
    int find_ring_idx(
        const std::vector<std::shared_ptr<core::ITensor>> &inputs) const {
        for (size_t k = 4; k < inputs.size(); ++k) {
            if (inputs[k] && inputs[k]->dtype() == typeid(int)) {
                auto ht = core::as_tensor<int>(inputs[k]);
                if (ht && ht->num_elements() == 1) return static_cast<int>(k);
            }
        }
        for (size_t k = 4; k < inputs.size(); ++k) {
            if (inputs[k] && inputs[k]->dtype() == typeid(int)) {
                return static_cast<int>(k);
            }
        }
        return -1;
    }
    int find_page_idx(
        const std::vector<std::shared_ptr<core::ITensor>> &inputs,
        int skip_idx) const {
        for (size_t k = 4; k < inputs.size(); ++k) {
            if (static_cast<int>(k) == skip_idx) continue;
            if (inputs[k] && inputs[k]->dtype() == typeid(int)) {
                return static_cast<int>(k);
            }
        }
        return -1;
    }
    static int read_host_int(const std::shared_ptr<core::ITensor> &t,
                             const std::shared_ptr<VulkanCommandPool> &pool,
                             int idx) {
        auto ht = core::as_tensor<int>(t);
        if (!ht || ht->num_elements() <= idx) return 0;
        if (ht->has_cpu_data()) return ht->data()[static_cast<size_t>(idx)];
        ht->copyToCPU(pool);
        return ht->data()[static_cast<size_t>(idx)];
    }
    // Fill page_table_ with the identity mapping and overlay the page table
    // input when one is bound. Returns false when the table is too short for
    // the logical pages this round touches or names a page outside the pool.
    bool load_page_table(
        const std::vector<std::shared_ptr<core::ITensor>> &inputs,
        int kv_len, int max_pages) {
        if (max_pages < 1) max_pages = 1;
        if (static_cast<int>(page_table_.size()) < max_pages) {
            page_table_.resize(static_cast<size_t>(max_pages));
        }
        for (int i = 0; i < max_pages; ++i) {
            page_table_[static_cast<size_t>(i)] = static_cast<uint32_t>(i);
        }
        if (!paged_) return true;
        const int ring_idx = ring_ != 0 ? find_ring_idx(inputs) : -1;
        const int page_idx = find_page_idx(inputs, ring_idx);
        if (page_idx < 0) return true; // identity table
        auto pt = core::as_tensor<int>(inputs[page_idx]);
        if (!pt) return false;
        const int n = pt->num_elements();
        const int need = (kv_len + 63) / 64;
        if (n < need) return false;
        if (!pt->has_cpu_data()) pt->copyToCPU(m_cmdpool_);
        if (!pt->has_cpu_data()) return false;
        const int take = std::min(n, max_pages);
        for (int i = 0; i < take; ++i) {
            const int v = pt->data()[static_cast<size_t>(i)];
            if (v < 0 || v >= max_pages) return false;
            page_table_[static_cast<size_t>(i)] = static_cast<uint32_t>(v);
        }
        return true;
    }

    // BDA address table: slot 0..5 = Y, Q, K, V, mask, cache_in/KV pool;
    // 6 = page table view; 7 = RoundState; 8 = partials; 9 = cache_out.
    bool fill_bda_table() override {
        if (bda_address_table_slots() == 0 || !bda_table_buf_ || !m_cmd_) {
            return false;
        }
        auto buf_at = [&](size_t i) -> std::shared_ptr<VulkanBuffer> {
            if (i >= objs_.size() || !objs_[i]) return nullptr;
            return as_vk_buffer(objs_[i]);
        };
        const size_t map[10] = {0, 1, 2, 3, 4, 5, 9, 7, 8, 6};
        VkDeviceAddress addrs[10] = {};
        for (size_t i = 0; i < 10; ++i) {
            auto buf = buf_at(map[i]);
            if (!buf || !buf->hasDeviceAddress()) return false;
            addrs[i] = buf->getDeviceAddress();
        }
        // Record the update into THIS command buffer. Recorded segments are
        // only replayed (never re-entered through execute), so a replay round
        // does not rewrite the table; a freshly recorded command buffer must
        // carry the update even when the addresses happen to be unchanged.
        const VkDeviceSize bytes = 10 * sizeof(VkDeviceAddress);
        bda_table_buf_->readBarrier(m_cmd_->get(), bytes, 0);
        bda_table_buf_->updateBuffer(m_cmd_->get(), addrs, bytes);
        return true;
    }

    float scale_ = 1.0F;
    // fp8a8 only: the three per-tensor dequant scales the converter folded into
    // this node (see Fp8A8Attention in onnx2vkop). Q/K/V arrive as E4M3 CODES,
    // so the values are code * scale and the kernel multiplies them back in:
    // q_scale * k_scale rides the score scale, v_scale the output. 1.0 when the
    // op has no fp8 attributes, which is every non-fp8 graph.
    float q_scale_ = 1.0F;
    float k_scale_ = 1.0F;
    float v_scale_ = 1.0F;
    int num_heads_ = 0;    // cross-check only; shapes are authoritative
    int num_kv_heads_ = 0; // ditto
    int causal_ = 0;
    int has_cache_ = 0;
    // Q/K/V/Y are [B,S,H,D] (see setAttribute), Q/K/V optionally rank-3
    // [S,H,D]. Set by the converter when it drops the Transpose+Unsqueeze
    // head-reorder feeding this op; 0 keeps the native [B,H,S,D] addressing
    // every existing graph relies on.
    int seq_major_ = 0;
    // Converter fold of a trailing Reshape flattening [B,S,H,D] -> [B,S,H*D]
    // (1) or -> [S,H*D] batch 1 (2). See setAttribute.
    int y_flat_ = 0;
    // Last published flat Y shape, for the per-round host-work answer.
    std::vector<int> y_shape_last_;
    bool y_shape_valid_ = false;
    bool y_shape_dirty_ = true;
    // Per-operand layout mask decode (see shaders/common/seq_layout.comp):
    // 0 = all native, 1 (or negative) = all seq-major, else bitmask bit0 Q,
    // bit1 K, bit2 V, bit3 Y. The host and shader decode must agree exactly.
    static uint32_t seq_bits(int v) {
        return (v == 1 || v < 0) ? 15u : (static_cast<uint32_t>(v) & 15u);
    }
    uint32_t seq_bits() const { return seq_bits(seq_major_); }
    bool q_seq_major() const { return (seq_bits() & 1u) != 0u; }
    bool k_seq_major() const { return (seq_bits() & 2u) != 0u; }
    bool v_seq_major() const { return (seq_bits() & 4u) != 0u; }
    bool y_seq_major() const { return (seq_bits() & 8u) != 0u; }
    // A partial mask needs a module carrying the per-operand decode; a
    // pre-mask module treats any non-zero seq_major as "all".
    bool mixed_seq_major() const {
        const uint32_t b = seq_bits();
        return b != 0u && b != 15u;
    }
    int pc_seq_major() const {
        const uint32_t b = seq_bits();
        return b == 0u ? 0 : (b == 15u ? 1 : static_cast<int>(b));
    }
    // Refuse a module that cannot decode a partial mask rather than silently
    // addressing every operand as seq-major (the pre-mask reading).
    void require_seq_mask_support(std::pair<const uint32_t *, uint32_t> spv,
                                  const char *key) const {
        if (!mixed_seq_major()) return;
        if (!spv_names(spv, "seq_layout_bits")) {
            throw std::runtime_error(
                std::string("Attention: per-operand seq_major needs shader '") +
                key + "' with the per-operand layout decode; this model's "
                "module predates it -- reconvert the model.");
        }
    }
    int h3_self_attention_ = 0;
    // Read V as component `v_component_` of a rank-4 [S,C,Hkv,D] qkv tensor;
    // -1 (default) keeps the native V addressing. Set by the converter's
    // fuse_qkv_components, always together with seq_major_ and never with a
    // cache.
    int v_component_ = -1;
    // Combined V component: v_combined=1 when V is rank-3 [B, S, C_total] and
    // component v_component_ is read at v_combined_heads_*v_combined_head_dim_
    // elements within each row of width v_combined_stride_. See setAttribute.
    int v_combined_ = 0;
    int v_combined_offset_ = 0;
    int v_combined_heads_ = 0;
    int v_combined_head_dim_ = 0;
    int v_combined_stride_ = 0;
    // Sliding-window ring (see execute()). Off unless the converter declares
    // it, so a graph without the ring is byte-identical to before.
    int ring_ = 0;
    bool ring_logged_ = false;
    // fp8 cache scale (see setAttribute). 0 = no fp8 cache folded in, which is
    // also the check that rejects an fp8 cache bound without one.
    float cache_scale_ = 0.0F;
    // Declared invariant: the bound mask is the standard causal one (0 at
    // j <= kv_len - seq + s, fp16 min above). It lets the kernel stop its kv
    // sweep at the query row's diagonal, which halves a causal prefill. Only
    // an assertion if the declaration is wrong: whatever builds the bias --
    // llm_chat's causal_bias(), an exporter writing the mask -- is the only
    // party that knows, so it has to say so. Set from the op attribute, with
    // an env override for A/B without a reconversion.
    int mask_causal_ = 0;
    // Device-local RoundState + page table, and the host-visible staging
    // mirror the recorded vkCmdCopyBuffer reads. `state_buf_` is bound at
    // binding 7 (BDA slot 7), `page_view_` at binding 9 (BDA slot 6).
    std::shared_ptr<VulkanBuffer> state_buf_;
    std::shared_ptr<VulkanBuffer> staging_;
    std::shared_ptr<VulkanBuffer> page_view_;
    size_t page_off_ = 64;
    size_t page_bytes_ = 16;
    size_t state_bytes_ = 80;
    int state_max_pages_ = 0;
    std::vector<uint32_t> page_table_;
    // True once the static-state path has actually dispatched once.
    bool dyn_live_ = false;
    // Whether THIS execute() published state this round.
    bool dyn_this_round_ = false;
    int paged_ = 0;
    // Last published values (diagnostics / refresh fallback).
    int last_kv_len_ = 0;
    int last_kv_past_ = 0;
    int last_ring_head_ = 0;
    int last_grid_ = 0;
    // Tiled route state (flash_route / flash_pipeline / submit_flash).
    bool flash_enabled_ = true;
    bool flash_coop8_ = true;
    // CUDA row/flash/paged decode opt-out (try_cuda_decode): `cuda_attn=0`
    // or VKOP_ATTN_CUDA=0.
    bool cuda_attn_enabled_ = true;
    // The resolved flash module declares the wg_base PC field (chunkable).
    bool flash_wg_base_ = false;
    // The resolved SIMT flash module decodes fp8 / NVFP4 cache rows
    // (attention_flash.comp kvq_word); an older archive's module does not.
    bool flash_kvq_ = false;
    // Which head-dim envelope flash_pipe_ is the module for: false = the
    // <=128 build, true = the -DATTN_HD_MAX=256 one. Guards against serving a
    // later wide shape with the narrow module (see flash_pipeline).
    bool flash_pipe_wide_ = false;
    // Which tile build flash_pipe_ is: 16, 32 or 64 query rows. A chunk-size
    // change (S=16 verify vs S=64 prefill) swaps the module (see flash_rows).
    int flash_pipe_rows_ = 64;
    // Whether flash_pipe_ is the BC=64 bf16 coopmat build (so a bf16_bc change
    // swaps the pipeline on the same op instance instead of reusing BC=32).
    bool flash_pipe_bc64_ = false;
    // Which cooperative-matrix build the tiled route should resolve, decided
    // from Q/K/V's element kind. A byte operand (fp8 or int8) has NO float
    // fallback -- the row kernel would reinterpret bytes as halves -- so the
    // kind is not a hint, it selects the only module that can read the inputs.
    enum class OperandSet { kHalf, kFp8, kI8 };
    static OperandSet operand_set(
        const std::vector<std::shared_ptr<core::ITensor>> &in) {
        if (fp8_operands(in)) return OperandSet::kFp8;
        if (i8_operands(in)) return OperandSet::kI8;
        return OperandSet::kHalf;
    }
    // Whether flash_pipe_ is a byte-operand build, and whether THIS round's
    // operands ask for it. The pair is what lets flash_pipeline() notice an
    // fp8/fp16 switch on a reused op instance (a graph whose precision changes
    // between rounds) and rebuild rather than dispatch the wrong module.
    OperandSet flash_pipe_set_ = OperandSet::kHalf;
    OperandSet flash_this_round_set_ = OperandSet::kHalf;
    // The route's module is the fp8 (E4M3) cooperative-matrix build
    // (attention_flash_fp8_coop.comp). See flash_fp8_device_ok.
    bool flash_is_fp8_coop_ = false;
    // The route's module is the int8 (SINT8) cooperative-matrix build
    // (attention_flash_i8_coop.comp). See flash_i8_tile.
    bool flash_is_i8_coop_ = false;
    // VKOP_ATTN_I8_COOP=0 pins int8 Q/K/V back off this route.
    bool flash_i8_coop_ = true;
    // Per-instance memo of flash_i8_tile(): 0 unknown, 16 or 8 = the listed
    // SINT8 tile, -1 = none. Mutable because the probe is const (flash_rows).
    mutable int i8_coop_caps_ = 0;
    // VKOP_ATTN_FP8_COOP=0 pins fp8 Q/K/V back off this route.
    bool flash_fp8_coop_ = true;
    // Per-instance memo of flash_fp8_device_ok(): 0 unknown, 1 yes, -1 no.
    int fp8_coop_caps_ = 0;
    // Whether a SPIR-V module carries `name` (an OpName / OpMemberName
    // string). The archive's modules keep their debug names.
    static bool spv_names(std::pair<const uint32_t *, uint32_t> spv,
                          const char *name) {
        if (!spv.first || spv.second == 0) return false;
        const char *b = reinterpret_cast<const char *>(spv.first);
        const std::string_view hay(b, spv.second);
        return hay.find(name) != std::string_view::npos;
    }
    // Query rows from which the tiled kernel takes over, and the fewest
    // 64-row blocks worth a grid (both measured on the 32-core M5 Max, see
    // flash_route).
    // 0 = not set by an attribute or VKOP_ATTN_FLASH_MIN: take the device
    // profile's value (core::DeviceProfile::attn_flash_min_rows), else 48.
    int flash_min_rows_ = 0;
    int flash_min_wgs_ = 16;
    bool flash_unavailable_ = false;
    // flash_pipe_ is the coopmat build (attention_flash_coop8.comp).
    bool flash_is_coop8_ = false;
    // The tiled route's module is the native BF16 16x16x16 coopmat build
    // (attention_flash_bf16_coop.comp); the route tag names it.
    bool flash_is_bf16_coop_ = false;
    // VKOP_ATTN_BF16_COOP=0 pins the SIMT tiled kernel; `bf16_coop=0` per op.
    bool flash_bf16_coop_ = true;
    // Per-instance memo of bf16_coop_device_ok(): 0 unknown, 1 yes, -1 no.
    mutable int bf16_coop_caps_ = 0;
    // Per-instance memo of bf16_frag_device_ok() (the maintenance1 fragment
    // build's gate): 0 unknown, 1 yes, -1 no.
    mutable int bf16_frag_caps_ = 0;
    // Per-instance memo of gqa_pair_ok(): 0 unknown, 1 yes, -1 no.
    mutable int gqa_pair_caps_ = 0;
    // Per-instance memo of the bf16 BR archive-key probes (0 unknown, 1/-1).
    mutable int8_t bf16_key_br256_ = 0;
    mutable int8_t bf16_key_br128_frag_ = 0;
    mutable int8_t bf16_key_br128_frag_bc64_ = 0;
    mutable int8_t bf16_key_br128_shared_ = 0;
    // The resolved module is the fragment build (buffer_attention_flash_bf16_
    // coop_frag, -DATTN_FRAG_SOFTMAX). Only affects the route tag, so an A/B
    // can tell the two apart in bench_route's route column.
    bool flash_bf16_is_frag_ = false;
    // Whether the fragment build may be PREFERRED over the shared-memory one
    // when both are available. DEFAULT ON (`bf16_frag=0` /
    // VKOP_ATTN_BF16_FRAG=0 pins the shared-memory build). MEASURED on b3 /
    // RTX 4000 Ada (bench_attention BENCH_BF16_FRAG / BENCH_BF16_CFG, interleaved
    // in-process, fragment vs shared-memory build of the SAME kernel):
    //   Before the STR=17 bank-conflict padding the fragment path was marginal:
    //     dit 1024x1088 D128 H32 1.06x, llm 1.00-1.03x, s16..s64 0.92x (loss).
    //   After the padding + plain-score fast path (2026-12-22, commit 15b295c):
    //     dit 1.273/1.242 ms (frag 1.03x), dit_nomask 0.869/0.792 (1.10x),
    //     h3_2687 8.65/7.88 ms (1.10x), h3_1018 1.403/1.300 (1.08x),
    //     vit1024d64 1.12x, s16..s64 0.99-1.00x, few 0.44/0.44 (parity).
    // The fragment path is now >= shared everywhere measured, so it is the
    // default and the workgroup-count shape gate (frag_shape_ok) is off unless
    // `bf16_frag_shape_gate=1` asks for it.
    bool flash_bf16_frag_ = true;
    // Query-row tile requested for the bf16 coopmat flash route (`bf16_br=64|
    // 128|256`, VKOP_ATTN_BF16_BR). effective_bf16_br() falls back to the
    // largest tile whose archive key exists and whose build the device/knob
    // allows; flash_bf16_rows_ records the tile the resolved module uses.
    int flash_bf16_br_ = kFlashRows;
    int flash_bf16_rows_ = kFlashRows;
    // KV tile width requested for the bf16 coopmat flash route (`bf16_bc=32|
    // 64`, VKOP_ATTN_BF16_BC). BC=64 has only the in-fragment build
    // (buffer_attention_flash_bf16_coop_frag_bc64) and falls back to BC=32.
    int flash_bf16_bc_ = 32;
    // The resolved module is the BC=64 build (route tag flash_bf16_frag_bc64).
    bool flash_bf16_bc64_ = false;
    // A BR>64 tile whose pipeline the driver rejected; effective_bf16_br
    // skips it from then on.
    mutable int bf16_br_reject_ = 0;
    // Frag shape gate. OFF by default; set `bf16_frag_shape_gate=1` (or
    // VKOP_ATTN_BF16_FRAG_GATE=1) to re-enable the old grid>=32 policy.
    // See frag_shape_ok().
    bool frag_shape_gate_ = false;
    // The tiled route's workgroup count for this execution, recorded by
    // flash_route so flash_pipeline can shape-gate the fragment build on it
    // (frag_shape_ok). 0 = not computed yet, which the gate treats as "no
    // shape information" and refuses the fragment build.
    int flash_base_wgs_ = 0;
    // kv16 (prepare_kv16): the resolved bf16 coop8 module has the fields,
    // the converter pipeline, and this op's handle on the shared scratch.
    bool flash_kv16_ = false;
    bool kv16_unavailable_ = false;
    std::unique_ptr<VulkanPipeline> kv16_pipe_;
    VkDescriptorSet kv16_ds_[vkop::kInflight][2] = {};
    AttentionKvF16PC kv16_pc_[3] = {};
    std::shared_ptr<VulkanBuffer> kv16_buf_;
    // Which kernel the last execute() recorded (route_tag()).
    const char *route_tag_ = "";
    // The route the last execute() recorded, so refresh_dynamic_params keeps
    // publishing that route's grid for a replayed segment.
    bool flash_last_ = false;
    bool flash_split_last_ = false;
    // Pool capacity in 64-row pages the last execute() bound; refresh checks
    // the page table against it.
    int paged_cap_pages_ = 0;
    // The last execute() ran on the Metal 4 bridge (try_metal4).
    bool metal_last_ = false;
    std::unique_ptr<VulkanPipeline> flash_pipe_;
    VkDescriptorSet flash_ds_[vkop::kInflight] = {nullptr};
    // Tiled KV-split phase 1 (buffer_attention_flash_fp16_split) and its
    // descriptor sets; phase 2 reuses split_pipe_ / split_ds_.
    std::unique_ptr<VulkanPipeline> flash_split_pipe_;
    int flash_split_pipe_rows_ = 32;
    VkDescriptorSet flash_split_ds_[vkop::kInflight] = {nullptr};
    bool flash_split_unavailable_ = false;
    // Split-KV decode route state (split_route / split_pipeline /
    // submit_split). Query rows up to which it is taken, and the workgroup
    // count the slice count aims for.
    bool split_enabled_ = true;
    int split_max_rows_ = 64;
    // Split decode: serve a kv head's q-head PAIR (rep == 2) from one
    // workgroup and one K/V read (shaders/buffer/attention.comp attend2), so
    // the slice's DRAM traffic halves. Opt out with VKOP_ATTN_GQA_MERGE=0; the
    // gate is rep == 2 with an unquantized cache (attend2's envelope).
    //
    // The pair form lives in its own module (buffer_attention_split_*_gqa)
    // because it needs 6 KiB more workgroup storage per workgroup, charged
    // whether or not it runs. Three things therefore have to agree before it
    // is used: this flag (VKOP_ATTN_GQA_MERGE), the device profile's
    // attn_gqa_merge (did this part measure a win), and an archive that
    // carries the key. Any of them saying no falls back to the plain split
    // module, whose shared was the pre-merge 8 KiB.
    bool gqa_merge_ = true;
    // 0 = not set by an attribute or VKOP_ATTN_SPLIT_WGS: the device
    // profile's attn_split_target_wgs, else 512.
    int split_target_wgs_ = 0;

    int flash_min_rows() const {
        if (flash_min_rows_ > 0) return flash_min_rows_;
        const int p = m_dev_ ? m_dev_->device_profile().attn_flash_min_rows : 0;
        return p > 0 ? p : 48;
    }
    int split_target_wgs() const {
        if (split_target_wgs_ > 0) return split_target_wgs_;
        const int p = m_dev_ ? m_dev_->device_profile().attn_split_target_wgs : 0;
        return p > 0 ? p : 512;
    }
    // present aliased the cache on the last execute(); with split_last_ that
    // makes the copy half fresh-rows-only, which refresh_dynamic_params mirrors.
    bool inplace_last_ = false;
    int splits_last_ = 0; // route_info()
    bool split_unavailable_ = false;
    bool split_last_ = false;
    std::shared_ptr<VulkanBuffer> split_buf_;
    std::unique_ptr<VulkanPipeline> split_pipe_;
    VkDescriptorSet split_ds_[vkop::kInflight] = {nullptr};
    // Decode attention through VK_NV_cuda_kernel_launch (core/CudaBridge.hpp).
    // Its partials, when the history is split, must be DEVICE-LOCAL for the same
    // reason the CUDA GEMM's are: a host-visible scratch round trip would cost
    // more than the kernel saves.
    std::shared_ptr<VulkanBuffer> cuda_attn_part_;
    size_t cuda_attn_part_bytes_ = 0;
    std::shared_ptr<VulkanBuffer> cuda_attn_cnt_;
    size_t cuda_attn_cnt_bytes_ = 0;
    bool cuda_attn_unavailable_ = false;
    // Set when the CUDA decode kernel recorded this round. Like metal_last_ it
    // means the segment is not round-invariant: the launch bakes kv_len into
    // its argument block, so a replay would read a stale history length.
    bool cuda_attn_last_ = false;
    // Set when the bf16 cache-less flash ran through the libcuda dbuf fallback
    // (route_info() marker for A/B logs; route_tag() stays cuda_flash_bf16).
    bool cuda_fb_last_ = false;
    // Per-op opt-in of the bf16 dbuf fallback (`cuda_fb=1` or
    // VKOP_ATTN_CUDA_FB=1) for route-pinned A/B; the device gate still applies.
    bool cuda_fb_enabled_ = false;
    // H3 fp8 self-attention contract (attributes attn_quant / attn_rot).
    // attn_quant_ == 1 selects the three-launch E4M3 route; unlike the flag
    // attributes above this is a quantization CONTRACT: when set, an
    // ineligible call must throw rather than fall back to bf16 (the model was
    // converted for the fp8 arithmetic).
    int attn_quant_ = 0;
    int attn_rot_ = 0;
    // Scratch buffers for the fp8 route (device-local). The byte layouts are
    // the kernel's private contract; the pool itself is shared process-wide
    // (static weak-ref cache in try_cuda_h3f8) and owned by the ops holding
    // the strong refs.
    std::shared_ptr<VulkanBuffer> h3f8_qb_, h3f8_kb_, h3f8_vtb_;
    std::shared_ptr<VulkanBuffer> h3f8_sq_, h3f8_sk_, h3f8_svt_;
};

// PIMPL façade. Buffer-only (no image impl), like RMSNorm.
class Attention : public PimplFacade {
  public:
    Attention(int fp16, bool backend_buffer) : PimplFacade(OpType::ATTENTION) {
        if (!backend_buffer) {
            throw std::runtime_error(
                "Attention is buffer-backend only (no image impl).");
        }
        impl_ =
            std::unique_ptr<Operator>(std::make_unique<AttentionBuffer>(fp16));
    }
};

} // namespace ops
} // namespace vkop
#endif // OPS_ATTENTION_HPP_
