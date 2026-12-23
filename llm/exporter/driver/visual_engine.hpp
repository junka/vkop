// junka @ 2026
// VisualEngine —— the Qwen3-VL visual tower (visual.vkopbin): load once, run
// one image at a time, return image_features + the three deepstack tensors.
//
// Shared by llm_chat (--image) and llm_serve (images sent over the API), so
// both drivers process images identically: smart_resize (HF limits), bicubic
// resize, the HF pixel layout in image_preproc.hpp, then the dynamic-grid
// visual graph (pixel_values + grid_thw -> features). The Runtime owns its
// tensors, so features are copied out before the next image's run.

#ifndef LLM_EXPORTER_DRIVER_VISUAL_ENGINE_HPP_
#define LLM_EXPORTER_DRIVER_VISUAL_ENGINE_HPP_

#include <cstdint>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/Tensor.hpp"
#include "core/runtime.hpp"
#include "image_preproc.hpp"
#include "llm_common.hpp"
#include "vulkan/VulkanCommandPool.hpp"

namespace vkop {
namespace llm {

// One image's visual outputs: image_features + 3 deepstack tensors, each
// (n_img, HIDDEN) fp16, plus grid_thw for rope_index.
struct VisualFeatures {
    std::vector<uint16_t> image_features;   // (n_img * HIDDEN)
    std::vector<uint16_t> deepstack[3];     // each (n_img * HIDDEN)
    int n_img = 0;
    int grid_t = 0, grid_h = 0, grid_w = 0;
};

class VisualEngine {
  public:
    VisualEngine(const std::shared_ptr<VulkanCommandPool> &cp,
                 const std::string &visual_vkopbin)
        : cmdpool(cp) {
        vrt = std::make_shared<core::Runtime>(cmdpool, visual_vkopbin,
                                              /*precision=*/1);
        vrt->set_backend_buffer(true);
        std::printf("=== LoadModel (visual) ===\n");
        vrt->LoadModel();
        std::printf("=== LoadModel (visual) done ===\n");
        check_visual_graph(*vrt);
    }

    // The graph takes grid_thw as an input, so the pos_embed interpolation,
    // rotary tables and everything else derived from the grid are computed
    // inside it at run time (see qwen3vl_visual_dynamic.py). The only grid-free
    // constants left are the patch geometry, which image_preproc.hpp must
    // describe exactly. Verify before the first image so a mismatch fails
    // loudly at load instead of silently mis-slicing pixel_values.
    static void check_visual_graph(core::Runtime &rt) {
        auto pv = rt.GetInput("pixel_values");
        if (!pv)
            throw std::runtime_error("visual graph has no pixel_values input");
        auto g = rt.GetInput("grid_thw");
        if (!g)
            throw std::runtime_error(
                "visual graph has no grid_thw input — it is a static-grid "
                "export; re-export with the current qwen3vl_export_onnx.py");
        if (g->dtype() != typeid(int64_t))
            throw std::runtime_error("visual grid_thw input is not int64");
        auto s = pv->getShape();
        const int row = export_::kRow;
        if (s.size() != 2 || s[1] != row) {
            char buf[384];
            std::snprintf(buf, sizeof(buf),
                          "visual graph pixel_values [%d,%d] does not match "
                          "compiled constants (want [seq_len,%d] with "
                          "patch=%d temporal=%d chans=%d). The graph was "
                          "exported for a different vision config — re-export "
                          "it with a matching model.",
                          s.empty() ? 0 : s[0], s.size() > 1 ? s[1] : 0, row,
                          export_::kPatch, export_::kTemporalPatch,
                          export_::kInChans);
            throw std::runtime_error(buf);
        }
        std::printf("[visual] graph pixel_values [%d,%d] + grid_thw int64 "
                    "matches patch=%d temporal=%d merge=%d chans=%d (dynamic "
                    "grid)\n",
                    s[0], s[1], export_::kPatch, export_::kTemporalPatch,
                    export_::kMerge, export_::kInChans);
    }

    // Encode one image from a file path (any size: smart_resize first).
    VisualFeatures run(const std::string &image_path) {
        int w = 0, h = 0;
        auto pr = export_::preprocess_image_file(image_path, &h, &w);
        return run_preproc(pr, image_path.c_str(), w, h);
    }

    // Encode already-decoded HWC RGB pixels (the HTTP path receives bytes).
    VisualFeatures run_rgb(const uint8_t *hwc, int w, int h,
                           const std::string &label) {
        auto pr = export_::preprocess_image_auto(hwc, h, w, 3);
        return run_preproc(pr, label.c_str(), w, h);
    }

    // Encode an encoded image (PNG/JPEG/... bytes): decode, smart_resize,
    // preprocess, then run the tower.
    VisualFeatures run_encoded(const std::string &bytes,
                               const std::string &label) {
        int w = 0, h = 0;
        auto pr = export_::preprocess_image_bytes(bytes, &h, &w);
        return run_preproc(pr, label.c_str(), w, h);
    }

  private:
    VisualFeatures run_preproc(const export_::PreprocResult &pr,
                               const char *label, int orig_w, int orig_h) {
        VisualFeatures vf;
        if (pr.pixel_values_fp16.empty())
            throw std::runtime_error(
                std::string("image could not be preprocessed (bad aspect "
                            "ratio or size): ") +
                label + " (" + std::to_string(orig_w) + "x" +
                std::to_string(orig_h) + ")");
        std::printf("[visual] image %s  %dx%d -> %dx%d\n", label, orig_w,
                    orig_h, pr.grid_w * export_::kPatch,
                    pr.grid_h * export_::kPatch);
        vf.grid_t = pr.grid_t;
        vf.grid_h = pr.grid_h;
        vf.grid_w = pr.grid_w;
        // n_img (LLM image-token count) = visual pixel seq_len / merge^2. The
        // visual encoder consumes seq_len = grid_t*grid_h*grid_w patches
        // (pre-merge) but emits image_features of (n_img, HIDDEN) where n_img
        // = that / merge^2 (the spatial merge happens inside the visual
        // graph). For 224x224: seq_len=196, n_img=49.
        vf.n_img =
            pr.seq_len / (export_::kMerge * export_::kMerge);
        std::printf("[visual] grid_thw=[%d,%d,%d] n_img=%d seq_len=%d\n",
                    vf.grid_t, vf.grid_h, vf.grid_w, vf.n_img, pr.seq_len);
        if (pr.seq_len != pr.grid_t * pr.grid_h * pr.grid_w) {
            char buf[256];
            std::snprintf(buf, sizeof(buf),
                          "preprocess produced seq_len=%d but grid=[%d,%d,%d] "
                          "(=%d patches)",
                          pr.seq_len, pr.grid_t, pr.grid_h, pr.grid_w,
                          pr.grid_t * pr.grid_h * pr.grid_w);
            throw std::runtime_error(buf);
        }

        // grid_thw drives the whole grid-derived half of the graph (pos_embed
        // interpolation table lookup, rotary, merge order), so it is a real
        // input now — one row per image, (1,3) int64 {t,h,w}.
        // Each image can have its own grid, so the previous image's recorded
        // graph (and its shape-derived tensors) must not be replayed against
        // the new shapes.
        vrt->invalidate_replay();
        const int64_t gthw[3] = {vf.grid_t, vf.grid_h, vf.grid_w};
        fill_i64_input(vrt, "grid_thw", {1u, 3u}, gthw);
        upload_input(cmdpool, vrt->GetInput("grid_thw"));
        vrt->ResizeInput("pixel_values",
                         {static_cast<uint32_t>(pr.seq_len),
                          static_cast<uint32_t>(pr.row)});
        auto t = vrt->GetInput("pixel_values");
        core::as_tensor<uint16_t>(t)->fillToCPU(pr.pixel_values_fp16.data());
        core::as_tensor<uint16_t>(t)->copyToGPU(cmdpool);
        double ms = vrt->Run();
        vrt->ReadResult();
        std::printf("[visual] run %.1fms\n", ms);

        const char *outs[] = {"image_features", "deepstack_features_0",
                              "deepstack_features_1", "deepstack_features_2"};
        std::vector<uint16_t> *dsts[] = {&vf.image_features, &vf.deepstack[0],
                                         &vf.deepstack[1], &vf.deepstack[2]};
        for (int i = 0; i < 4; ++i) {
            auto o = vrt->GetOutput(outs[i]);
            if (!o)
                throw std::runtime_error(std::string("no visual output ") +
                                         outs[i]);
            auto og = core::as_tensor<uint16_t>(o);
            og->copyToCPU(cmdpool);
            *dsts[i] = og->data();
        }
        return vf;
    }

    std::shared_ptr<core::Runtime> vrt;
    std::shared_ptr<VulkanCommandPool> cmdpool;
};

}  // namespace llm
}  // namespace vkop

#endif  // LLM_EXPORTER_DRIVER_VISUAL_ENGINE_HPP_
