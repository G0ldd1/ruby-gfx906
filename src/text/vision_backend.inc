#include "ggml-backend.h"
#include <hip/hip_runtime_api.h>
#include <sys/stat.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace g9 {

// VRAM the GPU encoder needs on top of the projector file: its compute buffer at the largest image (Qwen3-VL:
// 4,194,304 pixels; on gfx906 the card's use grew by 925 MiB over the loaded server), and room for the engine's own
// later allocations (fit counts them, but they are not all made at load)
static constexpr size_t VISION_GPU_WORK = (size_t) 1024 << 20;
static constexpr size_t VISION_GPU_KEEP = (size_t) 1024 << 20;
// an engine that has taken its own room already (hotrod) may need less kept free: G9_VISION_GPU_KEEP_MB
static size_t vision_gpu_keep() { const char * e = std::getenv("G9_VISION_GPU_KEEP_MB"); return e && *e ? (size_t) std::max(0, std::atoi(e)) << 20 : VISION_GPU_KEEP; }

size_t vision_gpu_need(size_t file, bool forced) { return file + VISION_GPU_WORK + (forced ? 0 : vision_gpu_keep()); }

// The encoder's device. Unset or 0: the CPU (the tools' default; g9-server sets auto). 1: Ruby's HIP device.
// auto: the HIP device when the free VRAM (the model is loaded by now) holds the projector and its buffers, else the CPU.
static const char * configure_vision_backend(mtmd_context_params & params, const std::string & mmproj) {
    const char * flag = std::getenv("G9_VISION_GPU");
    const bool autosel = flag && std::strcmp(flag, "auto") == 0, forced = flag && std::strcmp(flag, "1") == 0;
    params.use_gpu = false;
    if (!forced && !autosel) return "CPU";

    int device = 0;
    const hipError_t status = hipGetDevice(&device);
    if (status != hipSuccess) {
        if (autosel) return "CPU";
        throw std::runtime_error(std::string("Vision: cannot select the Ruby HIP device: ") + hipGetErrorString(status));
    }
    const std::string name = "ROCm" + std::to_string(device);
    ggml_backend_dev_t dev = ggml_backend_dev_by_name(name.c_str());
    if (!dev) {
        if (autosel) return "CPU";   // a build without -DGGML_HIP=ON
        throw std::runtime_error("Vision: " + name + " unavailable for G9_VISION_GPU=1; configure with -DGGML_HIP=ON");
    }
    if (autosel) {
        size_t free = 0, total = 0;
        struct stat st {};
        const size_t file = stat(mmproj.c_str(), &st) == 0 ? (size_t) st.st_size : 0;
        const size_t need = vision_gpu_need(file, false);
        if (hipMemGetInfo(&free, &total) != hipSuccess || free < need) {
            fprintf(stderr, "Vision: image encoder on the CPU: %.1f GB of VRAM free, the GPU encoder needs %.1f GB "
                            "(a smaller --ctx leaves room; G9_VISION_GPU=0 picks the CPU without this note)\n", free / 1e9, need / 1e9);
            return "CPU";
        }
    }
    params.use_gpu = true;
    params.device = dev;
    return ggml_backend_dev_name(dev);
}

} // namespace g9
