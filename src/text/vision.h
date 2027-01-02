// Image input. The vision encoder + projector (the mmproj GGUF) runs in vendored llama.cpp mtmd; the
// decoder consumes text tokens or projected image rows. Qwen uses M-RoPE grid positions and Inkling uses sequential positions.
#pragma once
#include <cstdint>
#include <list>
#include <string>
#include <vector>
#include "video.h"

struct mtmd_context;
struct mtmd_input_chunks;
struct llama_model;
struct llama_vocab;
struct common_chat_params;

namespace g9 {

class Text;

struct VisionSeg {
    bool image = false;
    std::vector<int32_t> toks;   // text segment
    std::vector<float> embd;     // image segment: nx * ny rows of n_embd floats
    int nx = 0, ny = 0;          // M-RoPE grid; sequential (seq): nx = rows, ny = 1
    bool seq = false;            // image segment: one ordinary decoder position a row (Inkling), not the M-RoPE grid
    std::string id;              // image segment: SHA-256 of the image file (mtmd), for prefix reuse
};

struct VisionMedia {             // one marker's media: an image file, or a video file (video.h)
    std::string bytes;
    bool video = false;
    VideoOpts vo;
};

// the free VRAM an encoder of a projector file this large asks for, to run on the card. forced: G9_VISION_GPU=1, which keeps nothing spare
size_t vision_gpu_need(size_t file, bool forced);

class Vision {
public:
    // n_threads: encoder CPU threads (0: all cores)
    Vision(const std::string & mmproj, const Text & tx, int n_threads = 0);
    Vision(const std::string & mmproj, llama_model * model, int n_threads = 0);   // model: vocab-only or full (g9-vkld reference)
    ~Vision();
    const char * marker() const;   // put this in a message's content where an image goes
    // a rendered chat prompt (marker() once per image, in order) + the images' file bytes (jpg, png, ...) ->
    // segments, images encoded. Template text parses special tokens, user content does not (as Text).
    std::vector<VisionSeg> segments(const common_chat_params & p, const std::vector<std::string> & images, int n_embd);
    // the same prompt as llama.cpp mtmd chunks (not encoded); the caller frees them (mtmd_input_chunks_free)
    mtmd_input_chunks * chunks(const common_chat_params & p, const std::vector<std::string> & images);
    // the same with videos among the media: a video's marker becomes its timestamps and frame pairs (video.h).
    // video_budget > 0: the videos' image tokens together stay under it (fewer frames), in prompt order
    std::vector<VisionSeg> segments(const common_chat_params & p, const std::vector<VisionMedia> & media, int n_embd);
    mtmd_input_chunks * chunks(const common_chat_params & p, const std::vector<VisionMedia> & media);
    bool video() const { return video_; }   // video input works (Qwen3-VL style projector, ffmpeg on PATH)
    int video_budget = 0;
    std::vector<VideoInfo> videos;   // the last chunks() call's videos
    mtmd_context * ctx() const { return ctx_; }
    const char * encoder_backend() const { return encoder_backend_; }
    double encode_ms = 0;          // the last segments() call's encoder time
    int cache_hits = 0;            // the last segments() call's images taken from the encoder cache
    size_t cache_max = (size_t) 512 << 20;   // encoder cache: bytes of image rows kept (LRU by image id); 0: off
private:
    bool sequential() const;       // the decoder takes image rows at ordinary sequential positions (no M-RoPE)
    std::string proj_type;         // the mmproj's projector type (clip.vision.projector_type)
    int proj_width = -1;           // inkling2v: the encoder's output width (its last projection tensor); -1 unknown or inconsistent
    std::vector<int32_t> mark_from_[2];   // an image's start and end as mtmd writes them, where the model has tokens of its own (mark_to_)
    int32_t mark_to_[2] = {-1, -1};
    const llama_vocab * vocab_ = nullptr;
    mtmd_context * ctx_ = nullptr;
    const char * encoder_backend_ = "CPU";
    bool video_ = false;
    std::list<std::pair<std::string, std::vector<float>>> cache_;   // image id -> its rows, most recent first
    size_t cache_bytes_ = 0;
};

} // namespace g9
