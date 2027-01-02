// g9-video-test MODEL.gguf MMPROJ.gguf --images FILE...: the pictures of one request, read or refused, and the peak memory.
// g9-video-test MODEL.gguf MMPROJ.gguf VIDEO [--encode] [--fps F] [--max N]: CPU, no GPU. Ruby's video path
// (src/text/video.cpp) against llama.cpp mtmd's own video helper on the same file, in one user turn: the same text
// tokens, the same frame pairs (grid, rows), and with --encode the same encoder rows (bitwise). With --fps / --max other
// than 2 / 768 only Ruby's layout is printed (mtmd fixes 2 fps).
#include "text.h"
#include "vision.h"
#include "chat.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>
#include <sys/resource.h>

using namespace g9;

static std::string detok(const Text & tx, const std::vector<int32_t> & t) {
    std::string s;
    for (auto x : t) s += tx.piece(x, true);
    return s;
}

struct Lay { bool img; std::vector<int32_t> toks; int nx = 0, ny = 0; std::vector<float> embd; };

static std::vector<Lay> layout(Vision & vis, mtmd_input_chunks * ch, bool encode, int n_embd) {
    std::vector<Lay> out;
    for (size_t i = 0; i < mtmd_input_chunks_size(ch); ++i) {
        const mtmd_input_chunk * c = mtmd_input_chunks_get(ch, i);
        Lay l;
        l.img = mtmd_input_chunk_get_type(c) == MTMD_INPUT_CHUNK_TYPE_IMAGE;
        if (!l.img) {
            size_t n = 0;
            const llama_token * t = mtmd_input_chunk_get_tokens_text(c, &n);
            l.toks.assign(t, t + n);
        } else {
            const mtmd_image_tokens * im = mtmd_input_chunk_get_tokens_image(c);
            for (size_t k = 0; k < mtmd_input_chunk_get_n_tokens(c); ++k) {
                const mtmd_decoder_pos q = mtmd_image_tokens_get_decoder_pos(im, 0, k);
                l.nx = std::max(l.nx, (int) q.x + 1); l.ny = std::max(l.ny, (int) q.y + 1);
            }
            if (encode) {
                if (mtmd_encode_chunk(vis.ctx(), c) != 0) { fprintf(stderr, "encode failed\n"); exit(1); }
                const float * e = mtmd_get_output_embd(vis.ctx());
                l.embd.assign(e, e + mtmd_input_chunk_get_n_tokens(c) * (size_t) n_embd);
            }
        }
        out.push_back(std::move(l));
    }
    return out;
}

int main(int argc, char ** argv) {
    if (argc < 4) { fprintf(stderr, "usage: g9-video-test MODEL.gguf MMPROJ.gguf VIDEO [--encode] [--fps F] [--max N]\n"); return 1; }
    bool encode = false;
    VideoOpts vo; vo.fps = 2.0f; vo.max_frames = 768;
    const bool images = argc > 4 && !strcmp(argv[3], "--images");
    for (int i = 4; i < argc && !images; ++i) {
        if (!strcmp(argv[i], "--encode")) encode = true;
        else if (!strcmp(argv[i], "--fps")) vo.fps = (float) atof(argv[++i]);
        else if (!strcmp(argv[i], "--max")) vo.max_frames = atoi(argv[++i]);
        else { fprintf(stderr, "unknown arg %s\n", argv[i]); return 1; }
    }
    Text tx(argv[1]);
    Vision vis(argv[2], tx);
    if (!images && !vis.video()) { fprintf(stderr, "no video support (projector or ffmpeg)\n"); return 1; }
    if (images) {   // the pictures of one request: read, or refused with the reason; the peak memory either way
        std::vector<std::string> im;
        std::string q;
        for (int i = 4; i < argc; ++i) {
            std::ifstream f(argv[i], std::ios::binary);
            std::stringstream b; b << f.rdbuf();
            im.push_back(b.str()); q += vis.marker();
        }
        int code = 0;
        try { mtmd_input_chunks_free(vis.chunks(tx.chat_params({{"user", q + "What is this?"}}, true, false), im)); printf("read %zu pictures", im.size()); }
        catch (const std::exception & e) { printf("refused: %s", e.what()); code = 3; }
        struct rusage ru; getrusage(RUSAGE_SELF, &ru);
        printf(" (peak %ld MB)\n", ru.ru_maxrss / 1024);
        return code;
    }
    std::ifstream fi(argv[3], std::ios::binary);
    std::stringstream ss; ss << fi.rdbuf();
    const std::string bytes = ss.str();
    const auto p = tx.chat_params({{"user", std::string(vis.marker()) + "What happens in this video?"}}, true, false);
    const int E = llama_model_n_embd_inp(tx.model());   // projector output width = the LM's input width
    struct ChFree { void operator()(mtmd_input_chunks * c) const { mtmd_input_chunks_free(c); } };
    std::unique_ptr<mtmd_input_chunks, ChFree> ours(vis.chunks(p, std::vector<VisionMedia>{VisionMedia{bytes, true, vo}}));
    const VideoInfo vi = vis.videos.at(0);
    printf("ruby: %dx%d %d frames %.2f fps -> %d frames %dx%d, decode %.0f ms\n", vi.src_w, vi.src_h, vi.n_src, vi.src_fps, vi.n, vi.fw, vi.fh, vi.ms);
    const auto a = layout(vis, ours.get(), encode, E);
    int npair = 0, ntok = 0;
    for (auto & l : a) {
        if (l.img) { ++npair; ntok += l.nx * l.ny; printf("  [pair %dx%d]", l.nx, l.ny); }
        else { printf("  \"%s\"", detok(tx, l.toks).c_str()); ntok += (int) l.toks.size(); }
    }
    printf("\nruby: %d pairs, %d prompt tokens\n", npair, ntok);
    if (vo.fps != 2.0f || vo.max_frames != 768) return 0;
    // llama.cpp mtmd: the file as one media item; its helper sees a video and expands it with its own sampling
    std::unique_ptr<mtmd_input_chunks, ChFree> ref(vis.chunks(p, std::vector<std::string>{bytes}));
    const auto b = layout(vis, ref.get(), encode, E);
    bool same = a.size() == b.size();
    double maxd = 0;
    for (size_t i = 0; same && i < a.size(); ++i) {
        same = a[i].img == b[i].img && a[i].toks == b[i].toks && a[i].nx == b[i].nx && a[i].ny == b[i].ny;
        if (!same) printf("first difference at chunk %zu\n", i);
        if (same && encode && a[i].img) {
            if (a[i].embd.size() != b[i].embd.size()) { same = false; break; }
            for (size_t k = 0; k < a[i].embd.size(); ++k) maxd = std::max(maxd, (double) std::fabs(a[i].embd[k] - b[i].embd[k]));
        }
    }
    if (!same) {
        printf("mtmd:");
        for (auto & l : b) { if (l.img) printf("  [pair %dx%d]", l.nx, l.ny); else printf("  \"%s\"", detok(tx, l.toks).c_str()); }
        printf("\n");
    }
    printf("%s layout %s mtmd's (%zu vs %zu chunks)%s\n", same ? "PASS" : "FAIL", same ? "==" : "!=", a.size(), b.size(),
           encode ? (std::string(", encoder rows max |diff| ") + std::to_string(maxd)).c_str() : "");
    return same && maxd == 0 ? 0 : 2;
}
