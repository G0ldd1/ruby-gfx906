// g9-lab MODEL.gguf [--fifo PATH] [--idle-exit SEC] [--ctx N] [--prompt TEXT | --prompt-file PATH] [--prompt-tokens N]
// Live kernel-swap bench (Qwen models): loads the model once, keeps the weights on the GPU and reads commands (one a
// line) from stdin or a fifo. Any engine kernel can be swapped for a kernel from a code object (hipModuleLoad +
// hipModuleGetFunction) without a rebuild or a reload: this binary defines hipLaunchKernel, which every <<<>>>
// launch of the engine calls, and sends a swapped kernel's launches to hipModuleLaunchKernel with the same grid,
// block, shared memory, stream and arguments. A replacement kernel takes the built-in one's parameter list. Other
// binaries are untouched (the interposer is only linked here). scripts/lab.sh serves it under gpuq, sends commands
// and builds code objects with the engine's flags (lab.sh co).
//
// Commands (each reply ends with "## done N"):
//   pp N [runs]            prefill of N fixed pseudo-random tokens (g9-gen --pp's), runs (3) times: s and tok/s each
//   chunk [runs]           pp of one prefill chunk (pchunk tokens)
//   tg N [runs]            prompt prefill, then N greedy decode steps timed: tok/s, a hash of the ids
//   ref [K]                reference with the built-in kernels (swaps bypassed): every prompt row's logits (GEMM
//                          prefill) and K (16) greedy decode steps
//   check                  the same with the swaps: max |diff| of the logits and top-1 matches vs ref (decode fed ref's
//                          tokens); "IDENTICAL" when every logit is bit-equal
//   kernels [PAT]          the engine's kernels (from this binary's symbol table) matching PAT; with trace on, those
//                          launched since, with launch counts, most first
//   trace on|off|reset     count launches per kernel
//   swap PAT FILE.co [FN]  launches of the one built-in kernel matching PAT (a substring of its demangled or mangled
//                          name, or #index from kernels) go to FN in FILE.co (default: the built-in's own mangled name,
//                          so the engine source rebuilt as a code object is a no-op swap)
//   swapall FILE.co [PAT]  swap every built-in kernel (matching PAT) whose mangled name FILE.co defines
//   swaps                  the active swaps with their launch counts
//   revert PAT|all         back to the built-in kernel(s)
//   prompt TEXT | prompt-file PATH   the prompt of tg / ref / check (then cut to --prompt-tokens)
//   quit
#include "gguf_file.h"
#include "adapter.h"
#include "config.h"
#include "qwen35.h"
#include "text.h"
#include "fit.h"
#include "mv.h"
#include <hip/hip_runtime.h>
#include <dlfcn.h>
#include <link.h>
#include <elf.h>
#include <cxxabi.h>
#include <poll.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

using namespace g9;
using clk = std::chrono::steady_clock;

namespace lab {
struct Kern { std::string mangled, name; const void * handle; };
std::vector<Kern> kerns;                              // kernel handles of this executable (ELF .symtab)
std::unordered_map<const void *, int> by_handle;
std::vector<std::pair<std::string, const void *>> objs;   // every data object of this executable (device globals among them)
struct Module {
    hipModule_t m = nullptr; std::string file;
    ~Module() { if (m) (void) hipModuleUnload(m); }
};
struct Swap { int k; std::shared_ptr<Module> mod; std::string fn_name; hipFunction_t fn; long hits = 0; };
std::unordered_map<const void *, Swap> swaps;
std::unordered_map<const void *, long> seen;           // launches a handle while tracing
bool on = false, trace = false, bypass = false;
long unknown = 0;
void update() { on = trace || !swaps.empty(); }
} // namespace lab

// every engine <<<>>> launch comes here (the host stub calls hipLaunchKernel with the kernel handle)
extern "C" hipError_t hipLaunchKernel(const void * f, dim3 g, dim3 b, void ** args, size_t shm, hipStream_t s) {
    using Fn = hipError_t (*)(const void *, dim3, dim3, void **, size_t, hipStream_t);
    static const Fn real = (Fn) dlsym(RTLD_NEXT, "hipLaunchKernel");
    if (lab::on) {
        if (lab::trace) ++lab::seen[f];
        if (!lab::bypass) {
            auto it = lab::swaps.find(f);
            if (it != lab::swaps.end()) {
                ++it->second.hits;
                return hipModuleLaunchKernel(it->second.fn, g.x, g.y, g.z, b.x, b.y, b.z, (unsigned) shm, s, args, nullptr);
            }
        }
    }
    return real(f, g, b, args, shm, s);
}

static std::string demangle(const char * m) {
    int st = 0;
    char * d = abi::__cxa_demangle(m, nullptr, nullptr, &st);
    std::string r = d ? d : m;
    free(d);
    return r;
}

// kernel handles: data objects whose demangled name is a function signature (the HIP host-side kernel handle)
static void load_kernels() {
    uintptr_t base = 0;
    dl_iterate_phdr([](dl_phdr_info * i, size_t, void * d) { *(uintptr_t *) d = i->dlpi_addr; return 1; }, &base);   // first: the executable
    std::ifstream fi("/proc/self/exe", std::ios::binary);
    std::vector<char> buf((std::istreambuf_iterator<char>(fi)), std::istreambuf_iterator<char>());
    if (buf.size() < sizeof(Elf64_Ehdr)) return;
    const auto * eh = (const Elf64_Ehdr *) buf.data();
    const auto * sh = (const Elf64_Shdr *) (buf.data() + eh->e_shoff);
    for (int i = 0; i < eh->e_shnum; ++i) {
        if (sh[i].sh_type != SHT_SYMTAB) continue;
        const auto * sy = (const Elf64_Sym *) (buf.data() + sh[i].sh_offset);
        const char * str = buf.data() + sh[sh[i].sh_link].sh_offset;
        for (size_t j = 0; j < sh[i].sh_size / sizeof(Elf64_Sym); ++j) {
            if (ELF64_ST_TYPE(sy[j].st_info) != STT_OBJECT || !sy[j].st_value) continue;
            const char * nm = str + sy[j].st_name;
            if (!*nm) continue;
            lab::objs.push_back({nm, (const void *) (base + sy[j].st_value)});
            if (strncmp(nm, "_Z", 2)) continue;
            const std::string dn = demangle(nm);
            if (dn.empty() || dn.back() != ')' || dn.find("guard variable") != std::string::npos) continue;
            const void * h = (const void *) (base + sy[j].st_value);
            if (lab::by_handle.count(h)) continue;
            lab::by_handle[h] = (int) lab::kerns.size();
            lab::kerns.push_back({nm, dn, h});
        }
    }
}

static std::vector<int> match(const std::string & pat) {
    std::vector<int> r;
    if (!pat.empty() && pat[0] == '#') {
        const int i = atoi(pat.c_str() + 1);
        if (i >= 0 && i < (int) lab::kerns.size()) r.push_back(i);
        return r;
    }
    for (int i = 0; i < (int) lab::kerns.size(); ++i)
        if (lab::kerns[i].mangled == pat) return {i};
    for (int i = 0; i < (int) lab::kerns.size(); ++i)
        if (lab::kerns[i].name.find(pat) != std::string::npos || lab::kerns[i].mangled.find(pat) != std::string::npos) r.push_back(i);
    return r;
}

static std::shared_ptr<lab::Module> load_module(const std::string & file, std::string & err) {
    auto m = std::make_shared<lab::Module>();
    m->file = file;
    const hipError_t e = hipModuleLoad(&m->m, file.c_str());
    if (e != hipSuccess) { err = "hipModuleLoad " + file + ": " + hipGetErrorString(e); m->m = nullptr; return nullptr; }
    // the module's device globals start from its own initialisers: copy the engine's current values (e.g. g9_gdn_sig,
    // set by the Qwen35 constructor) into every global the module shares a name with
    int ng = 0;
    for (auto & o : lab::objs) {
        hipDeviceptr_t dp; size_t sz = 0;
        if (hipModuleGetGlobal(&dp, &sz, m->m, o.first.c_str()) != hipSuccess || !sz) continue;
        std::vector<char> tmp(sz);
        if (hipMemcpyFromSymbol(tmp.data(), o.second, sz, 0, hipMemcpyDeviceToHost) != hipSuccess) continue;
        if (hipMemcpyHtoD(dp, tmp.data(), sz) == hipSuccess) ++ng;
    }
    (void) hipGetLastError();
    printf("loaded %s: %d device globals synced from the engine\n", file.c_str(), ng);
    return m;
}

static int argmax(const float * v, int n) {
    int b = 0;
    for (int i = 1; i < n; ++i) if (v[i] > v[b]) b = i;
    return b;
}

static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v.empty() ? 0 : v[v.size() / 2]; }

static int run(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: g9-lab MODEL.gguf [--fifo PATH] [--idle-exit SEC] [--ctx N] [--prompt T | --prompt-file P] [--prompt-tokens N]\n"); return 1; }
    setvbuf(stdout, nullptr, _IOLBF, 0);
    std::string fifo, prompt = "The history of the Roman Empire is traditionally divided into five periods.", pfile;
    int idle = 0, n_ctx = 4096, ptoks_max = 600;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() { if (i + 1 >= argc) { fprintf(stderr, "g9-lab: %s needs a value\n", a.c_str()); exit(1); } return std::string(argv[++i]); };
        if (a == "--fifo") fifo = next();
        else if (a == "--idle-exit") idle = std::stoi(next());
        else if (a == "--ctx") n_ctx = std::stoi(next());
        else if (a == "--prompt") prompt = next();
        else if (a == "--prompt-file") pfile = next();
        else if (a == "--prompt-tokens") ptoks_max = std::stoi(next());
        else { fprintf(stderr, "g9-lab: unknown arg %s\n", a.c_str()); return 1; }
    }
    load_kernels();
    Text tx(argv[1]);
    GGUFFile f;
    f.open(argv[1]);
    adapter_from_env(f);
    ModelConfig mc = load_config_or_exit(f, "g9-lab");
    if (mc.arch != Arch::QWEN35) { fprintf(stderr, "g9-lab: Qwen models only (this file is %s)\n", f.arch().c_str()); return 1; }
    std::unique_ptr<Qwen35> mp;
    try {
        vram_limit_from_env();
        fit_qwen_ctx(f, mc.qwen, false, false, 0, "", n_ctx, true, 1, argv[1]);
        QwenOptions o; o.n_ctx = n_ctx; o.load_mtp = false;
        mp = std::make_unique<Qwen35>(f, mc.qwen, o);
    } catch (const std::exception & e) { fprintf(stderr, "g9-lab: %s\n", e.what()); return 1; }
    Qwen35 & m = *mp;
    print_vram_use("g9-lab");
    const int V = m.n_vocab();
    hipStream_t st = m.stream();
    printf("g9-lab: %zu kernels in the symbol table, prefill chunk %d, ctx %d\n", lab::kerns.size(), m.pchunk(), n_ctx);

    std::vector<int32_t> ptoks;
    auto set_prompt = [&](const std::string & text) {
        ptoks = tx.tokenize(text, true, true);
        if ((int) ptoks.size() > ptoks_max) ptoks.resize(ptoks_max);
        printf("prompt: %zu tokens\n", ptoks.size());
    };
    auto read_file = [](const std::string & p, std::string & out) {
        std::ifstream fi(p, std::ios::binary);
        if (!fi) return false;
        std::stringstream ss; ss << fi.rdbuf(); out = ss.str();
        return true;
    };
    if (!pfile.empty()) { std::string t; if (!read_file(pfile, t)) { fprintf(stderr, "g9-lab: cannot read %s\n", pfile.c_str()); return 1; } set_prompt(t); }
    else set_prompt(prompt);

    // ref / check: every prompt row (prefill, all logits) and K decode steps
    struct Run { std::vector<float> pre, dec; std::vector<int32_t> toks; int np = 0; };
    Run ref, cur;
    auto run_check = [&](Run & r, int K, const std::vector<int32_t> * feed) {
        const int P = (int) ptoks.size();
        m.reset();
        r.np = P; r.pre.assign((size_t) P * V, 0.0f); r.dec.assign((size_t) K * V, 0.0f); r.toks.clear();
        m.prefill(ptoks.data(), P, false, r.pre.data());
        G9_CK(hipStreamSynchronize(st));
        int y = argmax(r.pre.data() + (size_t) (P - 1) * V, V);
        for (int k = 0; k < K; ++k) {
            const int t = feed ? (*feed)[k] : y;
            r.toks.push_back(t);
            m.decode(t);
            m.logits_to_host(r.dec.data() + (size_t) k * V);
            y = argmax(r.dec.data() + (size_t) k * V, V);
        }
    };
    auto compare = [&](const std::vector<float> & a, const std::vector<float> & b, int rows, double & mx, int & mrow, int & top) {
        mx = 0; mrow = -1; top = 0;
        for (int r = 0; r < rows; ++r) {
            const float * x = a.data() + (size_t) r * V, * y = b.data() + (size_t) r * V;
            for (int i = 0; i < V; ++i) {
                const double d = std::fabs((double) x[i] - (double) y[i]);
                if (d > mx || (std::isnan(d) && !std::isnan(mx))) { mx = d; mrow = r; }
            }
            top += argmax(x, V) == argmax(y, V);
        }
    };

    std::vector<int32_t> rt;
    auto rand_toks = [&](int n) {
        rt.resize(n);
        uint32_t r = 12345;
        for (auto & t : rt) { r = r * 1664525u + 1013904223u; t = (int32_t) (r % (uint32_t) V); }
    };
    auto do_pp = [&](int n, int runs) {
        rand_toks(n);
        std::vector<double> ts;
        for (int run = 0; run < runs; ++run) {
            m.reset();
            G9_CK(hipStreamSynchronize(st));
            const auto a = clk::now();
            m.prefill(rt.data(), n, false);
            G9_CK(hipStreamSynchronize(st));
            const double s = std::chrono::duration<double>(clk::now() - a).count();
            ts.push_back(s);
            printf("pp%d run %d: %.4f s (%.1f tok/s)\n", n, run, s, n / s);
        }
        const double md = median(ts);
        printf("pp%d median %.4f s (%.1f tok/s)\n", n, md, n / md);
    };

    // command input: stdin, or a fifo kept open read-write (no EOF when a writer leaves)
    int fd = 0;
    if (!fifo.empty()) {
        struct stat sb;
        if (stat(fifo.c_str(), &sb) != 0 && mkfifo(fifo.c_str(), 0600) != 0) { perror("mkfifo"); return 1; }
        fd = open(fifo.c_str(), O_RDWR);
        if (fd < 0) { perror("open fifo"); return 1; }
    }
    long seq = 0;
    printf("## ready\n");
    std::string pend;
    auto last = clk::now();
    for (bool quit = false; !quit;) {
        size_t nl;
        while ((nl = pend.find('\n')) == std::string::npos) {
            pollfd p{fd, POLLIN, 0};
            const int pr = poll(&p, 1, 1000);
            if (pr > 0) {
                char b[4096];
                const ssize_t n = read(fd, b, sizeof b);
                if (n <= 0) { if (fifo.empty()) { quit = true; break; } continue; }
                pend.append(b, (size_t) n);
                last = clk::now();
            } else if (idle > 0 && std::chrono::duration<double>(clk::now() - last).count() > idle) {
                printf("g9-lab: idle for %d s, exiting\n", idle);
                quit = true; break;
            }
        }
        if (quit) break;
        std::string line = pend.substr(0, nl);
        pend.erase(0, nl + 1);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || line[0] == '#') continue;
        std::istringstream is(line);
        std::string cmd; is >> cmd;
        std::vector<std::string> a;
        for (std::string w; is >> w;) a.push_back(w);
        ++seq;
        printf("> %s\n", line.c_str());
        try {
            if (cmd == "quit") quit = true;
            else if (cmd == "pp") do_pp(a.size() > 0 ? std::stoi(a[0]) : 512, a.size() > 1 ? std::stoi(a[1]) : 3);
            else if (cmd == "chunk") do_pp(m.pchunk() > 0 ? m.pchunk() : 512, a.size() > 0 ? std::stoi(a[0]) : 3);
            else if (cmd == "tg") {
                const int n = a.size() > 0 ? std::stoi(a[0]) : 128, runs = a.size() > 1 ? std::stoi(a[1]) : 1;
                if ((int) ptoks.size() + n > n_ctx) throw std::runtime_error("prompt + n exceeds ctx");
                std::vector<double> ts;
                for (int run = 0; run < runs; ++run) {
                    m.reset();
                    m.prefill(ptoks.data(), (int) ptoks.size(), false);
                    int32_t y; float v;
                    m.topk_to_host(1, &y, &v);
                    uint64_t h = 1469598103934665603ull;
                    const auto t0 = clk::now();
                    for (int i = 0; i < n; ++i) {
                        m.decode(y);
                        m.topk_to_host(1, &y, &v);
                        h = (h ^ (uint64_t) y) * 1099511628211ull;
                    }
                    const double s = std::chrono::duration<double>(clk::now() - t0).count();
                    ts.push_back(s);
                    printf("tg%d run %d: %.4f s (%.2f tok/s) ids %016llx\n", n, run, s, n / s, (unsigned long long) h);
                }
                const double md = median(ts);
                printf("tg%d median %.4f s (%.2f tok/s)\n", n, md, n / md);
            } else if (cmd == "ref") {
                const int K = a.size() > 0 ? std::stoi(a[0]) : 16;
                lab::bypass = true;
                try { run_check(ref, K, nullptr); } catch (...) { lab::bypass = false; throw; }
                lab::bypass = false;
                printf("ref: %d prompt rows + %d decode steps (built-in kernels)\n", ref.np, K);
            } else if (cmd == "check") {
                if (ref.np == 0) throw std::runtime_error("no ref (run ref first)");
                if (ref.np != (int) ptoks.size()) throw std::runtime_error("the prompt changed since ref");
                const int K = (int) ref.toks.size();
                run_check(cur, K, &ref.toks);
                double mp, md; int rp, rd, tp, td;
                compare(ref.pre, cur.pre, ref.np, mp, rp, tp);
                compare(ref.dec, cur.dec, K, md, rd, td);
                const bool same = ref.pre == cur.pre && ref.dec == cur.dec;
                printf("check prefill %d rows: max|diff| %.6g (row %d), top-1 %d/%d; decode %d steps: max|diff| %.6g (step %d), top-1 %d/%d -> %s\n",
                       ref.np, mp, rp, tp, ref.np, K, md, rd, td, K, same ? "IDENTICAL" : (tp == ref.np && td == K ? "same top-1" : "TOP-1 DIFFERS"));
            } else if (cmd == "trace") {
                const std::string w = a.empty() ? "on" : a[0];
                if (w == "on" || w == "reset") lab::seen.clear();
                if (w == "on") lab::trace = true; else if (w == "off") lab::trace = false;
                lab::update();
                printf("trace %s\n", lab::trace ? "on" : "off");
            } else if (cmd == "kernels") {
                const std::string pat = a.empty() ? "" : a[0];
                if (!lab::seen.empty()) {
                    std::vector<std::pair<long, const void *>> v;
                    for (auto & s : lab::seen) v.push_back({s.second, s.first});
                    std::sort(v.begin(), v.end(), [](auto & x, auto & y) { return x.first > y.first; });
                    for (auto & e : v) {
                        auto it = lab::by_handle.find(e.second);
                        const std::string nm = it == lab::by_handle.end() ? "(not in the symbol table)" : lab::kerns[it->second].name;
                        if (!pat.empty() && nm.find(pat) == std::string::npos) continue;
                        printf("%8ld  #%-5d %s\n", e.first, it == lab::by_handle.end() ? -1 : it->second, nm.c_str());
                    }
                } else {
                    int n = 0;
                    for (int i = 0; i < (int) lab::kerns.size(); ++i)
                        if (pat.empty() || lab::kerns[i].name.find(pat) != std::string::npos) {
                            if (++n > 200) { printf("... (more; narrow the pattern)\n"); break; }
                            printf("#%-5d %s\n", i, lab::kerns[i].name.c_str());
                        }
                }
            } else if (cmd == "swap") {
                if (a.size() < 2) throw std::runtime_error("swap PAT FILE.co [FN]");
                const auto ms = match(a[0]);
                if (ms.size() != 1) {
                    printf("%zu kernels match %s%s\n", ms.size(), a[0].c_str(), ms.empty() ? "" : ":");
                    for (size_t i = 0; i < ms.size() && i < 30; ++i) printf("  #%d %s\n", ms[i], lab::kerns[ms[i]].name.c_str());
                    throw std::runtime_error("swap needs exactly one kernel");
                }
                const auto & k = lab::kerns[ms[0]];
                std::string err;
                auto mod = load_module(a[1], err);
                if (!mod) throw std::runtime_error(err);
                const std::string fn = a.size() > 2 ? a[2] : k.mangled;
                hipFunction_t fp;
                const hipError_t e = hipModuleGetFunction(&fp, mod->m, fn.c_str());
                if (e != hipSuccess) throw std::runtime_error("hipModuleGetFunction " + fn + ": " + hipGetErrorString(e));
                G9_CK(hipStreamSynchronize(st));
                lab::swaps[k.handle] = {ms[0], mod, fn, fp, 0};
                lab::update();
                printf("swapped #%d %s -> %s:%s\n", ms[0], k.name.c_str(), a[1].c_str(), demangle(fn.c_str()).c_str());
            } else if (cmd == "swapall") {
                if (a.empty()) throw std::runtime_error("swapall FILE.co [PAT]");
                std::string err;
                auto mod = load_module(a[0], err);
                if (!mod) throw std::runtime_error(err);
                const std::string pat = a.size() > 1 ? a[1] : "";
                G9_CK(hipStreamSynchronize(st));
                int n = 0;
                for (int i = 0; i < (int) lab::kerns.size(); ++i) {
                    const auto & k = lab::kerns[i];
                    if (!pat.empty() && k.name.find(pat) == std::string::npos) continue;
                    hipFunction_t fp;
                    if (hipModuleGetFunction(&fp, mod->m, k.mangled.c_str()) != hipSuccess) continue;
                    lab::swaps[k.handle] = {i, mod, k.mangled, fp, 0};
                    ++n;
                }
                (void) hipGetLastError();
                lab::update();
                printf("swapped %d kernels to %s\n", n, a[0].c_str());
            } else if (cmd == "swaps") {
                for (auto & s : lab::swaps)
                    printf("%10ld  #%-5d %s -> %s\n", s.second.hits, s.second.k, lab::kerns[s.second.k].name.c_str(), s.second.mod->file.c_str());
                printf("%zu swaps\n", lab::swaps.size());
            } else if (cmd == "revert") {
                G9_CK(hipStreamSynchronize(st));
                const std::string pat = a.empty() ? "all" : a[0];
                int n = 0;
                for (auto it = lab::swaps.begin(); it != lab::swaps.end();) {
                    const auto & k = lab::kerns[it->second.k];
                    if (pat == "all" || k.name.find(pat) != std::string::npos || k.mangled == pat || pat == "#" + std::to_string(it->second.k)) {
                        it = lab::swaps.erase(it); ++n;
                    } else ++it;
                }
                lab::update();
                printf("reverted %d\n", n);
            } else if (cmd == "set") {   // set KEY TYPE[/NxK] VALUE (VALUE -1 unsets)
                if (a.size() < 3) throw std::runtime_error("set KEY TYPE[/NxK] VALUE");
                std::string err;
                if (!tune_set(a[0], a[1], std::stoi(a[2]), &err)) throw std::runtime_error(err);
                printf("set %s %s %s\n", a[0].c_str(), a[1].c_str(), a[2].c_str());
            } else if (cmd == "record") {   // record on|off: which (key, type, NxK) the engine looks up; off prints them
                const bool on = !a.empty() && a[0] == "on";
                if (on) tune_record(true);
                else { G9_CK(hipStreamSynchronize(st)); tune_record(false); printf("%s", tune_seen().c_str()); }
            } else if (cmd == "tune") {
                printf("%s", tune_dump().c_str());
            } else if (cmd == "tune-load") {
                if (a.empty()) throw std::runtime_error("tune-load FILE");
                printf("loaded %d entries\n", tune_load(a[0]));
            } else if (cmd == "tune-save") {
                if (a.empty()) throw std::runtime_error("tune-save FILE");
                std::ofstream o(a[0]);
                o << "# g9-lab tune table: key type[/NxK] value\n" << tune_dump();
                if (!o) throw std::runtime_error("cannot write " + a[0]);
                printf("saved %s\n", a[0].c_str());
            } else if (cmd == "prompt") {
                std::string t = line.substr(line.find("prompt") + 6);
                while (!t.empty() && t[0] == ' ') t.erase(0, 1);
                set_prompt(t);
            } else if (cmd == "prompt-file") {
                std::string t;
                if (a.empty() || !read_file(a[0], t)) throw std::runtime_error("cannot read the prompt file");
                set_prompt(t);
            } else printf("error: unknown command %s\n", cmd.c_str());
        } catch (const std::exception & e) {
            (void) hipGetLastError();
            printf("error: %s\n", e.what());
        }
        printf("## done %ld\n", seq);
    }
    return 0;
}


// Nothing in this tool may end the process with an uncaught exception: a file it cannot run is a clean exit 1.
int main(int argc, char ** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception & e) {
        fprintf(stderr, "g9-lab: %s\n", e.what());
        return 1;
    }
}
