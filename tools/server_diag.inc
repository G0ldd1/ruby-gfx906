// server_diag.inc: GET /v1/diag for g9-server (included once, just before main), for bug reports (examples/chat.py
// /issue) and throttle visibility. Read-only; behind --api-key like every route but /health. It never returns the
// key, the key file, environment variables, request contents or full paths (file names only, log lines included).
//   g9diag::log_init()          first thing in main: stderr keeps printing as before and the last 200 lines are kept
//   g9diag::Diag d(info); d.start(busy); d.routes(svr)
// Throttle: while a request runs, every 2 s each visible GPU's shader clock and power cap are read from sysfs. A clock
// under 75 % of its top DPM level (or under G9_THROTTLE_MHZ, for tests) with the GPU busy, twice in a row, or a cap
// under 85 % of the cap at start, logs one line a minute a GPU ("g9-server: gpu0 throttled: ...") and shows in
// /v1/diag ("throttle": {"active": true} for 30 s after the last throttled sample).
#include <sys/utsname.h>
#include <unistd.h>
#include <dirent.h>
#include <sys/stat.h>

namespace g9diag {

static std::mutex lg_mu;
static std::deque<std::string> lg_lines;
static std::string lg_part;

static ssize_t lg_write(void *, const char * b, size_t n) {
    for (size_t done = 0; done < n;) {   // the console first, unchanged
        const ssize_t w = ::write(2, b + done, n - done);
        if (w <= 0) break;
        done += (size_t) w;
    }
    std::lock_guard<std::mutex> lk(lg_mu);
    lg_part.append(b, n);
    size_t p;
    while ((p = lg_part.find('\n')) != std::string::npos) {
        lg_lines.push_back(lg_part.substr(0, p));
        lg_part.erase(0, p + 1);
        if (lg_lines.size() > 200) lg_lines.pop_front();
    }
    if (lg_part.size() > 4096) lg_part.clear();
    return (ssize_t) n;
}

static void log_init() {
    cookie_io_functions_t io{nullptr, lg_write, nullptr, nullptr};
    if (FILE * f = fopencookie(nullptr, "w", io)) { setvbuf(f, nullptr, _IONBF, 0); stderr = f; }
}

static std::string base(const std::string & p) { const size_t s = p.find_last_of('/'); return s == std::string::npos ? p : p.substr(s + 1); }

static std::string strip_paths(const std::string & s) {   // "/home/u/models/x.gguf" -> "x.gguf", anywhere in a line
    std::string o;
    for (size_t i = 0; i < s.size();) {
        const bool start = s[i] == '/' && (i == 0 || strchr(" \t('\"=:,[", s[i - 1]));
        if (!start) { o += s[i++]; continue; }
        size_t j = i;
        while (j < s.size() && !strchr(" \t)'\",]", s[j])) ++j;
        o += base(s.substr(i, j - i));
        i = j;
    }
    return o;
}

static std::string slurp(const std::string & path) {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) return "";
    char b[4096]; const size_t n = fread(b, 1, sizeof b - 1, f); fclose(f);
    std::string s(b, n);
    while (!s.empty() && isspace((unsigned char) s.back())) s.pop_back();
    return s;
}
static long long num(const std::string & path) { const std::string s = slurp(path); return s.empty() ? -1 : atoll(s.c_str()); }

static std::string hwmon(const std::string & dev) {   // <dev>/hwmon/hwmonN
    std::string r;
    if (DIR * d = opendir((dev + "/hwmon").c_str())) {
        while (dirent * e = readdir(d)) if (!strncmp(e->d_name, "hwmon", 5)) { r = dev + "/hwmon/" + e->d_name; break; }
        closedir(d);
    }
    return r;
}

static std::string quant_of(std::string file) {   // the quant in a file name: UD-Q4_K_XL, IQ3_XXS, Q8_0, BF16, ...
    if (file.size() > 5 && file.compare(file.size() - 5, 5, ".gguf") == 0) file.resize(file.size() - 5);
    std::vector<std::string> t;
    for (size_t p = 0, q; p <= file.size(); p = q + 1) { q = file.find('-', p); if (q == std::string::npos) q = file.size(); t.push_back(file.substr(p, q - p)); }
    for (size_t i = 0; i < t.size(); ++i) {
        std::string u = t[i];
        for (char & c : u) c = (char) toupper((unsigned char) c);
        const size_t d = u[0] == 'I' ? 2 : 1;
        const bool q = u.size() > d && u.compare(0, d, d == 2 ? "IQ" : "Q") == 0 && isdigit((unsigned char) u[d]);
        if (q || u == "BF16" || u == "F16" || u == "F32") return (i > 0 && t[i - 1] == "UD" ? "UD-" : "") + t[i];
    }
    return "";
}

struct Gpu {
    int index = 0;
    std::string name, pci, dev, hw;
    long long sclk_max = -1, cap_start = -1;
    int bad = 0;
    double last_log = -1e9;
};

struct Info {   // what main knows after loading: plain values, no secrets
    std::string model_path, alias, arch, kv, mmproj;
    int ctx = 0, slots = 1, mtp = 0;
    bool kv_host = false, think_default = true;
};

class Diag {
public:
    explicit Diag(Info i) : info_(std::move(i)), t0_(std::chrono::steady_clock::now()) {
        int n = 0;
        if (no_hip || hipGetDeviceCount(&n) != hipSuccess) n = 0;
        for (int d = 0; d < n; ++d) {
            Gpu g; g.index = d;
            char bus[64] = {0};
            if (hipDeviceGetPCIBusId(bus, sizeof bus, d) == hipSuccess) {
                g.pci = bus;
                for (char & c : g.pci) c = (char) tolower((unsigned char) c);
                g.dev = "/sys/bus/pci/devices/" + g.pci;
                g.hw = hwmon(g.dev);
            }
            hipDeviceProp_t pr;
            if (hipGetDeviceProperties(&pr, d) == hipSuccess) g.name = pr.name;
            const std::string pn = slurp(g.dev + "/product_name");
            if (!pn.empty()) g.name = pn;
            const std::string dpm = slurp(g.dev + "/pp_dpm_sclk");   // "8: 1725Mhz" on its last line
            const size_t c = dpm.find_last_of(':');
            if (c != std::string::npos) g.sclk_max = atoll(dpm.c_str() + c + 1);
            g.cap_start = num(g.hw + "/power1_cap");
            gpus_.push_back(g);
        }
        if (const char * t = getenv("G9_THROTTLE_MHZ")) test_mhz_ = atoll(t);
    }

    void start(std::function<bool()> busy) {
        std::thread([this, busy] {
            for (;;) {
                std::this_thread::sleep_for(std::chrono::seconds(2));
                if (busy()) sample();
            }
        }).detach();
    }

    void routes(httplib::Server & svr) {
        svr.Get("/v1/diag", [this](const httplib::Request &, httplib::Response & res) {
            res.set_content(json_().dump(), "application/json");
        });
    }

private:
    double now() const { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_).count(); }

    void sample() {
        std::lock_guard<std::mutex> lk(mu_);
        for (Gpu & g : gpus_) {
            if (g.hw.empty()) continue;
            const long long mhz = num(g.hw + "/freq1_input") / 1000000, cap = num(g.hw + "/power1_cap"), busy = num(g.dev + "/gpu_busy_percent");
            const bool slow = mhz > 0 && busy >= 50 && ((g.sclk_max > 0 && mhz < g.sclk_max * 3 / 4) || (test_mhz_ > 0 && mhz < test_mhz_));
            const bool capped = cap > 0 && g.cap_start > 0 && cap < g.cap_start * 85 / 100;
            g.bad = slow ? g.bad + 1 : 0;
            if (g.bad < 2 && !capped) continue;
            last_throttle_ = now(); ++events_;
            char b[256];
            snprintf(b, sizeof b, "gpu%d throttled: %lld MHz (top %lld), cap %lld W (at start %lld W), edge %lld C", g.index, mhz, g.sclk_max,
                     cap / 1000000, g.cap_start / 1000000, num(g.hw + "/temp1_input") / 1000);
            last_ = b;
            if (now() - g.last_log >= 60) { g.last_log = now(); fprintf(stderr, "g9-server: %s\n", b); }
        }
    }

    nlohmann::json json_() {
        using nlohmann::json;
        auto env = [](const char * k) { const char * v = getenv(k); return std::string(v ? v : ""); };
        struct stat st{};
        utsname u{};
        uname(&u);
        json gp = json::array();
        std::lock_guard<std::mutex> lk(mu_);
        for (const Gpu & g : gpus_) {
            const long long cap = num(g.hw + "/power1_cap");
            gp.push_back({{"index", g.index}, {"name", g.name}, {"pci", g.pci}, {"vram_total", num(g.dev + "/mem_info_vram_total")},
                          {"vram_used", num(g.dev + "/mem_info_vram_used")}, {"busy_percent", num(g.dev + "/gpu_busy_percent")},
                          {"sclk_mhz", num(g.hw + "/freq1_input") / 1000000}, {"sclk_top_mhz", g.sclk_max},
                          {"power_cap_w", cap > 0 ? cap / 1000000 : -1}, {"power_cap_start_w", g.cap_start > 0 ? g.cap_start / 1000000 : -1},
                          {"edge_c", num(g.hw + "/temp1_input") / 1000}});
        }
        json lg = json::array();
        {
            std::lock_guard<std::mutex> l2(lg_mu);
            for (const std::string & s : lg_lines) lg.push_back(strip_paths(s));
        }
        const std::string file = base(info_.model_path);
        std::string rocm = slurp("/opt/rocm/.info/version");
        if (rocm.empty()) rocm = env("ROCM_VERSION");
        return {{"ruby", {{"version", env("RUBY_VERSION")}, {"commit", env("RUBY_COMMIT")}}},
                {"uptime_s", (long long) now()},
                {"model", {{"file", file}, {"alias", info_.alias}, {"arch", info_.arch}, {"quant", quant_of(file)},
                           {"size_bytes", stat(info_.model_path.c_str(), &st) == 0 ? (long long) st.st_size : -1}}},
                {"server", {{"ctx", info_.ctx}, {"slots", info_.slots}, {"mtp", info_.mtp}, {"kv", info_.kv}, {"kv_host", info_.kv_host},
                            {"split", env("G9_SPLIT")}, {"mmproj", base(info_.mmproj)}, {"think_default", info_.think_default},
                            {"requests_running", g_met.inflight.load()}}},
                {"system", {{"kernel", u.release}, {"rocm", rocm}}},
                {"gpus", gp},
                {"throttle", {{"active", events_ > 0 && now() - last_throttle_ < 30}, {"events", events_}, {"last", last_},
                              {"seconds_ago", events_ > 0 ? (long long) (now() - last_throttle_) : -1}}},
                {"log", lg}};
    }

    Info info_;
    std::chrono::steady_clock::time_point t0_;
    std::vector<Gpu> gpus_;
    std::mutex mu_;
    long long test_mhz_ = 0, events_ = 0;
    double last_throttle_ = -1e9;
    std::string last_;
};

}  // namespace g9diag
