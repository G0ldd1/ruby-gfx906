// CPU only, no model: greedy acceptance (tools/g9-accept.h), the image cache and size check (tools/g9-image-cache.h) and the
// two-card wait message (src/models/qwen3.8-27b/ts_wait.h)
#include "g9-accept.h"
#include "g9-image-cache.h"
#include "ts_wait.h"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <future>
#include <thread>
static int bad = 0;
#define CHECK(c) do { if (!(c)) { printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++bad; } } while (0)
static ImageCache::Ent ent(int n) { ImageCache::Ent e; e.n = n; e.rows = std::make_shared<const std::vector<float>>((size_t) n, (float) n); return e; }

int main() {
    {   // drafts that go on past the end of a reply
        const int END = 7;
        auto end = [&](int t) { return t == END; };
        const int32_t in[] = {1, 2, END, 4, 5}, ids[] = {2, END, 4, 5, 6};
        CHECK(greedy_accepted(ids, in, 4, end) == 1);                   // 2 is kept, the end token is the next one
        CHECK(ids[greedy_accepted(ids, in, 4, end)] == END);
        const int32_t first[] = {1, END, 4}, picks[] = {END, 4, 5};
        CHECK(greedy_accepted(picks, first, 2, end) == 0);
        const int32_t all[] = {1, 2, 3}, same[] = {2, 3, 9}, off[] = {2, 8, 9};
        CHECK(greedy_accepted(same, all, 2, end) == 2);
        CHECK(greedy_accepted(off, all, 2, end) == 1);
        CHECK(greedy_accepted(same, all, 0, end) == 0);
    }
    {   // the size check
        auto refused = [](int w, int h) { try { check_image_size(w, h); } catch (const std::invalid_argument &) { return true; } return false; };
        CHECK(!refused(16384, 14)); CHECK(!refused(10000, 10000)); CHECK(!refused(1, 1));
        CHECK(refused(16385, 14)); CHECK(refused(14, 57344)); CHECK(refused(10001, 10000)); CHECK(refused(0, 5));
        // and of all pictures of a request together
        ImageBudget b(250);
        auto over = [&](int w, int h) { try { b.add(w, h); } catch (const std::invalid_argument &) { return true; } return false; };
        CHECK(over(26000, 26000)); CHECK(!over(10000, 10000)); CHECK(!over(10000, 10000)); CHECK(!over(5000, 10000)); CHECK(over(1, 1));
        ImageBudget many;
        for (int i = 0; i < 190; ++i) many.add(1920, 1080);   // a long chat's screenshots pass
    }
    {   // a cached image comes back while another is being encoded, and an image asked for twice is encoded once
        ImageCache c(1 << 20);
        bool hit = true;
        c.get("a", hit, [] { return ent(4); });
        CHECK(!hit);
        std::promise<void> started, release;
        auto go = release.get_future().share();
        std::atomic<int> made{0};
        auto slow = [&](bool first) { return [&, first] { ++made; if (first) started.set_value(); go.wait(); return ent(8); }; };
        auto b1 = std::async(std::launch::async, [&] { bool h; return c.get("b", h, slow(true)).n; });
        started.get_future().wait();
        auto b2 = std::async(std::launch::async, [&] { bool h; return c.get("b", h, slow(false)).n; });
        auto a = std::async(std::launch::async, [&] { bool h = false; const int n = c.get("a", h, [] { return ent(1); }).n; return h ? n : -1; });
        const bool free = a.wait_for(std::chrono::seconds(5)) == std::future_status::ready;
        CHECK(free);
        release.set_value();
        CHECK(a.get() == 4); CHECK(b1.get() == 8); CHECK(b2.get() == 8); CHECK(made == 1);
        // a failed encode leaves nothing and the next one works
        bool threw = false;
        try { c.get("x", hit, []() -> ImageCache::Ent { throw std::runtime_error("no"); }); } catch (const std::runtime_error &) { threw = true; }
        CHECK(threw);
        CHECK(c.get("x", hit, [] { return ent(2); }).n == 2 && !hit);
    }
    {   // the oldest goes first, and one larger than the cache is not kept
        ImageCache c(10 * 4);
        bool hit;
        c.get("a", hit, [] { return ent(4); }); c.get("b", hit, [] { return ent(4); }); c.get("a", hit, [] { return ent(4); });
        CHECK(hit);
        c.get("c", hit, [] { return ent(4); });
        c.get("a", hit, [] { return ent(4); }); CHECK(hit);
        c.get("b", hit, [] { return ent(4); }); CHECK(!hit);
        c.get("big", hit, [] { return ent(11); }); c.get("big", hit, [] { return ent(11); }); CHECK(!hit);
    }
    {
        const int dev[2] = {0, 1};
        int e[2 * TS_ERR] = {};
        CHECK(ts_wait_error(e, dev).empty());
        e[TS_ERR + 1] = 236;
        const std::string g = ts_wait_error(e, dev);
        CHECK(g.find("card 1: 236 group waits") == 0 && g.find("diverged") == std::string::npos && g.find("card 0") == std::string::npos);
        e[0] = 11520;
        CHECK(ts_wait_error(e, dev).find("card 0: exchange 11520 waited 30 s for the other card: the two ranks diverged; card 1: 236") == 0);
    }
    printf(bad ? "%d FAILED\n" : "release_units: PASS\n", bad);
    return bad != 0;
}
