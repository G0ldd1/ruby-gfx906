#pragma once

#include "httplib.h"
#include <nlohmann/json.hpp>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>

namespace g9native {

using Json = nlohmann::ordered_json;

// Only anonymized occupancy crosses the engine boundary. The bounded prefix
// keeps both sampling and encoding independent of request size or history.
struct Slots {
    static constexpr std::size_t limit = 64;
    std::array<bool, limit> busy{};
    std::size_t count = 0;
    int busy_count = 0;

    bool full() const { return count == limit; }

    void add(bool processing) {
        if (full()) return;
        busy[count++] = processing;
        busy_count += processing;
    }
};

// For the backend with a single execution lock, construct after locking and
// clear before releasing it, including exceptions and cancellation.
struct RunningSlot {
    explicit RunningSlot(std::atomic<bool> & active) : active_(active) {
        active_.store(true, std::memory_order_relaxed);
    }
    ~RunningSlot() { active_.store(false, std::memory_order_relaxed); }
    RunningSlot(const RunningSlot &) = delete;
    RunningSlot & operator=(const RunningSlot &) = delete;

private:
    std::atomic<bool> & active_;
};

struct Capabilities {
    std::string architecture;
    int context_tokens;
    int slot_capacity;
    bool vision;
    bool video;
    bool kv_host;
};

struct Counters {
    uint64_t prompt_tokens_processed;
    uint64_t prompt_tokens_reused;
    uint64_t requests_completed;
    uint64_t requests_failed;
    uint64_t generated_tokens;
    int requests_inflight;
};

inline Json capabilities_json(const Capabilities & c) {
    return {{"architecture", c.architecture}, {"context_tokens", c.context_tokens},
            {"slot_capacity", c.slot_capacity}, {"vision", c.vision}, {"video", c.video}, {"kv_host", c.kv_host}};
}

inline Json slots_json(int capacity, const Slots & s) {
    Json rows = Json::array();
    for (std::size_t i = 0; i < s.count; ++i)
        rows.push_back({{"slot", i}, {"busy", s.busy[i]}});
    return {{"slot_capacity", capacity}, {"slots", std::move(rows)},
            {"truncated", s.count < static_cast<std::size_t>(capacity)}};
}

// `sessions`: the session cache's own totals. Only these numbers pass, whatever else the cache reports.
inline Json cache_json(const Counters & c, const Json & sessions) {
    Json out{{"prompt_tokens_processed", c.prompt_tokens_processed}, {"prompt_tokens_reused", c.prompt_tokens_reused}};
    for (const char * k : {"keyed_requests", "keyed_hits", "keyed_tokens_reused", "invalidations", "evictions", "namespaces", "namespace_limit"})
        if (sessions.contains(k) && sessions.at(k).is_number_unsigned()) out[k] = sessions.at(k);
    return out;
}

inline Json telemetry_json(const Counters & c) {
    return {{"requests_inflight", c.requests_inflight}, {"requests_completed", c.requests_completed},
            {"requests_failed", c.requests_failed}, {"generated_tokens", c.generated_tokens}};
}

inline Json scheduler_json(int capacity, const Slots & s, int inflight) {
    const auto busy = s.count == static_cast<std::size_t>(capacity) ? Json(s.busy_count) : Json(nullptr);
    return {{"slot_capacity", capacity}, {"busy_slots", busy}, {"requests_inflight", inflight}};
}

// The global pre-routing guard validates keys when configured. The handler
// checks the configuration separately to fail closed in unauthenticated mode.
template<class Snapshot>
auto handler(bool api_key_configured, Snapshot snapshot) {
    return [api_key_configured, snapshot](const httplib::Request & rq, httplib::Response & res) {
        res.set_header("Cache-Control", "no-store");
        if (!api_key_configured) {
            res.status = 403;
            res.set_content(R"({"error":{"message":"native snapshots require a configured API key","type":"invalid_request_error","code":403}})",
                            "application/json");
            return;
        }
        if (!rq.params.empty()) {
            res.status = 400;
            res.set_content(R"({"error":{"message":"native snapshots do not accept query parameters","type":"invalid_request_error","code":400}})",
                            "application/json");
            return;
        }
        Json body = snapshot();
        body["schema_version"] = 1;
        res.status = 200;
        res.set_content(body.dump(), "application/json");
    };
}

template<class ReadSlots, class ReadCounters, class ReadInflight, class ReadSessions>
void routes(httplib::Server & svr, bool api_key_configured, Capabilities caps, ReadSlots read_slots,
            ReadCounters read_counters, ReadInflight read_inflight, ReadSessions read_sessions) {
    svr.Get("/ruby/v1/capabilities", handler(api_key_configured, [=] { return capabilities_json(caps); }));
    svr.Get("/ruby/v1/slots", handler(api_key_configured, [=] { return slots_json(caps.slot_capacity, read_slots()); }));
    svr.Get("/ruby/v1/cache", handler(api_key_configured, [=] { return cache_json(read_counters(), read_sessions()); }));
    svr.Get("/ruby/v1/telemetry", handler(api_key_configured, [=] { return telemetry_json(read_counters()); }));
    svr.Get("/ruby/v1/scheduler", handler(api_key_configured, [=] {
        return scheduler_json(caps.slot_capacity, read_slots(), read_inflight());
    }));
}

} // namespace g9native
