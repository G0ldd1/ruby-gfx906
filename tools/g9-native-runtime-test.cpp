#include "g9-native-runtime.h"
#include <cstdlib>
#include <iostream>
#include <limits>

using namespace g9native;

static void require(bool condition, const char * message) {
    if (!condition) {
        std::cerr << "FAIL native runtime: " << message << '\n';
        std::exit(EXIT_FAILURE);
    }
}

int main() {
    const Capabilities caps{"qwen35", 8192, 2, true, false, true};
    const Counters counters{30, 17, 4, 1, std::numeric_limits<uint64_t>::max(), 3};
    Slots slots;
    slots.add(false);
    slots.add(true);
    require(capabilities_json(caps) == Json({{"architecture", "qwen35"}, {"context_tokens", 8192},
            {"slot_capacity", 2}, {"vision", true}, {"video", false}, {"kv_host", true}}),
            "capabilities expose only public backend facts");
    require(slots_json(2, slots) == Json({{"slot_capacity", 2},
            {"slots", Json::array({Json{{"slot", 0}, {"busy", false}}, Json{{"slot", 1}, {"busy", true}}})},
            {"truncated", false}}), "slot rows expose only ordinal and occupancy");
    require(scheduler_json(2, slots, 3) == Json({{"slot_capacity", 2}, {"busy_slots", 1}, {"requests_inflight", 3}}),
            "scheduler reports observed busy slots independently of in-flight calls");
    require(cache_json(counters, {{"keyed_hits", 2u}, {"namespaces", 1u}, {"session", "private-marker"}, {"evictions", "private-marker"}}) ==
            Json({{"prompt_tokens_processed", 30}, {"prompt_tokens_reused", 17}, {"keyed_hits", 2}, {"namespaces", 1}}),
            "cache counts processed and reused tokens independently");
    const auto telemetry = telemetry_json(counters);
    require(telemetry.size() == 4 && telemetry.at("requests_inflight") == 3 &&
            telemetry.at("requests_completed") == 4 && telemetry.at("requests_failed") == 1 &&
            telemetry.at("generated_tokens") == std::numeric_limits<uint64_t>::max(),
            "telemetry exports only aggregate counters at full integer precision");

    Slots oversized;
    for (std::size_t i = 0; i < Slots::limit + 5; ++i) oversized.add(true);
    require(oversized.full() && oversized.count == Slots::limit, "sampling stops at the fixed cap");
    const auto bounded = slots_json(100, oversized);
    require(bounded.at("truncated") == true && bounded.at("slots").size() == Slots::limit,
            "slot output stays bounded and advertises truncation");
    require(scheduler_json(100, oversized, 100).at("busy_slots").is_null(),
            "partial coverage does not masquerade as total occupancy");

    std::atomic<bool> active{false};
    try {
        RunningSlot lease(active);
        require(active.load(), "single-slot state begins under the backend lock");
        throw 1;
    } catch (int) {}
    require(!active.load(), "single-slot state clears on exceptional exit");

    int reads = 0;
    const auto read = [&] {
        ++reads;
        return cache_json(counters, Json::object());
    };
    httplib::Request request;
    httplib::Response denied;
    handler(false, read)(request, denied);
    require(denied.status == 403 && reads == 0 && denied.get_header_value("Cache-Control") == "no-store",
            "no configured key fails closed before any state read");

    request.params.emplace("unrecognized", "private-marker");
    httplib::Response bad_query;
    handler(true, read)(request, bad_query);
    require(bad_query.status == 400 && reads == 0 && bad_query.body.find("private-marker") == std::string::npos,
            "query parameters cause rejection without echo or snapshot");

    request.params.clear();
    httplib::Response success;
    handler(true, read)(request, success);
    const auto body = Json::parse(success.body);
    require(success.status == 200 && reads == 1 && body.size() == 3 && body.at("schema_version") == 1 &&
            success.get_header_value("Cache-Control") == "no-store",
            "authorized request reads exactly one versioned snapshot with no-store");
    std::cout << "PASS native runtime\n";
}
