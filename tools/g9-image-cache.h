// Encoded images by id, for the Glimmer server. Two locks: a cached image is handed out while another one is being encoded,
// and one image at a time is encoded.
#pragma once
#include <cstddef>
#include <list>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

// before an image is decoded, from its header alone: at most 16,384 pixels a side and 100 million in all
inline void check_image_size(int w, int h) {
    if (w < 1 || h < 1 || w > 16384 || h > 16384 || (long long) w * h > 100000000ll)
        throw std::invalid_argument("image of " + std::to_string(w) + "x" + std::to_string(h) + " pixels: at most 16384 a side and 100 million in all");
}

class ImageCache {
public:
    struct Ent { std::shared_ptr<const std::vector<float>> rows; int n = 0; };
    explicit ImageCache(size_t cap) : cap_(cap) {}
    // the image's rows; make() -> Ent encodes it when it is not here. Its exceptions pass through and leave nothing behind
    template <class F> Ent get(const std::string & id, bool & hit, F make) {
        Ent e;
        if ((hit = find(id, e))) return e;
        std::lock_guard<std::mutex> one(encode_);
        if ((hit = find(id, e))) return e;   // another request encoded it meanwhile
        e = make();
        const size_t b = e.rows->size() * 4;
        if (cap_ == 0 || b > cap_) return e;
        std::lock_guard<std::mutex> lk(mu_);
        lru_.push_front(id);
        map_[id] = {e, lru_.begin()};
        held_ += b;
        while (held_ > cap_ && !lru_.empty()) {
            auto it = map_.find(lru_.back());
            held_ -= it->second.first.rows->size() * 4;
            map_.erase(it);
            lru_.pop_back();
        }
        return e;
    }
private:
    bool find(const std::string & id, Ent & e) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = map_.find(id);
        if (it == map_.end()) return false;
        lru_.splice(lru_.begin(), lru_, it->second.second);
        e = it->second.first;
        return true;
    }
    std::mutex mu_, encode_;
    std::list<std::string> lru_;
    std::unordered_map<std::string, std::pair<Ent, std::list<std::string>::iterator>> map_;
    size_t held_ = 0, cap_;
};
