// The size of a request's pictures, checked from their headers before any of them is decoded: a small file can hold a very
// large picture.
#pragma once
#include <cstdlib>
#include <stdexcept>
#include <string>

// one picture: at most 16,384 pixels a side and 100 million in all
inline void check_image_size(int w, int h) {
    if (w < 1 || h < 1 || w > 16384 || h > 16384 || (long long) w * h > 100000000ll)
        throw std::invalid_argument("image of " + std::to_string(w) + "x" + std::to_string(h) + " pixels: at most 16384 a side and 100 million in all");
}

// all pictures of one request: they are held together until the prompt is read. G9_IMAGE_TOTAL_MP: million pixels (400)
class ImageBudget {
public:
    explicit ImageBudget(long long million = from_env()) : most_(million * 1000000ll) {}
    void add(int w, int h) {
        check_image_size(w, h);
        used_ += (long long) w * h;
        if (used_ > most_)
            throw std::invalid_argument("the request's images hold more than " + std::to_string(most_ / 1000000) + " million pixels in all (G9_IMAGE_TOTAL_MP)");
    }
private:
    static long long from_env() {
        const char * s = getenv("G9_IMAGE_TOTAL_MP");
        const long long n = s ? atoll(s) : 0;
        return n > 0 && n <= 1000000 ? n : 400;
    }
    long long most_, used_ = 0;
};
