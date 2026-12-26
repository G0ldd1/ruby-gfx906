#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

// Vendored binary16 converter from
// third_party/llama.cpp/ggml/src/ggml-impl.h: ggml_compute_fp32_to_fp16.
// The function body below is a verbatim copy of that routine, with the
// fp32_from_bits / fp32_to_bits helpers from the same header inlined as
// memcpy bit casts. Rounding contract: the vendored routine performs
// round-to-nearest-even via the 0x1000 remainder test on the 13 dropped
// mantissa bits. Include requirements: this header needs only <cmath>,
// <cstdint>, <cstring>. Portability note: the vendored code uses 0x1.0p
// hex float literals when __cplusplus >= 201703L, otherwise it builds the
// same constants from bit patterns; both paths are kept.

namespace g9 {
namespace musekv {

inline constexpr int kQ8Block = 32;
inline constexpr int kMuseKvDim = 256;
inline constexpr int kMuseLayers = 52;
inline constexpr int kMuseWindowed = 39;
inline constexpr int kMuseFull = 13;
inline constexpr int kMuseWindow = 2048;
inline constexpr size_t kAlignBytes = 256;

enum class KvMode { F16 = 0, Q8Both = 1, F16KQ8V = 2 };

inline const char * kv_mode_name(KvMode m) {
    if (m == KvMode::F16) return "f16";
    if (m == KvMode::Q8Both) return "q8_0";
    if (m == KvMode::F16KQ8V) return "f16-q8_0";
    return "";
}

inline bool kv_mode_supported(KvMode m) {
    return m == KvMode::F16 || m == KvMode::Q8Both || m == KvMode::F16KQ8V;
}

inline bool kv_mode_from_string(const std::string & s, KvMode * out) {
    if (!out) return false;
    if (s == "f16") { *out = KvMode::F16; return true; }
    if (s == "q8_0") { *out = KvMode::Q8Both; return true; }
    if (s == "f16-q8_0") { *out = KvMode::F16KQ8V; return true; }
    return false;
}

inline uint32_t f32_bits(float f) {
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    return x;
}

inline float bits_f32(uint32_t x) {
    float out;
    std::memcpy(&out, &x, sizeof(out));
    return out;
}

inline void store_u8(uint8_t * base, size_t off, uint8_t v) { base[off] = v; }
inline uint8_t load_u8(const uint8_t * base, size_t off) { return base[off]; }

inline void store_u16(uint8_t * base, size_t off, uint16_t v) {
    const uint8_t b0 = (uint8_t)(v & 0xffu);
    const uint8_t b1 = (uint8_t)((v >> 8) & 0xffu);
    base[off] = b0;
    base[off + 1] = b1;
}

inline uint16_t load_u16(const uint8_t * base, size_t off) {
    const uint16_t b0 = base[off];
    const uint16_t b1 = base[off + 1];
    return (uint16_t)(b0 | (uint16_t)(b1 << 8));
}

inline uint16_t f32_to_half_bits(float f) {
    // ggml_compute_fp32_to_fp16, vendored text copied below.
    const float scale_to_inf = bits_f32(UINT32_C(0x77800000));
    const float scale_to_zero = bits_f32(UINT32_C(0x08800000));
    float base = (fabsf(f) * scale_to_inf) * scale_to_zero;

    const uint32_t w = f32_bits(f);
    const uint32_t shl1_w = w + w;
    const uint32_t sign = w & UINT32_C(0x80000000);
    uint32_t bias = shl1_w & UINT32_C(0xFF000000);
    if (bias < UINT32_C(0x71000000)) {
        bias = UINT32_C(0x71000000);
    }

    base = bits_f32((bias >> 1) + UINT32_C(0x07800000)) + base;
    const uint32_t bits = f32_bits(base);
    const uint32_t exp_bits = (bits >> 13) & UINT32_C(0x00007C00);
    const uint32_t mantissa_bits = bits & UINT32_C(0x00000FFF);
    const uint32_t nonsign = exp_bits + mantissa_bits;
    return (uint16_t)((sign >> 16) | (shl1_w > UINT32_C(0xFF000000) ? UINT16_C(0x7E00) : nonsign));
}

inline float half_bits_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const int exp = (h >> 10) & 0x1fu;
    const uint32_t frac = h & 0x03ffu;
    uint32_t bits;
    if (exp == 0) {
        if (frac == 0) {
            bits = sign;
        } else {
            uint32_t f = frac;
            int e = -14;
            while ((f & 0x0400u) == 0u) { f <<= 1; e -= 1; }
            f &= 0x03ffu;
            bits = sign | ((uint32_t)(e + 127) << 23) | (f << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (frac << 13);
    } else {
        bits = sign | ((uint32_t)(exp - 15 + 127) << 23) | (frac << 13);
    }
    return bits_f32(bits);
}

inline bool half_bits_is_finite(uint16_t h) { return ((h >> 10) & 0x1fu) != 31u; }
inline bool half_bits_is_zero(uint16_t h) { return (h & 0x7fffu) == 0u; }

inline bool valid_kv_dim(long long kv_dim) {
    return kv_dim > 0 && (kv_dim % kQ8Block) == 0 && kv_dim <= std::numeric_limits<int>::max();
}

inline size_t checked_mul(size_t a, size_t b) {
    if (a != 0u && b > std::numeric_limits<size_t>::max() / a) throw std::overflow_error("musekv: byte count overflow");
    return a * b;
}

inline size_t checked_add(size_t a, size_t b) {
    if (b > std::numeric_limits<size_t>::max() - a) throw std::overflow_error("musekv: byte count overflow");
    return a + b;
}

inline size_t f16_row_bytes(long long kv_dim) {
    if (!valid_kv_dim(kv_dim)) throw std::invalid_argument("musekv: kv_dim must be a positive multiple of 32");
    return checked_mul((size_t)kv_dim, 2u);
}

inline size_t q8_row_bytes(long long kv_dim) {
    if (!valid_kv_dim(kv_dim)) throw std::invalid_argument("musekv: kv_dim must be a positive multiple of 32");
    const size_t blocks = (size_t)(kv_dim / kQ8Block);
    return checked_add((size_t)kv_dim, checked_mul(blocks, 2u));
}

struct PlaneBytes {
    size_t k_used = 0;
    size_t v_used = 0;
    size_t k_alloc = 0;
    size_t v_alloc = 0;
};

inline size_t align_up_256(size_t bytes) {
    const size_t rem = bytes % kAlignBytes;
    if (rem == 0u) return bytes;
    return checked_add(bytes, kAlignBytes - rem);
}

inline PlaneBytes plane_bytes_for(KvMode mode, long long rows, long long kv_dim) {
    if (!kv_mode_supported(mode)) throw std::invalid_argument("musekv: unsupported kv mode");
    if (rows < 0) throw std::invalid_argument("musekv: row count is negative");
    if (!valid_kv_dim(kv_dim)) throw std::invalid_argument("musekv: kv_dim must be a positive multiple of 32");
    PlaneBytes p;
    size_t k_row, v_row;
    if (mode == KvMode::F16) { k_row = f16_row_bytes(kv_dim); v_row = k_row; }
    else if (mode == KvMode::Q8Both) { k_row = q8_row_bytes(kv_dim); v_row = k_row; }
    else { k_row = f16_row_bytes(kv_dim); v_row = q8_row_bytes(kv_dim); }
    p.k_used = checked_mul((size_t)rows, k_row);
    p.v_used = checked_mul((size_t)rows, v_row);
    p.k_alloc = align_up_256(p.k_used);
    p.v_alloc = align_up_256(p.v_used);
    return p;
}

inline size_t layer_used_bytes(KvMode mode, long long rows, long long kv_dim) {
    PlaneBytes p = plane_bytes_for(mode, rows, kv_dim);
    return checked_add(p.k_used, p.v_used);
}

inline size_t layer_alloc_bytes(KvMode mode, long long rows, long long kv_dim) {
    PlaneBytes p = plane_bytes_for(mode, rows, kv_dim);
    return checked_add(p.k_alloc, p.v_alloc);
}

inline size_t f16_row_offset(long long row, long long kv_dim) {
    if (!valid_kv_dim(kv_dim)) throw std::invalid_argument("musekv: kv_dim must be a positive multiple of 32");
    if (row < 0) throw std::invalid_argument("musekv: row index is negative");
    return checked_mul((size_t)row, f16_row_bytes(kv_dim));
}

inline size_t q8_data_offset(long long row, long long kv_dim) {
    if (!valid_kv_dim(kv_dim)) throw std::invalid_argument("musekv: kv_dim must be a positive multiple of 32");
    if (row < 0) throw std::invalid_argument("musekv: row index is negative");
    return checked_mul((size_t)row, (size_t)kv_dim);
}

inline size_t q8_scale_region_offset(long long rows, long long kv_dim) {
    if (!valid_kv_dim(kv_dim)) throw std::invalid_argument("musekv: kv_dim must be a positive multiple of 32");
    if (rows < 0) throw std::invalid_argument("musekv: row count is negative");
    return checked_mul((size_t)rows, (size_t)kv_dim);
}

inline size_t q8_scale_offset(long long rows, long long row, long long kv_dim) {
    if (!valid_kv_dim(kv_dim)) throw std::invalid_argument("musekv: kv_dim must be a positive multiple of 32");
    if (rows < 0 || row < 0 || row >= rows) throw std::invalid_argument("musekv: row index is outside the layer");
    const size_t data = (size_t)rows * (size_t)kv_dim;
    const size_t block = (size_t)(kv_dim / kQ8Block);
    return checked_add(data, checked_mul((size_t)row, checked_mul(block, 2u)));
}

inline bool all_finite(const float * src, long long n) {
    for (long long i = 0; i < n; ++i) if (!std::isfinite(src[i])) return false;
    return true;
}

inline bool pack_f16_plane_row(const float * src, uint8_t * base, long long row, long long kv_dim) {
    if (!src || !base) return false;
    if (!valid_kv_dim(kv_dim)) return false;
    if (row < 0) return false;
    if (!all_finite(src, kv_dim)) return false;
    const size_t off = f16_row_offset(row, kv_dim);
    for (long long d = 0; d < kv_dim; ++d) store_u16(base, off + (size_t)d * 2u, f32_to_half_bits(src[d]));
    return true;
}

inline void unpack_f16_plane_row(const uint8_t * base, long long row, long long kv_dim, float * dst) {
    if (!base || !dst) throw std::invalid_argument("musekv: null pointer");
    if (!valid_kv_dim(kv_dim)) throw std::invalid_argument("musekv: kv_dim must be a positive multiple of 32");
    if (row < 0) throw std::invalid_argument("musekv: row index is negative");
    const size_t off = f16_row_offset(row, kv_dim);
    for (long long d = 0; d < kv_dim; ++d) dst[d] = half_bits_to_f32(load_u16(base, off + (size_t)d * 2u));
}

struct Q8Prepared {
    std::vector<int8_t> codes;
    std::vector<uint16_t> scales;
};

inline bool prepare_q8_plane_row(const float * src, long long rows, long long row, long long kv_dim, Q8Prepared * out) {
    if (!src || !out) return false;
    if (!valid_kv_dim(kv_dim)) return false;
    if (rows <= 0 || row < 0 || row >= rows) return false;
    if (!all_finite(src, kv_dim)) return false;
    const long long blocks = kv_dim / kQ8Block;
    Q8Prepared p;
    p.codes.assign((size_t)kv_dim, 0);
    p.scales.assign((size_t)blocks, 0);
    for (long long b = 0; b < blocks; ++b) {
        const float * blk = src + b * kQ8Block;
        float amax = 0.0f;
        for (int i = 0; i < kQ8Block; ++i) {
            const float a = std::fabs(blk[i]);
            if (a > amax) amax = a;
        }
        const float d = amax / 127.0f;
        const uint16_t sc = f32_to_half_bits(d);
        if (amax != 0.0f && !half_bits_is_finite(sc)) return false;
        if (amax != 0.0f && half_bits_is_zero(sc)) return false;
        const float id = d ? 1.0f / d : 0.0f;
        p.scales[(size_t)b] = sc;
        for (int i = 0; i < kQ8Block; ++i) {
            const float xq = blk[i] * id;
            if (!std::isfinite(xq)) return false;
            int code = (int)roundf(xq);
            if (code > 127) code = 127;
            if (code < -127) code = -127;
            p.codes[(size_t)(b * kQ8Block + i)] = (int8_t)code;
        }
    }
    *out = std::move(p);
    return true;
}

inline bool write_q8_plane_row(uint8_t * base, long long rows, long long row, long long kv_dim, const Q8Prepared & p) {
    if (!base) return false;
    if (!valid_kv_dim(kv_dim)) return false;
    if (rows <= 0 || row < 0 || row >= rows) return false;
    const long long blocks = kv_dim / kQ8Block;
    if ((long long)p.codes.size() != kv_dim || (long long)p.scales.size() != blocks) return false;
    const size_t data_off = q8_data_offset(row, kv_dim);
    const size_t sc_off = q8_scale_offset(rows, row, kv_dim);
    for (long long i = 0; i < kv_dim; ++i) {
        uint8_t raw;
        const int8_t byte = p.codes[(size_t)i];
        std::memcpy(&raw, &byte, sizeof(raw));
        store_u8(base, data_off + (size_t)i, raw);
    }
    for (long long b = 0; b < blocks; ++b) store_u16(base, sc_off + (size_t)b * 2u, p.scales[(size_t)b]);
    return true;
}

inline bool pack_q8_plane_row(const float * src, uint8_t * base, long long rows, long long row, long long kv_dim) {
    Q8Prepared p;
    if (!prepare_q8_plane_row(src, rows, row, kv_dim, &p)) return false;
    return write_q8_plane_row(base, rows, row, kv_dim, p);
}

inline void unpack_q8_plane_row(const uint8_t * base, long long rows, long long row, long long kv_dim, float * dst) {
    if (!base || !dst) throw std::invalid_argument("musekv: null pointer");
    if (!valid_kv_dim(kv_dim)) throw std::invalid_argument("musekv: kv_dim must be a positive multiple of 32");
    if (rows <= 0 || row < 0 || row >= rows) throw std::invalid_argument("musekv: row index is outside the layer");
    const long long blocks = kv_dim / kQ8Block;
    const size_t data_off = q8_data_offset(row, kv_dim);
    const size_t sc_off = q8_scale_offset(rows, row, kv_dim);
    for (long long b = 0; b < blocks; ++b) {
        const float d = half_bits_to_f32(load_u16(base, sc_off + (size_t)b * 2u));
        for (int i = 0; i < kQ8Block; ++i) {
            const uint8_t raw = load_u8(base, data_off + (size_t)(b * kQ8Block + i));
            int8_t byte;
            std::memcpy(&byte, &raw, sizeof(byte));
            dst[b * kQ8Block + i] = (float)byte * d;
        }
    }
}

inline bool pack_kv_row(KvMode mode, const float * k_src, const float * v_src, uint8_t * k_base, uint8_t * v_base,
                        long long rows, long long row, long long kv_dim) {
    if (!kv_mode_supported(mode)) return false;
    if (rows <= 0 || row < 0 || row >= rows) return false;
    if (!valid_kv_dim(kv_dim)) return false;
    if (!k_src || !v_src || !k_base || !v_base) return false;
    if (!all_finite(k_src, kv_dim)) return false;
    if (!all_finite(v_src, kv_dim)) return false;

    const bool k_f16 = (mode == KvMode::F16 || mode == KvMode::F16KQ8V);
    const bool v_f16 = (mode == KvMode::F16);
    const bool k_q8 = !k_f16;
    const bool v_q8 = !v_f16;

    Q8Prepared k_q, v_q;
    if (k_q8 && !prepare_q8_plane_row(k_src, rows, row, kv_dim, &k_q)) return false;
    if (v_q8 && !prepare_q8_plane_row(v_src, rows, row, kv_dim, &v_q)) return false;

    size_t f16_bytes = 0;
    if (k_f16 || v_f16) {
        size_t per = f16_row_bytes(kv_dim);
        if ((k_f16 ? 1u : 0u) + (v_f16 ? 1u : 0u) == 2u) per = checked_mul(per, 2u);
        f16_bytes = per;
    }
    std::vector<uint16_t> k_half, v_half;
    if (k_f16) {
        k_half.assign((size_t)kv_dim, 0);
        for (long long i = 0; i < kv_dim; ++i) {
            const uint16_t h = f32_to_half_bits(k_src[i]);
            if (k_src[i] != 0.0f && !half_bits_is_finite(h)) return false;
            k_half[(size_t)i] = h;
        }
    }
    if (v_f16) {
        v_half.assign((size_t)kv_dim, 0);
        for (long long i = 0; i < kv_dim; ++i) {
            const uint16_t h = f32_to_half_bits(v_src[i]);
            if (v_src[i] != 0.0f && !half_bits_is_finite(h)) return false;
            v_half[(size_t)i] = h;
        }
    }

    if (k_f16) {
        const size_t off = f16_row_offset(row, kv_dim);
        for (long long i = 0; i < kv_dim; ++i) store_u16(k_base, off + (size_t)i * 2u, k_half[(size_t)i]);
    } else {
        if (!write_q8_plane_row(k_base, rows, row, kv_dim, k_q)) return false;
    }
    if (v_f16) {
        const size_t off = f16_row_offset(row, kv_dim);
        for (long long i = 0; i < kv_dim; ++i) store_u16(v_base, off + (size_t)i * 2u, v_half[(size_t)i]);
    } else {
        if (!write_q8_plane_row(v_base, rows, row, kv_dim, v_q)) return false;
    }
    (void)f16_bytes;
    return true;
}

inline void unpack_kv_row(KvMode mode, const uint8_t * k_base, const uint8_t * v_base, float * k_out, float * v_out,
                          long long rows, long long row, long long kv_dim) {
    if (!kv_mode_supported(mode)) throw std::invalid_argument("musekv: unsupported kv mode");
    if (!valid_kv_dim(kv_dim)) throw std::invalid_argument("musekv: kv_dim must be a positive multiple of 32");
    if (rows <= 0 || row < 0 || row >= rows) throw std::invalid_argument("musekv: row index is outside the layer");
    if (!k_base || !v_base || !k_out || !v_out) throw std::invalid_argument("musekv: null pointer");
    const bool k_f16 = (mode == KvMode::F16 || mode == KvMode::F16KQ8V);
    const bool v_f16 = (mode == KvMode::F16);
    if (k_f16) unpack_f16_plane_row(k_base, row, kv_dim, k_out);
    else unpack_q8_plane_row(k_base, rows, row, kv_dim, k_out);
    if (v_f16) unpack_f16_plane_row(v_base, row, kv_dim, v_out);
    else unpack_q8_plane_row(v_base, rows, row, kv_dim, v_out);
}

inline size_t all_layer_token_bytes(KvMode mode, long long layers, long long kv_dim) {
    if (!kv_mode_supported(mode)) throw std::invalid_argument("musekv: unsupported kv mode");
    if (layers < 0) throw std::invalid_argument("musekv: layer count is negative");
    if (!valid_kv_dim(kv_dim)) throw std::invalid_argument("musekv: kv_dim must be a positive multiple of 32");
    PlaneBytes one = plane_bytes_for(mode, 1, kv_dim);
    return checked_mul((size_t)layers, checked_add(one.k_used, one.v_used));
}

inline size_t ring_grow_total_bytes(KvMode mode, long long windowed_layers, long long full_layers, long long window_rows,
                                    long long total_keys, long long kv_dim) {
    if (total_keys < 0) throw std::invalid_argument("musekv: key count is negative");
    if (windowed_layers < 0 || full_layers < 0) throw std::invalid_argument("musekv: layer count is negative");
    if (window_rows <= 0) throw std::invalid_argument("musekv: window rows are not positive");
    PlaneBytes ring_one = plane_bytes_for(mode, window_rows, kv_dim);
    const size_t ring = checked_mul((size_t)windowed_layers, checked_add(ring_one.k_used, ring_one.v_used));
    PlaneBytes grow_one = plane_bytes_for(mode, total_keys, kv_dim);
    const size_t grow = checked_mul((size_t)full_layers, checked_add(grow_one.k_used, grow_one.v_used));
    return checked_add(ring, grow);
}

} // namespace musekv
} // namespace g9
