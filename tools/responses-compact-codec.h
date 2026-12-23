// Client-carried compaction items. The process keeps only an ephemeral OpenSSL key.
#pragma once
#include "responses-compact.h"
#include <array>
#include <memory>
#ifdef G9_COMPACTION_OPENSSL
#include <openssl/crypto.h>
#include <openssl/evp.h>
#include <openssl/rand.h>
#endif

namespace g9api {
namespace compact {

class Codec {
    std::array<unsigned char, 32> key_{};
    bool ready_ = false;
    static Error unreadable() {
        return invalid("Invalid or unsupported compaction item for this server or session.");
    }
#ifdef G9_COMPACTION_OPENSSL
    static constexpr size_t nonce_size = 12, tag_size = 16;
    using Context = std::unique_ptr<EVP_CIPHER_CTX, decltype(&EVP_CIPHER_CTX_free)>;
    static Error failed() { return {500, "server_error", "Could not encode compaction output."}; }

    std::string seal(const std::string & plain, const std::string & binding) const {
        if (plain.size() > max_bytes) throw budget();
        std::string packed(nonce_size + plain.size() + tag_size, '\0');
        auto * bytes = reinterpret_cast<unsigned char *>(packed.data());
        Context ctx(EVP_CIPHER_CTX_new(), EVP_CIPHER_CTX_free);
        int n = 0, last = 0;
        if (!ctx || RAND_bytes(bytes, nonce_size) != 1 ||
            EVP_EncryptInit_ex(ctx.get(), EVP_aes_256_gcm(), nullptr, key_.data(), bytes) != 1 ||
            EVP_EncryptUpdate(ctx.get(), nullptr, &n, reinterpret_cast<const unsigned char *>(binding.data()), binding.size()) != 1 ||
            EVP_EncryptUpdate(ctx.get(), bytes + nonce_size, &n, reinterpret_cast<const unsigned char *>(plain.data()), plain.size()) != 1 ||
            EVP_EncryptFinal_ex(ctx.get(), bytes + nonce_size + n, &last) != 1 || size_t(n + last) != plain.size() ||
            EVP_CIPHER_CTX_ctrl(ctx.get(), EVP_CTRL_GCM_GET_TAG, tag_size, bytes + nonce_size + n + last) != 1)
            throw failed();
        std::string encoded(4 * ((packed.size() + 2) / 3) + 1, '\0');
        const int count = EVP_EncodeBlock(reinterpret_cast<unsigned char *>(encoded.data()), bytes, packed.size());
        if (count <= 0) throw failed();
        encoded.resize(count);
        return encoded;
    }

    std::string unseal(const std::string & encoded, const std::string & binding) const {
        if (encoded.empty() || encoded.size() % 4 || encoded.size() > 4 * ((max_bytes + nonce_size + tag_size + 2) / 3))
            throw unreadable();
        std::string packed(encoded.size() / 4 * 3, '\0');
        auto * bytes = reinterpret_cast<unsigned char *>(packed.data());
        int count = EVP_DecodeBlock(bytes, reinterpret_cast<const unsigned char *>(encoded.data()), encoded.size());
        if (count < 0) throw unreadable();
        if (encoded.back() == '=') --count;
        if (encoded[encoded.size() - 2] == '=') --count;
        if (count <= int(nonce_size + tag_size) || count > int(max_bytes + nonce_size + tag_size)) throw unreadable();
        const int length = count - nonce_size - tag_size;
        std::string plain(length + EVP_MAX_BLOCK_LENGTH, '\0');
        auto * dest = reinterpret_cast<unsigned char *>(plain.data());
        Context ctx(EVP_CIPHER_CTX_new(), EVP_CIPHER_CTX_free);
        int n = 0, last = 0;
        if (!ctx || EVP_DecryptInit_ex(ctx.get(), EVP_aes_256_gcm(), nullptr, key_.data(), bytes) != 1 ||
            EVP_DecryptUpdate(ctx.get(), nullptr, &n, reinterpret_cast<const unsigned char *>(binding.data()), binding.size()) != 1 ||
            EVP_DecryptUpdate(ctx.get(), dest, &n, bytes + nonce_size, length) != 1 ||
            EVP_CIPHER_CTX_ctrl(ctx.get(), EVP_CTRL_GCM_SET_TAG, tag_size, bytes + nonce_size + length) != 1 ||
            EVP_DecryptFinal_ex(ctx.get(), dest + n, &last) != 1 || n + last != length)
            throw unreadable();
        plain.resize(length);
        return plain;
    }
#endif
public:
    explicit Codec(bool enabled) {
#ifdef G9_COMPACTION_OPENSSL
        ready_ = enabled && RAND_priv_bytes(key_.data(), key_.size()) == 1;
#else
        (void) enabled;
#endif
    }
    Codec(const Codec &) = delete;
    Codec & operator=(const Codec &) = delete;
    ~Codec() {
#ifdef G9_COMPACTION_OPENSSL
        OPENSSL_cleanse(key_.data(), key_.size());
#endif
    }
    bool ready() const { return ready_; }
    void require() const { if (!ready_) throw unsupported(); }

    json item(const json & payload, const std::string & id, const std::string & binding) const {
        require();
#ifdef G9_COMPACTION_OPENSSL
        return json{{"type", "compaction"}, {"id", id},
                    {"encrypted_content", "ruby-v1." + seal(payload.dump(), binding + '\n' + id)}};
#else
        (void) payload; (void) id; (void) binding;
        throw unsupported();
#endif
    }
    json open(const json & item, const std::string & binding) const {
        require();
#ifdef G9_COMPACTION_OPENSSL
        const auto id = field(item, "id");
        const auto value = field(item, "encrypted_content");
        if (id.size() > 64 || id.compare(0, 4, "cmp_") != 0 || value.compare(0, 8, "ruby-v1.") != 0) throw unreadable();
        return json::parse(unseal(value.substr(8), binding + '\n' + id));
#else
        (void) item; (void) binding;
        throw unsupported();
#endif
    }

    // Canonicalize object key order so decoder/SDK reserialization does not affect matching.
    std::string prefix_digest(const json & input, size_t count) const {
        require();
#ifdef G9_COMPACTION_OPENSSL
        nlohmann::json prefix = nlohmann::json::array();
        for (size_t i = 0; i < count; ++i) prefix.push_back(nlohmann::json(input.at(i)));
        const std::string bytes = prefix.dump();
        if (bytes.size() > max_bytes) throw budget();
        std::array<unsigned char, 32> digest{};
        unsigned int length = 0;
        if (EVP_Digest(bytes.data(), bytes.size(), digest.data(), &length, EVP_sha256(), nullptr) != 1 ||
            length != digest.size()) throw failed();
        std::array<unsigned char, 45> encoded{};
        const int size = EVP_EncodeBlock(encoded.data(), digest.data(), digest.size());
        return std::string(reinterpret_cast<const char *>(encoded.data()), size);
#else
        (void) input; (void) count;
        throw unsupported();
#endif
    }
};

inline json replay_window(const json & input, const Codec & codec, const std::string & binding) {
    // A new automatic snapshot authenticates the complete input prefix it replaces.
    // Locate it from the end so an earlier snapshot is never applied twice.
    for (size_t i = input.size(); i > 0; --i) {
        if (field(input[i - 1], "type") != "compaction") continue;
        const json payload = codec.open(input[i - 1], binding);
        if (!payload.contains("window")) continue;
        if (i != 1 && (payload.at("count") != i - 1 || payload.at("prefix") != codec.prefix_digest(input, i - 1)))
            throw invalid("Automatic compaction item does not match the replayed input prefix.");
        json expanded = payload.at("window");
        expanded.insert(expanded.end(), input.begin() + i, input.end());
        return expanded;
    }
    return input;
}

inline json model_window(const json & input, const Codec & codec, const std::string & binding) {
    json out = json::array();
    for (const auto & item : input) {
        if (field(item, "type") != "compaction") out.push_back(item);
        else {
            const json payload = codec.open(item, binding);
            if (!payload.contains("excerpts")) throw invalid("Unexpected automatic compaction item inside a compacted window.");
            out.push_back(summary_message(payload.at("excerpts")));
        }
    }
    return out;
}

} // namespace compact
} // namespace g9api
