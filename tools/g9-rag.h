// Embeddings and reranking for g9-server (ruby RAG), off unless asked for:
//   g9-server CHAT.gguf ... --embed EMB.gguf --rerank RR.gguf   next to a chat model
//   g9-server --embed EMB.gguf [--rerank RR.gguf] [--host H] [--port P] [--api-key K | --api-key-file F]
//                                                               no chat model: an embeddings / reranking server only
//   --embed-ctx N   the most tokens a text may have (default 8192, at most the model's training context)
// Routes (always registered; without the model they answer 501 "not enabled"):
//   POST /v1/embeddings   OpenAI: {"input": str | [str] | [int] | [[int]], "encoding_format": "float" | "base64",
//                         "dimensions": n (Matryoshka: the first n, renormalised)}; also llama.cpp's "embd_normalize"
//                         (-1 none, 0 max-abs int16, 1 taxicab, 2 Euclidean (default), p > 2 p-norm)
//   POST /v1/rerank (/rerank, /reranking, /v1/reranking)   llama-server's Jina / Cohere format: {"query", "documents":
//                         [str | {"text"}], "top_n", "return_documents"} -> {"results": [{"index", "relevance_score"}]},
//                         best first; TEI format when the body has "texts" instead of "documents" ([{"index", "score"}])
// Scores and vectors are the ones llama-server gives for the same GGUF (tests/rag_check.py compares them).
#pragma once
#include "embed.h"
#include "text.h"
#include "httplib.h"
#include "ruby-models-api.h"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <ctime>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace g9rag {

using rjson = nlohmann::ordered_json;

inline std::string b64(const void * p, size_t n) {
    static const char * A = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    const uint8_t * s = (const uint8_t *) p;
    std::string o;
    o.reserve((n + 2) / 3 * 4);
    for (size_t i = 0; i < n; i += 3) {
        const uint32_t v = (uint32_t) s[i] << 16 | (i + 1 < n ? (uint32_t) s[i + 1] << 8 : 0) | (i + 2 < n ? s[i + 2] : 0);
        o += A[v >> 18 & 63]; o += A[v >> 12 & 63];
        o += i + 1 < n ? A[v >> 6 & 63] : '=';
        o += i + 2 < n ? A[v & 63] : '=';
    }
    return o;
}

// llama.cpp common_embd_normalize
inline void normalize(std::vector<float> & v, int mode) {
    if (mode < 0) return;
    double s = 0.0;
    if (mode == 0) { for (float x : v) s = std::max(s, (double) std::fabs(x)); s /= 32760.0; }
    else if (mode == 2) { for (float x : v) s += (double) x * x; s = std::sqrt(s); }
    else { for (float x : v) s += std::pow(std::fabs((double) x), mode); s = std::pow(s, 1.0 / mode); }
    const double norm = s > 0.0 ? 1.0 / s : 0.0;
    for (float & x : v) x = (float) (x * norm);
}

inline void reply_err(httplib::Response & res, int status, const std::string & msg, const char * type) {
    res.status = status;
    res.set_content(rjson{{"error", {{"code", status}, {"message", msg}, {"type", type}}}}.dump(), "application/json");
}

inline std::string stem(const std::string & p) {
    std::string s = p.substr(p.find_last_of('/') + 1);
    if (s.size() > 5 && s.compare(s.size() - 5, 5, ".gguf") == 0) s.erase(s.size() - 5);
    return s;
}

// the Qwen3-Reranker prompt llama.cpp's converter stores as tokenizer.chat_template.rerank (used when a GGUF lacks it)
inline const char * qwen3_rerank_tmpl() {
    return "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. "
           "Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n"
           "<|im_start|>user\n<Instruct>: Given a web search query, retrieve relevant passages that answer the query\n"
           "<Query>: {query}\n<Document>: {document}<|im_end|>\n"
           "<|im_start|>assistant\n<think>\n\n</think>\n\n";
}

// llama-server format_rerank_template
inline std::string fill(const std::string & t, const std::string & q, const std::string & d) {
    std::string o;
    for (size_t i = 0; i < t.size();) {
        if (t.compare(i, 7, "{query}") == 0) { o += q; i += 7; }
        else if (t.compare(i, 10, "{document}") == 0) { o += d; i += 10; }
        else o += t[i++];
    }
    return o;
}

struct Rag {
    std::string embed_path, rerank_path;
    int ctx = 8192;
    std::unique_ptr<g9::EmbedModel> em, rr;
    std::unique_ptr<g9::Text> etx, rtx;
    std::string rerank_tmpl;
    std::atomic<long> n_tok{0}, n_req{0};

    bool any() const { return !embed_path.empty() || !rerank_path.empty(); }

    // one of our g9-server arguments: consumed (true) or not ours (false)
    template <class Next> bool arg(const std::string & a, Next && next) {
        if (a == "--embed") embed_path = next();
        else if (a == "--rerank") rerank_path = next();
        else if (a == "--embed-ctx") ctx = std::stoi(next());
        else return false;
        return true;
    }

    void load() {   // throws
        if (!embed_path.empty()) {
            em = std::make_unique<g9::EmbedModel>(embed_path, ctx);
            if (em->cfg().rerank) throw std::runtime_error(embed_path + " is a reranker: give it to --rerank");
            etx = std::make_unique<g9::Text>(embed_path);
        }
        if (!rerank_path.empty()) {
            rr = std::make_unique<g9::EmbedModel>(rerank_path, ctx);
            if (!rr->cfg().rerank) throw std::runtime_error(rerank_path + " has no class head (cls.output): it is not a reranker; give it to --embed");
            rtx = std::make_unique<g9::Text>(rerank_path);
            rerank_tmpl = rr->file().get_str("tokenizer.chat_template.rerank", "");
            if (rerank_tmpl.empty()) {
                fprintf(stderr, "g9: %s has no rerank template: the Qwen3-Reranker one is used\n", rerank_path.c_str());
                rerank_tmpl = qwen3_rerank_tmpl();
            }
        }
    }

    void model_entries(rjson & data) const {
        for (const auto * m : {em.get(), rr.get()})
            if (m) data.push_back(rjson{{"id", stem(m->path())}, {"object", "model"}, {"created", (int64_t) time(nullptr)}, {"owned_by", "ruby"},
                                        {"meta", {{"kind", m->cfg().rerank ? "rerank" : "embedding"}, {"n_embd", m->cfg().n_embd},
                                                  {"n_ctx", m->max_tokens()}}}});
    }

    static bool parse(const httplib::Request & rq, httplib::Response & res, rjson & body) {
        try { body = rjson::parse(rq.body); } catch (const std::exception & e) {
            reply_err(res, 400, std::string("bad json: ") + e.what(), "invalid_request_error"); return false;
        }
        if (!body.is_object()) { reply_err(res, 400, "the body must be a JSON object", "invalid_request_error"); return false; }
        for (auto it = body.begin(); it != body.end();) { if (it->is_null()) it = body.erase(it); else ++it; }   // null = not given
        return true;
    }

    void embeddings(const httplib::Request & rq, httplib::Response & res) {
        if (!em) { reply_err(res, 501, "embeddings are not enabled on this server: start g9-server with --embed MODEL.gguf", "not_supported_error"); return; }
        rjson body;
        if (!parse(rq, res, body)) return;
        std::vector<std::vector<int32_t>> seqs;
        try {
            if (!body.contains("input")) throw std::invalid_argument("\"input\" must be provided");
            const rjson & in = body.at("input");
            auto toks = [&](const rjson & p) {
                if (p.is_string()) {
                    if (p.get_ref<const std::string &>().empty()) throw std::invalid_argument("input content cannot be empty");
                    return etx->tokenize(p.get<std::string>(), true, true);
                }
                if (p.is_array()) {
                    std::vector<int32_t> t;
                    for (const auto & x : p) { if (!x.is_number_integer()) throw std::invalid_argument("token arrays hold integers"); t.push_back(x.get<int32_t>()); }
                    return t;
                }
                throw std::invalid_argument("\"input\" must be a string, an array of strings, or token arrays");
            };
            if (in.is_array() && !in.empty() && in[0].is_number_integer()) seqs.push_back(toks(in));
            else if (in.is_array()) for (const auto & p : in) seqs.push_back(toks(p));
            else seqs.push_back(toks(in));
            if (seqs.empty()) throw std::invalid_argument("\"input\" must not be empty");
            for (const auto & s : seqs) if (s.empty()) throw std::invalid_argument("input content cannot be empty");
        } catch (const std::exception & e) { reply_err(res, 400, e.what(), "invalid_request_error"); return; }
        bool use_b64 = false;
        if (body.contains("encoding_format")) {
            const auto & ef = body.at("encoding_format");
            if (ef.is_string() && ef.get<std::string>() == "base64") use_b64 = true;
            else if (!ef.is_string() || ef.get<std::string>() != "float") { reply_err(res, 400, "encoding_format is float or base64", "invalid_request_error"); return; }
        }
        int dims = 0, nmode = 2;
        if (body.contains("dimensions") && !body.at("dimensions").is_null()) {
            const auto & d = body.at("dimensions");
            if (!d.is_number_integer() || d.get<int>() < 1 || d.get<int>() > em->cfg().n_embd) {
                reply_err(res, 400, "dimensions must be 1 .. " + std::to_string(em->cfg().n_embd), "invalid_request_error"); return;
            }
            dims = d.get<int>();
        }
        if (body.contains("embd_normalize") && body.at("embd_normalize").is_number_integer()) nmode = body.at("embd_normalize").get<int>();
        std::vector<std::vector<float>> out;
        try { out = em->run(seqs); }
        catch (const std::exception & e) { reply_err(res, 400, e.what(), "invalid_request_error"); return; }
        long nt = 0;
        rjson data = rjson::array();
        for (size_t i = 0; i < out.size(); ++i) {
            nt += (long) seqs[i].size();
            std::vector<float> & v = out[i];
            if (dims) { normalize(v, nmode); v.resize(dims); }   // Matryoshka: cut the normalised vector, normalise again
            normalize(v, nmode);
            rjson o{{"object", "embedding"}, {"index", (int) i}};
            if (use_b64) o["embedding"] = b64(v.data(), v.size() * 4);
            else o["embedding"] = v;
            data.push_back(std::move(o));
        }
        n_tok += nt; ++n_req;
        rjson r{{"object", "list"}, {"data", std::move(data)}, {"model", body.value("model", stem(em->path()))},
                {"usage", {{"prompt_tokens", nt}, {"total_tokens", nt}}}};
        res.set_content(r.dump(), "application/json");
    }

    void rerank(const httplib::Request & rq, httplib::Response & res) {
        if (!rr) { reply_err(res, 501, "reranking is not enabled on this server: start g9-server with --rerank MODEL.gguf", "not_supported_error"); return; }
        rjson body;
        if (!parse(rq, res, body)) return;
        const bool tei = body.contains("texts");
        std::string query;
        std::vector<std::string> docs;
        int top_n = 0;
        bool ret_text = false;
        std::vector<std::vector<int32_t>> seqs;
        try {
            auto text = [](const rjson & p) -> std::string {
                if (p.is_string()) return p.get<std::string>();
                if (p.is_object() && p.contains("text") && p.at("text").is_string()) return p.at("text").get<std::string>();
                throw std::invalid_argument("a rerank input is a string or {\"text\": string}");
            };
            if (!body.contains("query")) throw std::invalid_argument("\"query\" must be provided");
            query = text(body.at("query"));
            const rjson & dj = tei ? body.at("texts") : body.value("documents", rjson::array());
            if (!dj.is_array() || dj.empty()) throw std::invalid_argument("\"documents\" must be a non-empty array of strings or objects");
            for (const auto & d : dj) docs.push_back(text(d));
            top_n = body.value("top_n", (int) docs.size());
            if (top_n < 0) throw std::invalid_argument("\"top_n\" must be >= 0");
            ret_text = tei ? body.value("return_text", false) : body.value("return_documents", false);
            for (const auto & d : docs) seqs.push_back(rtx->tokenize(fill(rerank_tmpl, query, d), false, true));
        } catch (const std::exception & e) { reply_err(res, 400, e.what(), "invalid_request_error"); return; }
        std::vector<std::vector<float>> out;
        try { out = rr->run(seqs); }
        catch (const std::exception & e) { reply_err(res, 400, e.what(), "invalid_request_error"); return; }
        long nt = 0;
        std::vector<std::pair<float, int>> sc;
        for (size_t i = 0; i < out.size(); ++i) { sc.push_back({out[i][0], (int) i}); nt += (long) seqs[i].size(); }
        std::stable_sort(sc.begin(), sc.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
        if ((int) sc.size() > top_n) sc.resize(top_n);
        rjson results = rjson::array();
        for (const auto & [s, i] : sc) {
            rjson e{{"index", i}, {tei ? "score" : "relevance_score", s}};
            if (ret_text) { if (tei) e["text"] = docs[i]; else e["document"] = {{"text", docs[i]}}; }
            results.push_back(std::move(e));
        }
        n_tok += nt; ++n_req;
        if (tei) { res.set_content(results.dump(), "application/json"); return; }
        rjson r{{"model", body.value("model", stem(rr->path()))}, {"object", "list"}, {"usage", {{"prompt_tokens", nt}, {"total_tokens", nt}}},
                {"results", std::move(results)}};
        res.set_content(r.dump(), "application/json");
    }

    void routes(httplib::Server & svr) {
        svr.Post("/v1/embeddings", [this](const httplib::Request & rq, httplib::Response & res) { embeddings(rq, res); });
        for (const char * p : {"/v1/rerank", "/rerank", "/reranking", "/v1/reranking"})
            svr.Post(p, [this](const httplib::Request & rq, httplib::Response & res) { rerank(rq, res); });
    }
};

// g9-server with no chat model: argv[1] is a flag. Embeddings / reranking only; the chat routes answer 501.
inline int rag_main(int argc, char ** argv) {
    Rag rag;
    std::string host = "127.0.0.1", api_key;
    int port = 8080;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() {
            if (i + 1 >= argc) { fprintf(stderr, "g9-server: %s needs a value\n", a.c_str()); exit(1); }
            return std::string(argv[++i]);
        };
        if (rag.arg(a, next)) continue;
        if (a == "--host") host = next();
        else if (a == "--port") port = std::stoi(next());
        else if (a == "--api-key") api_key = next();
        else if (a == "--api-key-file") {
            const std::string p = next();
            FILE * f = fopen(p.c_str(), "rb");
            if (!f) { fprintf(stderr, "g9-server: cannot read %s\n", p.c_str()); return 1; }
            char buf[512]; const size_t n = fread(buf, 1, sizeof buf, f); fclose(f);
            api_key.assign(buf, n);
            while (!api_key.empty() && isspace((unsigned char) api_key.back())) api_key.pop_back();
            if (api_key.empty()) { fprintf(stderr, "g9-server: %s is empty\n", p.c_str()); return 1; }
        } else {
            fprintf(stderr, "g9-server: %s: with no chat model (MODEL.gguf first) only --embed, --rerank, --embed-ctx, --host, --port, "
                            "--api-key and --api-key-file are taken\n", a.c_str());
            return 1;
        }
    }
    if (!rag.any()) { fprintf(stderr, "g9-server: no model: give MODEL.gguf first, or --embed / --rerank for an embeddings server\n"); return 1; }
    try { rag.load(); } catch (const std::exception & e) { fprintf(stderr, "g9-server: %s\n", e.what()); return 1; }
    httplib::Server svr;
    if (!api_key.empty())
        svr.set_pre_routing_handler([&](const httplib::Request & rq, httplib::Response & res) {
            if (rq.path == "/health") return httplib::Server::HandlerResponse::Unhandled;
            const std::string h = rq.get_header_value("Authorization"), want = "Bearer " + api_key;
            unsigned diff = (unsigned) (h.size() ^ want.size());
            for (size_t i = 0; i < want.size(); ++i) diff |= (unsigned) (unsigned char) want[i] ^ (unsigned) (i < h.size() ? (unsigned char) h[i] : 0);
            if (diff == 0) return httplib::Server::HandlerResponse::Unhandled;
            reply_err(res, 401, "invalid or missing API key", "invalid_request_error");
            return httplib::Server::HandlerResponse::Handled;
        });
    else if (host != "127.0.0.1" && host != "localhost" && host != "::1")
        fprintf(stderr, "g9-server: warning: listening on %s with no --api-key; anyone who can reach this port can use it\n", host.c_str());
    svr.Get("/", [](const httplib::Request &, httplib::Response & res) { res.set_content("{\"status\":\"ok\"}", "application/json"); });
    svr.Get("/health", [](const httplib::Request &, httplib::Response & res) { res.set_content("{\"status\":\"ok\"}", "application/json"); });
    svr.Get("/v1/models", [&](const httplib::Request &, httplib::Response & res) {
        rjson j{{"object", "list"}, {"data", rjson::array()}};
        rag.model_entries(j["data"]);
        res.set_content(j.dump(), "application/json");
    });
    // API81 management: auxiliary-only servers also expose their loaded inventory.
    {
        rjson inventory = rjson::array(), rag_models = rjson::array();
        rag.model_entries(rag_models);
        g9models::append_rag(inventory, rag_models);
        g9models::routes(svr, !api_key.empty(), inventory);
    }
    svr.Get("/metrics", [&](const httplib::Request &, httplib::Response & res) {
        char b[512];
        snprintf(b, sizeof b, "# HELP ruby_rag_tokens_total Tokens embedded or reranked.\n# TYPE ruby_rag_tokens_total counter\nruby_rag_tokens_total %ld\n"
                              "# HELP ruby_rag_requests_total Embedding and rerank requests served.\n# TYPE ruby_rag_requests_total counter\nruby_rag_requests_total %ld\n",
                 rag.n_tok.load(), rag.n_req.load());
        res.set_content(b, "text/plain; version=0.0.4");
    });
    for (const char * p : {"/v1/chat/completions", "/v1/completions", "/completion", "/v1/messages", "/v1/responses"})
        svr.Post(p, [](const httplib::Request &, httplib::Response & res) {
            reply_err(res, 501, "no chat model on this server: it runs embeddings / reranking only (start g9-server with MODEL.gguf for chat)",
                      "not_supported_error");
        });
    rag.routes(svr);
    fprintf(stderr, "g9-server: embeddings / reranking only (%s%s%s) on http://%s:%d\n", rag.em ? stem(rag.embed_path).c_str() : "",
            rag.em && rag.rr ? ", " : "", rag.rr ? stem(rag.rerank_path).c_str() : "", host.c_str(), port);
    svr.set_socket_options([](auto s) { int one = 1; setsockopt(s, SOL_SOCKET, SO_REUSEADDR, (const char *) &one, sizeof one); });
    if (!svr.listen(host, port)) { fprintf(stderr, "g9-server: cannot listen on %s:%d\n", host.c_str(), port); return 1; }
    return 0;
}

} // namespace g9rag
