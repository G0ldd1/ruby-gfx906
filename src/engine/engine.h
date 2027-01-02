// The plug-in point for engines written for one model file on one kind of card. docs/engine-slot.md explains it.
//
// g9-server keeps everything around the model: the APIs, chat templates, tool calls, sampling, stop strings, slots, the queue,
// streaming. A plugged-in engine only runs the model: it reads a prompt, runs tokens, drafts, goes back, and saves or restores a
// chat. Ruby's own engines stay as they are and take every file, card or start option no plugged-in engine offers to run.
//
// An engine lives in a folder of its own, engines/NAME/, with an engine.cmake that adds its files, and registers itself:
//   static g9plug::Register r({"NAME", g9plug::API, rank, check, load});
// This header needs nothing from the GPU libraries, and the server makes no HIP call before check() and load().
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace g9 { class GGUFFile; }

namespace g9plug {

constexpr int API = 1;   // raised when this file changes in a way an engine must follow; the server takes only its own number

struct Card {
    int id = 0;                    // the number --cards takes
    std::string isa, pci;          // "gfx906"; "0000:03:00.0"
    std::string uuid;              // "GPU-d65a..."
    size_t vram = 0, vram_free = 0;
};

// What the server was started with.
constexpr int VISION_LEAST_MB = 384;   // the spare in Want::pictures_least

struct Want {
    std::string path;                      // the GGUF (a split model: its first file)
    const g9::GGUFFile * file = nullptr;   // open: metadata and tensor table; valid until load() returns
    std::string print;                     // layout_print(): the same for every file with these tensors, types, sizes and places
    Card card;                             // the card to run on
    int n_ctx = 0;                         // tokens a slot
    bool ctx_given = false;                // --ctx was given: less is not an offer
    int slots = 1;                         // chats at once
    int drafts = -1;                       // --mtp: drafts a step at most, 0 none, -1 the engine's choice
    std::string mtp_file;                  // --mtp-file, or empty
    bool kv_q8 = false;                    // --kv q8_0
    bool hip_in_use = false;               // something else in this process already uses the GPU through HIP (--embed, --rerank)
    size_t pictures = 0;                   // --mmproj: the free VRAM its encoder asks for after load(), to run on the card; 0: none, or on the CPU
    bool pictures_first = false;           // G9_VISION_GPU=1: it goes on the card in any case. Else it takes the CPU when that much is not free
    size_t pictures_least = 0;             // with this much free it still runs on the card, if the engine has taken its own room by then and sets
                                           // G9_VISION_GPU_KEEP_MB to VISION_LEAST_MB: less than pictures, and only a little stays spare
};

// check()'s answer. It must be quick and leave the card alone.
struct Offer {
    std::string no;       // why not, in words for the log; empty: the engine takes it
    int n_ctx = 0;        // the context it will have (at most Want::n_ctx; less only when --ctx was not given)
};

struct Info {
    int n_vocab = 0, n_embd = 0;
    int n_ctx = 0, slots = 1;
    int chunk = 512;      // tokens a read() at most
    int rows = 1;         // tokens a step() at most, over all its runs: 1 + the drafts, times the chats that step together
    int batch = 1;        // runs a step() at most
    int drafts = 0;       // what draft() gives at most (0: it is never asked)
    int top = 0;          // the k top() goes up to (0: only logits())
    bool saves = false;   // save() / load() work
    bool own_gpu = false; // the engine talks to the card without HIP: the server then makes no HIP call of its own
    bool equal = false;   // cut what is left of a prompt into equal pieces, not full chunks and a rest. Not for an engine that goes back inside a prompt: an edited one is then cut elsewhere than a new one
    int run = 1;          // pieces of a prompt (of at most chunk tokens) one read() may be given together; a request is only cancelled between reads
};

struct Run { int slot; const int32_t * tok; int n; };

// One loaded model, its slots empty. After load() every call but info() comes from one thread, one at a time.
//
// The state of a slot is the tokens it holds, n of them, 0 .. n - 1. The rules that make replies right:
//  1. The same reads and steps give the same bits, whatever the other slots do and whatever ran before.
//  2. A step() of several tokens gives, row by row, the bits of one step() a token. Drafts then never change a reply.
//  3. After go_back() or load() the state is the one it was at that length.
// g9-server MODEL --engine NAME --engine-check tests them (check.h).
// A call that fails throws std::runtime_error; the server then ends that request and resets the slot.
class Engine {
public:
    virtual ~Engine() = default;   // gives back every byte on the card
    virtual Info info() const = 0;
    virtual void begin_thread() {}   // the first call from that thread (HIP: hipSetDevice)

    // The slot's next n tokens of a prompt (n <= Info::chunk, or Info::run such pieces), one pass a piece. last: the row after the final token is asked for as row 0.
    virtual void read(int slot, const int32_t * tok, int n, bool last) = 0;
    // One pass over the runs: a run is a slot's next token and drafts after it. The rows are numbered through the runs in order.
    // top: the k that top() is likely to be asked for (0: whole rows), so that it can be part of the pass. A hint: any row can
    // still be asked for either way.
    // The tokens are in the state only once commit() keeps them.
    virtual void step(const Run * runs, int n_runs, int top) = 0;
    // Keep the first n tokens of the slot's run in the last step() (0 .. its n); the others were wrong drafts.
    virtual void commit(int slot, int n) = 0;

    // Rows of the last read() or step(): the raw logits, or the k largest, largest first, equal ones by the lower id.
    virtual void logits(int row, float * out) = 0;
    virtual void top(int row, int k, int32_t * ids, float * vals) { (void) row; (void) k; (void) ids; (void) vals; throw std::runtime_error("no top()"); }

    // Up to max guesses at what follows `pending`, the slot's last token, which its state does not hold yet. Returns how many.
    virtual int draft(int slot, int32_t pending, int32_t * out, int max) { (void) slot; (void) pending; (void) out; (void) max; return 0; }

    // The longest length <= n the slot's state can go back to by itself (0: only empty). Where a pass's start changes its rows'
    // bits, give the end of a pass, not a place inside one: reading on from there must be what a fresh read does. Never throws.
    virtual int can_go_back(int slot, int n) const { (void) slot; (void) n; return 0; }
    virtual void go_back(int slot, int n) = 0;   // n: 0, or what can_go_back() gave

    // Info::saves: the slot's state in host memory. load() comes back to the same slot, while the tokens below that length are the
    // ones they were at save(): rows that are still in place need not be in the bytes. n: the length then.
    virtual size_t save_bytes(int slot) const { (void) slot; return 0; }
    virtual void save(int slot, void * dst) { (void) slot; (void) dst; throw std::runtime_error("no save()"); }
    virtual void load(int slot, const void * src, size_t bytes, int n) { (void) slot; (void) src; (void) bytes; (void) n; throw std::runtime_error("no load()"); }
};

// Optional side interface, discovered by cross-cast from Engine. Engine's v1 virtual table stays unchanged.
// max_new: the most tokens the reply can have, which the slot's context has room for. drafts: the most guesses a round, never more
// than Info::drafts and often fewer (--mtp); 0: plain decoding. An engine must keep to it whatever Info::drafts says.
struct NativeRequest { int slot, max_new, drafts; };
struct NativeResult { int committed = 0, cycles = 0, proposed = 0, accepted = 0; };
// The counts an engine may report after push() returned true `kept` times, with at most `drafts` guesses a round.
inline bool native_counts_ok(const NativeResult & r, int kept, int drafts) {
    return r.committed == kept && r.cycles >= 0 && r.cycles <= kept + 1 &&
           r.proposed >= r.cycles && (long long) r.proposed <= (long long) r.cycles * drafts &&
           r.accepted >= 0 && r.accepted <= r.proposed && r.accepted <= kept;
}
struct NativeSink {
    virtual bool cancelled() const = 0;        // true: the client has left or the server stops; return soon
    virtual bool push(int32_t token) = 0;      // the reply's next verified token; false: the reply ends with it
    virtual ~NativeSink() = default;
};
struct NativeLoop {
    // Called once after the final prompt read. Pick and verify greedily, breaking ties by lower token ID.
    // Call the sink synchronously. Stop at its first false, keeping exactly the tokens it accepted with true.
    // Decline with false only before changing state, calling push(), or setting any result counters: the server then asks for the
    // rows of the last read() as usual.
    virtual bool generate_native(const NativeRequest &, NativeSink &, NativeResult &) = 0;
    virtual ~NativeLoop() = default;
};

// Optional side interface, found as NativeLoop is: pictures. ids: the nx * ny negative ids that stand for the picture's rows in the
// slot's tokens; rows: its nx * ny embeddings of n_embd floats, row by row over the grid. A picture is read whole, and no saved
// length lies inside one. Needs Entry::can & CAN_IMAGES.
struct ImageReader {
    virtual void read_image(int slot, const int32_t * ids, const float * rows, int nx, int ny, bool last) = 0;
    // true: the model has no grid of positions. A picture's rows stand at ordinary places one after another: nx = the rows, ny = 1.
    virtual bool in_line() const { return false; }
    virtual ~ImageReader() = default;
};
// Optional side interface: how many chats the next step() runs together, before draft() is asked for them.
struct Writers {
    virtual void writers(int n) = 0;
    virtual ~Writers() = default;
};

// Optional side interface: top() with the weight of the whole row, the sum of exp(logit - the largest) over the vocabulary. Sampling
// with top_p or min_p and no small top_k then needs no whole rows.
struct RowWeight {
    virtual float top_weight(int row, int k, int32_t * ids, float * vals) = 0;
    virtual ~RowWeight() = default;
};
// Optional side interface for a model whose layers lie on two cards: two groups of chats in flight, so that neither card waits for
// the other. A pass is cut where the chat's rows go from card to card. The order of the calls is core/pipe_groups.h's: far(g) comes
// after the group's last commit(), home(g) after its far(), and home(g) before the other group's next far(). From home(g) to the
// group's next draft() the rows, commit() and draft() are that group's. A chat is in one group only; on return of the server's loop
// nothing is in flight, and no other call comes before that. After an exception go_back() ends what is still in flight.
struct Pipeline {
    virtual int pipe_rows() const = 0;    // the most tokens in one group's pass, each run counted as long as the longest. 0: no pipeline with this start
    virtual int pipe_lanes() const = 0;   // the most chats in a group
    virtual void far(int group, const Run * runs, int n_runs) = 0;   // step()'s runs: the first card's part, queued
    virtual void home(int group, int top) = 0;                       // the rest. Then rows, commit() and top() as after step()
    virtual ~Pipeline() = default;
};
// Start options an engine takes itself (Entry::can); without the flag the server keeps such a start for Ruby's own engine.
enum Can : unsigned {
    CAN_IMAGES = 1,    // --mmproj: it is an ImageReader
    CAN_SPLIT = 2,     // G9_SPLIT=far,home[:K]: its layers over two cards
    CAN_HOST_KV = 4,   // G9_KV_HOST=1: the chat's rows in host RAM
};

struct Entry {
    const char * name;
    int api;      // g9plug::API as the engine was written for
    int rank;     // 0: runs only by name (--engine NAME); above 0: on by default, the highest first. An engine gets a rank once its
                  // replies match Ruby's and it is the faster one (docs/engine-slot.md)
    Offer (*check)(const Want &);
    std::unique_ptr<Engine> (*load)(const Want &, const Offer &);   // may throw: Ruby's own engine then runs
    unsigned can = 0;   // Can: the start options it takes
};
inline std::vector<Entry> & entries() { static std::vector<Entry> v; return v; }
struct Register { explicit Register(const Entry & e) { entries().push_back(e); } };

// The engines to try, in order. mode: "off", "auto" or a name.
inline std::vector<Entry> to_try(const std::string & mode) {
    std::vector<Entry> v;
    if (mode == "off") return v;
    for (const Entry & e : entries()) if (mode == "auto" ? e.rank > 0 : mode == e.name) v.push_back(e);
    std::stable_sort(v.begin(), v.end(), [](const Entry & a, const Entry & b) { return a.rank != b.rank ? a.rank > b.rank : std::string(a.name) < b.name; });
    return v;
}

} // namespace g9plug
