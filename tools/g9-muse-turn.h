// The shape of one muse-glimmer assistant turn, as the file's own vocabulary and chat_template write it, and the rules
// that follow from it. Included by g9-server (which serves the turn) and by g9-stream-test (which checks the rules
// without a model, a card or a network).
//
// tokenizer.chat_template of the pinned muse-glimmer file frames each block of an assistant turn as
//   "<|start|>assistant to=<recipient><|message|>" the block's body
// and writes the thinking as one such block to recipient "self", closed by "<|eom|>", then the answer as a block to
// recipient "user", closed by "<|eot|>" on the turn's last block and by "<|eom|>" on any other. Three things follow,
// and all are the file's, not choices made here: "<|eom|>" does NOT end a turn (the answer comes after it, so a reply
// must never stop there); a length bound that lands between the thinking block's "<|eom|>" and the answer's first
// character leaves an unread tail of markup and header with no answer in it, which is what a client used to be given
// back as its answer; and a block to "self" or to any recipient other than "user" is not this file's user-facing
// answer, so its body is never what a client is owed - not when the parse took it and not when the parse was lost.
#pragma once
#include <cstddef>
#include <string>

inline const std::string MUSE_OPEN = "<|start|>", MUSE_CLOSE = "<|message|>", MUSE_BLOCK_END = "<|eom|>",
                            MUSE_TURN_END = "<|eot|>";
// Every block header this file's template writes is "assistant to=<recipient>" wrapped in its two delimiters, and the
// only recipient whose body is a user-facing answer is "user". That header is matched whole, where it stands: a
// "<|message|>" fetched from further along does not make a header of the bytes before it.
inline const std::string MUSE_FRAME_HEAD = "assistant";
inline const std::string MUSE_USER_FRAME = MUSE_OPEN + MUSE_FRAME_HEAD + " to=user" + MUSE_CLOSE;

// Are the bytes from `p` to the end of `t` (fewer than the word's own count) the beginning of `w`? Then the reply ends
// inside that word, and what follows is the middle of a delimiter rather than text or a finished header.
inline bool muse_word_begins(const std::string & t, size_t p, const std::string & w) {
    const size_t left = p <= t.size() ? t.size() - p : 0;
    return left < w.size() && t.compare(p, left, w, 0, left) == 0;
}

// Does this "<|start|>" open a frame of this file? Then the word after it is "assistant" - whole, or cut short by the
// bound at the reply's end. Whether or not the recipient and "<|message|>" were ever written, what follows is not text.
inline bool muse_frame_here(const std::string & t, size_t i) {
    const size_t j = i + MUSE_OPEN.size();
    return t.compare(j, MUSE_FRAME_HEAD.size(), MUSE_FRAME_HEAD) == 0 || muse_word_begins(t, j, MUSE_FRAME_HEAD);
}

// Is everything from `i` to the end of `t` the beginning of one of those words, cut short by the bound? Then it is the
// middle of a delimiter and never text a client should be shown. A word that is whole is not asked about here: the
// parser reads those, and they are no more text than this is.
inline bool muse_delim_split(const std::string & t, size_t i) {
    for (const std::string * w : {&MUSE_OPEN, &MUSE_CLOSE, &MUSE_BLOCK_END, &MUSE_TURN_END})
        if (t.size() - i < w->size() && w->compare(0, t.size() - i, t, i) == 0) return true;
    return false;
}

// The longest suffix of the first `n` bytes of `t` that is the beginning of one of these words. Text up to there may be
// streamed; past it the reply is inside a delimiter, and an earlier delta of a stream cannot be taken back. Holding
// bytes back that turn out to be text costs a client one step of its reply; sending half a delimiter cannot be undone.
inline size_t muse_stream_safe(const std::string & t, size_t n) {
    for (bool shorter = true; shorter;) {
        shorter = false;
        for (const std::string * w : {&MUSE_OPEN, &MUSE_CLOSE, &MUSE_BLOCK_END, &MUSE_TURN_END})
            for (size_t l = w->size() - 1; l > 0; --l)
                if (n >= l && t.compare(n - l, l, *w, 0, l) == 0) { n -= l; shorter = true; break; }
    }
    return n;
}

// The bytes that are an answer this client has not been given: the whole reply is read from its start, and `sent` is
// the content already delivered to the client. Both halves of that matter. Reading from the start is what tells the
// regions apart, because a delivered offset cannot say which block it fell inside. And cutting at the first place
// `sent` occurs after the answer's start is what keeps an answer exact once, because a delivered string that the
// answer itself repeats would, read from its last occurrence, drop the bytes delivered in between. Nothing of a block
// to "self" or any other recipient is ever returned: only a whole user header, standing right there, opens an answer -
// never a "<|message|>" fetched from further along, which would let malformed bytes between a recipient and that word
// pass as an answer's start. Once an answer is open, the next frame this file writes ends it even if the model skipped
// the "<|eom|>" before that frame: a lost close is the model's error, not permission to read private bytes. Text that
// only looks like a header (no "assistant" after the "<|start|>") is literal and stays in the answer. Text lost in the
// thinking region is not owed as content either: it is not content.
inline std::string muse_answer_missing(const std::string & text, const std::string & sent) {
    size_t s = std::string::npos, e = text.size();   // the answer's bytes are [s, e): the body of one user-facing block
    for (size_t i = 0; i < text.size();) {
        if (text.compare(i, MUSE_OPEN.size(), MUSE_OPEN) == 0) {
            if (text.compare(i, MUSE_USER_FRAME.size(), MUSE_USER_FRAME) == 0) {   // the user's header, whole and in place
                if (s != std::string::npos) { e = i; break; }   // a second block begins: the answer was over before it
                s = i + MUSE_USER_FRAME.size(); i = s; continue;   // this block's body is the answer
            }
            if (s != std::string::npos && muse_frame_here(text, i)) { e = i; break; }   // a frame begins where the
            // answer's "<|eom|>" should have stood: the answer still ends at that frame's first byte, and nothing of it
            // - recipient, delimiters, body - reaches anyone. While no answer is open, the header bytes of another
            // recipient are bytes the scan passes over, and a "<|start|>" with no frame after it is literal text.
            ++i; continue;
        }
        if (text.compare(i, MUSE_BLOCK_END.size(), MUSE_BLOCK_END) == 0 || text.compare(i, MUSE_TURN_END.size(), MUSE_TURN_END) == 0) {
            if (s != std::string::npos) { e = i; break; }   // the block holding the answer is closed: that is where it ends
            i += MUSE_BLOCK_END.size();   // both words are the same length: still in the gap, and nothing has collected
            continue;
        }
        if (s != std::string::npos && muse_delim_split(text, i)) { e = i; break; }   // a delimiter the bound cut in half
        ++i;
    }
    if (s == std::string::npos) return std::string();
    size_t w = s;                        // the answer's bytes this client already has end at w
    if (!sent.empty()) {
        const size_t p = text.find(sent, s);
        w = p == std::string::npos ? e : p + sent.size();   // content streamed but not found: assume delivered, never twice
    }
    if (w < s) w = s;
    if (w > e) w = e;
    return text.substr(w, e - w);
}
