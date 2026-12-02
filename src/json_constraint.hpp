#pragma once

// ============================================================================
// nib — minimal JSON constrained decoding (response_format)
// ============================================================================
// Emits *canonical* JSON: no whitespace, object keys in schema order, only the
// properties listed in "required" (or all declared properties when the schema
// has no "required"), arrays of any length.  That is a strict subset of what a
// schema allows — exactly what a tool-call / JSON-output generator should
// produce — and it keeps the machine small enough to be obviously correct.
//
// Supported schema keywords: type (object/array/string/integer/number/boolean/
// null), properties, required, items, enum (string values), and arbitrary
// nesting of object/array nodes.  Unsupported ($ref, anyOf/oneOf/allOf,
// pattern, min/max, additionalProperties semantics) degrade to "any JSON value"
// rather than mis-constraining.
//
// The machine is a byte-level pushdown automaton.  Masking probes each
// vocabulary token by feeding its bytes into a copy of the cursor; tokens whose
// first byte cannot be accepted are rejected without a copy.
//
// ---- performance model (this matters: it runs on the scheduler thread) -----
// The immutable schema lives in a `std::shared_ptr<const Schema>`; per-step
// state is a `Cursor` small enough to copy by value without touching the heap.
// Copying a Constraint used to deep-copy every schema node (all key strings and
// enum lists) once per vocabulary token, per decode step: measured 33.2 -> 6.7
// tok/s (+119 ms/tok) on a 15-property schema on an RX 7900 XTX.  Nothing in
// fill() copies the schema now, and an unconstrained string value takes a path
// that does not probe at all.
//
// ---- documented limits ----------------------------------------------------
// A flat schema built with build_object() emits ONLY the properties named in
// "required" (when "required" is non-empty) and emits them in the order the
// caller supplied.  Callers that need optional properties or a specific order
// must build the node graph themselves with build_from_nodes(); the JSON
// parser's std::map storage forces key order on them otherwise.
// ============================================================================

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace nibj {

struct Node {
    enum Kind { ANY = 0, OBJ, ARR, STR, NUM, INT, BOOL, NUL, ENUMV } kind = ANY;
    std::vector<std::string> keys;        // OBJ: property names, in emission order
    std::vector<int>         kids;        // OBJ: schema index per key
    int                      items = -1;  // ARR: element schema (-1 = any)
    std::vector<std::string> enums;       // ENUMV: allowed string values
};

// Immutable after construction; shared by every probe and every job copy.
struct Schema {
    std::vector<Node> nodes;
    int               root = -1;
};

enum Need : int { N_VALUE = 0, N_KEY, N_COLON, N_SEP };
enum Role : int { S_VALUE = 0, S_KEY_NAMED, S_KEY_ANY, S_ENUM };

struct Frame {
    int  schema = -1;   // -1 = unconstrained container
    int  next   = 0;    // OBJ: index of next property
    bool arr    = false;
};

// Deeper nesting than this degrades the constraint (see Constraint::full()).
static const int kJMaxDepth = 32;

// Longest run of whitespace accepted between structural tokens.  Interior
// whitespace is legal so pretty-printed JSON passes, but an unbounded run is
// both a mask blowup and a way for a stuck model to emit spaces forever.
static const int kJMaxWsRun = 32;

// Everything that changes as bytes are consumed.  Deliberately POD apart from
// `enum_lit`, which is short enough to stay in std::string's SSO buffer for
// realistic keys and enum values.
struct Cursor {
    int  need    = N_VALUE;
    int  role    = S_VALUE;
    int  cur     = -1;
    int  pending = -1;
    int  depth   = 0;
    Frame st[kJMaxDepth];

    bool in_str    = false;
    bool esc       = false;
    int  escu      = 0;
    bool in_num    = false;
    bool num_digits = false;
    bool num_dot   = false;
    bool num_exp   = false;
    bool num_zero  = false;
    bool num_first = false;
    bool num_exp_sign_ok = false;
    bool int_only  = false;

    const char * lit = nullptr;
    int          lit_pos = 0;

    bool done = false;
    bool dead = false;
    bool key_has_content = false;
    int  ws_run = 0;        // consecutive structural whitespace bytes

    std::string enum_lit;   // accumulated text of an enum value or a key
};

class Constraint {
public:
    Constraint() = default;

    // ---- construction -----------------------------------------------------
    void build_any() {
        std::vector<Node> n(1);
        build_from_nodes(std::move(n), 0);
    }

    // `response_format: {"type":"json_object"}`: a JSON object with arbitrary keys.
    void build_any_object() {
        std::vector<Node> n(1);
        n[0].kind = Node::OBJ;      // no declared keys -> any key/value pairs
        build_from_nodes(std::move(n), 0);
    }

    // Flat object schema: one level of scalar/enum properties.  Nested object
    // and array properties must be supplied through build_from_nodes().
    void build_object(const std::vector<std::string> & keys,
                      const std::vector<std::vector<std::string>> & enums,
                      const std::vector<int> & kinds,
                      const std::vector<bool> & required) {
        std::vector<Node> nodes;
        Node obj;
        obj.kind = Node::OBJ;
        for (size_t i = 0; i < keys.size(); ++i) {
            if (!required.empty() && !required[i]) continue;
            Node k;
            k.kind = (kinds[i] < 0) ? Node::ANY : static_cast<Node::Kind>(kinds[i]);
            if (k.kind == Node::ENUMV) k.enums = enums[i];
            // Nested containers are not modelled by this flat entry point.
            if (k.kind == Node::OBJ || k.kind == Node::ARR) k.kind = Node::ANY;
            nodes.push_back(std::move(k));
            obj.keys.push_back(keys[i]);
            obj.kids.push_back((int)nodes.size() - 1);
        }
        nodes.push_back(std::move(obj));
        const int root = (int)nodes.size() - 1;   // evaluated before the move
        build_from_nodes(std::move(nodes), root);
    }

    // Top-level scalar (string / number / boolean / null) or any value.
    void build_root(int kind, const std::vector<std::string> & enums) {
        std::vector<Node> nodes(1);
        Node & n = nodes[0];
        n.kind = (kind < 0) ? Node::ANY : static_cast<Node::Kind>(kind);
        if (n.kind == Node::ENUMV) n.enums = enums;
        if (n.kind == Node::OBJ || n.kind == Node::ARR) n.kind = Node::ANY;
        build_from_nodes(std::move(nodes), 0);
    }

    // Build from a flat list of (kind, enum values) for an array schema.
    void build_array(int item_kind, const std::vector<std::string> & item_enums) {
        std::vector<Node> nodes(2);
        Node & item = nodes[0];
        item.kind = (item_kind < 0) ? Node::ANY : static_cast<Node::Kind>(item_kind);
        if (item.kind == Node::ENUMV) item.enums = item_enums;
        if (item.kind == Node::OBJ || item.kind == Node::ARR) item.kind = Node::ANY;
        nodes[1].kind  = Node::ARR;
        nodes[1].items = 0;
        build_from_nodes(std::move(nodes), 1);
    }

    // Arbitrary node graph, built by the caller (recursive schemas, nesting).
    void build_from_nodes(std::vector<Node> nodes, int root) {
        auto s = std::make_shared<Schema>();
        s->nodes = std::move(nodes);
        s->root  = root;
        sch_ = std::move(s);
        reset();
    }

    // Token ids that may legitimately terminate a completed document (EOS and
    // end-of-message).  Left empty, fill() falls back to allowing every token
    // with no bytes in it, which is the pre-tool_choice behaviour.
    void set_terminal_tokens(const std::vector<int32_t> & ids) { term_ids_ = ids; }

    // True when the machine has stopped being useful (deep nesting, malformed
    // schema).  fill() then stops interfering rather than emitting token 0.
    bool full() const { return c_.dead; }

    void reset() {
        c_ = Cursor{};
        c_.cur = sch_ ? sch_->root : -1;
    }

    bool active() const { return !c_.done && !c_.dead; }
    bool done()   const { return c_.done; }

    // ---- one byte ---------------------------------------------------------
    bool feed(unsigned char c) { return feed_c(c_, c); }

    void advance(const std::string & bytes) {
        for (unsigned char c : bytes) {
            if (c_.done || c_.dead) return;
            if (!feed_c(c_, c) && !c_.done) { c_.dead = true; return; }
        }
    }

    // Renders the allowed-token mask (1 = allowed).
    void fill(std::vector<uint8_t> & mask, const std::vector<std::string> & tok_bytes) const {
        const size_t n = tok_bytes.size();
        if (c_.dead) { mask.assign(n, 1); return; }   // constraint broke: stop interfering

        if (c_.done) {
            // The value is complete: nothing but a turn-ending token may follow,
            // otherwise the model appends prose to the JSON.  Only the ids the
            // caller registered are legal — allowing every special here let a
            // second <|content_text|> arm a whole second JSON object.
            mask.assign(n, 0);
            if (!term_ids_.empty()) {
                for (int32_t id : term_ids_) {
                    if (id >= 0 && (size_t)id < n) mask[(size_t)id] = 1;
                }
            } else {
                for (size_t id = 0; id < n; ++id) if (tok_bytes[id].empty()) mask[id] = 1;
            }
            return;
        }

        mask.assign(n, 0);

        // A root scalar number is complete even though no terminating byte has
        // arrived: EOS has to be selectable or the model runs to max_tokens.
        const bool root_num_done = (c_.depth == 0 && c_.in_num && c_.num_digits);

        bool first_ok[256] = {false};
        for (int b = 0; b < 256; ++b) {
            Cursor p = c_;
            first_ok[b] = feed_c(p, (unsigned char)b) || p.done;
        }

        // Fast path: inside an unconstrained string value the accept rule is
        // fixed, so a plain-content token needs no probe at all.
        const bool plain_str = c_.in_str && c_.role == S_VALUE && !c_.esc && c_.escu == 0;

        size_t allowed = 0;
        for (size_t id = 0; id < n; ++id) {
            const std::string & s = tok_bytes[id];
            if (s.empty()) continue;   // specials are blocked mid-value: no escaping
            if (!first_ok[(unsigned char)s[0]]) continue;

            if (plain_str) {
                bool simple = true;
                for (unsigned char ch : s) {
                    if (ch < 0x20 || ch == '"' || ch == '\\') { simple = false; break; }
                }
                if (simple) { mask[id] = 1; ++allowed; continue; }
            }

            Cursor p = c_;
            bool ok = true;
            for (unsigned char ch : s) {
                // Bytes after a completed value are not part of it: without this
                // a token like "\"}\" Hello!" was accepted whole.
                if (p.done || p.dead) { ok = false; break; }
                if (!feed_c(p, ch)) { ok = false; break; }
            }
            if (ok) { mask[id] = 1; ++allowed; }
        }

        if (root_num_done) {
            for (size_t id = 0; id < n; ++id) {
                const bool term = term_ids_.empty() ? tok_bytes[id].empty()
                                                    : is_terminal_id((int32_t)id);
                if (term && !mask[id]) { mask[id] = 1; ++allowed; }
            }
        }

        // An all-zero mask makes the sampler pick token 0 and loop until
        // max_tokens.  A schema the machine cannot satisfy (an enum value with
        // a backslash, say) must degrade, never deadlock.
        if (allowed == 0) {
            mask.assign(n, 1);
            return;
        }
    }

private:
    bool is_terminal_id(int32_t id) const {
        for (int32_t t : term_ids_) if (t == id) return true;
        return false;
    }

    const Node & nd(int i) const {
        static const Node any_node;
        if (!sch_ || i < 0 || (size_t)i >= sch_->nodes.size()) return any_node;
        return sch_->nodes[(size_t)i];
    }

    bool feed_c(Cursor & c, unsigned char ch) const {
        if (c.dead || c.done) return false;
        // Any structural byte ends a whitespace run (string/number internals
        // never reach the run counter below).
        if (ch != ' ' && ch != '\n' && ch != '\r' && ch != '\t') c.ws_run = 0;

        if (c.in_str) return feed_string(c, ch);

        if (c.in_num) {
            if (feed_number_byte(c, ch)) return true;
            if (!c.num_digits) return false;
            c.in_num = false;                    // number ends here
            if (!after_value(c)) return false;
            if (c.done) return false;            // nothing may follow a complete value
            // fall through: this byte belongs to the post-value state
        }
        if (c.lit) return feed_literal(c, ch);

        // Insignificant whitespace is legal between JSON tokens.  Rejecting it
        // outright forces a canonical layout the model was not trained on, and a
        // model that wants `{\n  "key": …` then spends tokens contorting around
        // the mask (observed: an empty "" key and a dropped property).
        if (ch == ' ' || ch == '\n' || ch == '\r' || ch == '\t') {
            // ...but never before the root value.  At depth 0 awaiting a value
            // the only legal bytes are value starters, so whitespace here is
            // dead weight the model can loop on: live runs emitted repeated
            // ' \r \r …' after <|content_text|> until finish_reason "length".
            if (c.depth == 0 && c.need == N_VALUE) return false;
            return ++c.ws_run <= kJMaxWsRun;
        }

        switch (c.need) {
        case N_VALUE: return start_value(c, ch);
        case N_KEY:   return start_key(c, ch);
        case N_COLON:
            if (ch != ':') return false;
            c.need = N_VALUE;
            c.cur  = c.pending;
            return true;
        case N_SEP:   return feed_sep(c, ch);
        default:      return false;
        }
    }

    bool push_obj(Cursor & c, int schema) const {
        if (c.depth >= kJMaxDepth) { c.dead = true; return false; }
        Frame & f = c.st[c.depth++];
        f.schema = schema;
        f.arr    = false;
        f.next   = 0;
        c.need = N_KEY;
        c.cur  = (schema >= 0 && !nd(schema).keys.empty()) ? nd(schema).kids[0] : -1;
        return true;
    }

    bool push_arr(Cursor & c, int schema) const {
        if (c.depth >= kJMaxDepth) { c.dead = true; return false; }
        Frame & f = c.st[c.depth++];
        f.schema = schema;
        f.arr    = true;
        f.next   = 0;
        c.need = N_SEP;                       // empty array is legal
        c.cur  = (schema >= 0) ? nd(schema).items : -1;
        return true;
    }

    bool start_value(Cursor & c, unsigned char ch) const {
        // The root value must honour the declared type: without this the first
        // byte of the response is unconstrained (cur is still -1).
        if (c.cur < 0 && c.depth == 0 && sch_ && sch_->root >= 0 && nd(sch_->root).kind != Node::ANY)
            c.cur = sch_->root;
        const int kind = (c.cur >= 0) ? nd(c.cur).kind : Node::ANY;
        switch (kind) {
        case Node::ANY:
            if (ch == '{') return push_obj(c, -1);
            if (ch == '[') return push_arr(c, -1);
            if (ch == '"') { c.in_str = true; c.role = S_VALUE; return true; }
            if (ch == '-' || (ch >= '0' && ch <= '9')) return start_num(c, ch, false);
            if (ch == 't') return start_lit(c, "true");
            if (ch == 'f') return start_lit(c, "false");
            if (ch == 'n') return start_lit(c, "null");
            return false;
        case Node::OBJ: return (ch == '{') ? push_obj(c, c.cur) : false;
        case Node::ARR: return (ch == '[') ? push_arr(c, c.cur) : false;
        case Node::STR: if (ch != '"') return false; c.in_str = true; c.role = S_VALUE; return true;
        case Node::ENUMV:
            if (ch != '"') return false;
            c.in_str = true;
            c.role   = S_ENUM;
            c.enum_lit.clear();
            return true;
        case Node::NUM: return start_num(c, ch, false);
        case Node::INT: return start_num(c, ch, true);
        case Node::BOOL:
            if (ch == 't') return start_lit(c, "true");
            if (ch == 'f') return start_lit(c, "false");
            return false;
        case Node::NUL:
            // Without this check the first byte is never verified and "xull",
            // "9ull" and "@ull" all parse as null.
            if (ch != 'n') return false;
            return start_lit(c, "null");
        }
        return false;
    }

    bool start_key(Cursor & c, unsigned char ch) const {
        if (c.depth == 0) return false;
        Frame & f = c.st[c.depth - 1];
        if (ch == '}') {
            const bool no_declared = (f.schema < 0) || nd(f.schema).keys.empty();
            // The root object must carry at least one member; a nested one may
            // be empty ({"meta":{}}, [{}]), which is valid JSON everywhere.
            if (no_declared && f.next == 0 && c.depth == 1) return false;
            return close_obj(c);
        }
        if (ch != '"') return false;
        c.in_str = true;
        c.enum_lit.clear();
        c.key_has_content = false;
        if (f.schema < 0 || nd(f.schema).keys.empty()) {
            c.role    = S_KEY_ANY;      // unconstrained object: any key is legal
            c.pending = -1;
        } else {
            const Node & n = nd(f.schema);
            c.role    = S_KEY_NAMED;
            c.pending = n.kids[(size_t)f.next];
        }
        return true;
    }

    bool close_obj(Cursor & c) const {
        if (c.depth == 0) return false;
        Frame & f = c.st[c.depth - 1];
        if (f.arr) return false;
        if (f.schema >= 0 && (size_t)f.next < nd(f.schema).keys.size()) return false;
        --c.depth;
        return after_value(c);
    }

    bool feed_string(Cursor & c, unsigned char ch) const {
        if (c.esc) {
            c.esc = false;
            if (ch == 'u') { c.escu = 4; return true; }
            return ch == '"' || ch == '\\' || ch == '/' || ch == 'b' || ch == 'f' ||
                   ch == 'n' || ch == 'r' || ch == 't';
        }
        if (c.escu > 0) {
            --c.escu;
            return (ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f') || (ch >= 'A' && ch <= 'F');
        }
        if (ch == '\\') {
            // enum values and canonical keys are literal text: an escape cannot
            // match either, and allowing it would let the string run forever
            if (c.role == S_ENUM || c.role == S_KEY_NAMED) return false;
            c.esc = true;
            if (c.role == S_KEY_ANY) c.key_has_content = true;  // "\"" is a key
            return true;
        }
        if (ch == '"') {
            c.in_str = false;
            if (c.role == S_ENUM) {
                const std::vector<std::string> & cands = nd(c.cur).enums;
                bool hit = false;
                for (const auto & e : cands) if (e == c.enum_lit) { hit = true; break; }
                if (!hit) return false;
            }
            const int r = c.role;
            c.role = S_VALUE;
            if (r == S_KEY_ANY && !c.key_has_content) return false;   // no empty keys
            if (r == S_KEY_NAMED) {
                // a key must match the declared name exactly: a prefix is not a
                // key, and accepting one silently drops a required property
                if (c.depth == 0) return false;
                const Frame & f = c.st[c.depth - 1];
                if (f.schema < 0) return false;
                const Node & n = nd(f.schema);
                if ((size_t)f.next >= n.keys.size()) return false;
                if (n.keys[(size_t)f.next] != c.enum_lit) return false;
                c.need = N_COLON;
                return true;
            }
            if (r == S_KEY_ANY) { c.need = N_COLON; return true; }
            return after_value(c);
        }
        if (ch < 0x20) return false;
        if (c.role == S_ENUM) {
            c.enum_lit.push_back((char)ch);
            for (const auto & e : nd(c.cur).enums) {
                if (e.size() >= c.enum_lit.size() &&
                    e.compare(0, c.enum_lit.size(), c.enum_lit) == 0) return true;
            }
            return false;
        }
        if (c.role == S_KEY_NAMED) {
            c.enum_lit.push_back((char)ch);
            if (c.depth == 0) return false;
            const Frame & f = c.st[c.depth - 1];
            if (f.schema < 0) return false;
            const Node & n = nd(f.schema);
            if ((size_t)f.next >= n.keys.size()) return false;
            const std::string & want = n.keys[(size_t)f.next];
            return want.size() >= c.enum_lit.size() &&
                   want.compare(0, c.enum_lit.size(), c.enum_lit) == 0;
        }
        if (c.role == S_KEY_ANY) { c.enum_lit.push_back((char)ch); c.key_has_content = true; return true; }
        return true;
    }

    bool start_num(Cursor & c, unsigned char ch, bool integer_only) const {
        c.in_num          = true;
        c.num_digits      = false;
        c.num_dot         = false;
        c.num_exp         = false;
        c.num_zero        = false;
        c.num_first       = true;
        c.num_exp_sign_ok = false;
        c.int_only        = integer_only;
        return feed_number_byte(c, ch);
    }

    // Canonical JSON numbers only: no leading '+', no leading zeroes, no "1.",
    // no doubled signs.  Anything looser emits documents that parse as invalid,
    // which is the one thing this machine must never do.
    bool feed_number_byte(Cursor & c, unsigned char ch) const {
        const bool first = c.num_first;
        c.num_first = false;
        if (ch >= '0' && ch <= '9') {
            if (c.num_zero && !c.num_dot && !c.num_exp) return false;  // 01, -01, 0123
            if (!c.num_digits && ch == '0') c.num_zero = true;         // leading zero
            c.num_digits      = true;
            c.num_exp_sign_ok = false;
            return true;
        }
        if (ch == '-') {
            if (first) return true;                                    // leading sign
            if (c.num_exp && c.num_exp_sign_ok) { c.num_exp_sign_ok = false; return true; }
            return false;
        }
        if (ch == '+') {
            if (c.num_exp && c.num_exp_sign_ok) { c.num_exp_sign_ok = false; return true; }
            return false;
        }
        if (ch == '.') {
            if (c.int_only || !c.num_digits || c.num_dot || c.num_exp) return false;
            c.num_dot = true; c.num_digits = false; c.num_zero = false; return true;
        }
        if (ch == 'e' || ch == 'E') {
            if (c.int_only || !c.num_digits || c.num_exp) return false;
            c.num_exp = true; c.num_digits = false; c.num_zero = false; c.num_exp_sign_ok = true;
            return true;
        }
        return false;
    }

    bool start_lit(Cursor & c, const char * s) const {
        c.lit     = s;
        c.lit_pos = 1;                       // the first character is already consumed
        if (c.lit[1] == '\0') { c.lit = nullptr; return after_value(c); }
        return true;
    }

    bool feed_literal(Cursor & c, unsigned char ch) const {
        if (c.lit[c.lit_pos] != (char)ch) return false;
        ++c.lit_pos;
        if (c.lit[c.lit_pos] == '\0') { c.lit = nullptr; return after_value(c); }
        return true;
    }

    bool feed_sep(Cursor & c, unsigned char ch) const {
        if (c.depth == 0) return false;
        Frame & f = c.st[c.depth - 1];
        if (f.arr) {
            if (ch == ']') { --c.depth; return after_value(c); }
            if (ch == ',') {
                if (f.next == 0) return false;          // a leading comma is not a separator
                // Every element must be validated against the array's item
                // schema.  Without this reset `cur` still points at the last
                // leaf of element 1, so element 2 is forced to be the same
                // kind: [{"a":1},{"a":2}] was rejected while [{"a":1},999]
                // was accepted, and [[1,2],[3,4]] degraded the same way.
                c.cur = (f.schema >= 0) ? nd(f.schema).items : -1;
                c.need = N_VALUE;
                return true;
            }
            if (f.next == 0) return start_value(c, ch); // first element of an array
            return false;
        }
        if (ch == '}') {
            const bool no_declared = (f.schema < 0) || nd(f.schema).keys.empty();
            if (no_declared && f.next == 0 && c.depth == 1) return false;
            return close_obj(c);
        }
        if (ch == ',') {
            c.need = N_KEY;
            if (f.schema < 0 || nd(f.schema).keys.empty()) {
                c.cur = -1;                    // unconstrained object: any number of members
            } else {
                const Node & n = nd(f.schema);
                if ((size_t)f.next >= n.keys.size()) return false;  // no more properties
                c.cur = n.kids[(size_t)f.next];
            }
            return true;
        }
        return false;
    }

    bool after_value(Cursor & c) const {
        if (c.depth == 0) { c.done = true; return true; }
        Frame & f = c.st[c.depth - 1];
        ++f.next;
        c.need = N_SEP;                      // a separator or the closing bracket follows
        return true;
    }

    std::shared_ptr<const Schema> sch_;
    Cursor                        c_;
    std::vector<int32_t>          term_ids_;
};

} // namespace nibj
