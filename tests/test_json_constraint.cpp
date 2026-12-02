// Standalone unit test for src/json_constraint.hpp — no HIP, plain g++.
#include "../src/json_constraint.hpp"
#include <cstdio>
#include <string>
#include <vector>

using nibj::Constraint;

static int failures = 0;

static void expect_ok(const char * name, Constraint c, const std::string & s) {
    size_t pos = 0;
    for (char raw : s) {
        unsigned char ch = (unsigned char)raw;
        if (!c.feed(ch)) {
            std::printf("FAIL %-38s rejected at byte %zu (%s)\n", name, pos, s.substr(0, pos).c_str());
            ++failures;
            return;
        }
        ++pos;
    }
    if (!c.done()) {
        std::printf("FAIL %-38s did not complete: %s\n", name, s.c_str());
        ++failures;
        return;
    }
    std::printf("ok   %-38s %s\n", name, s.c_str());
}

static void expect_bad(const char * name, Constraint c, const std::string & s) {
    for (unsigned char ch : s) {
        if (!c.feed(ch) && !c.done()) {
            std::printf("ok   %-38s rejected %s\n", name, s.c_str());
            return;
        }
    }
    if (!c.done()) {                     // incomplete input is not a valid value
        std::printf("ok   %-38s incomplete %s\n", name, s.c_str());
        return;
    }
    std::printf("FAIL %-38s accepted invalid: %s\n", name, s.c_str());
    ++failures;
}

int main() {
    // {city: string}
    auto obj_city = [] {
        Constraint c;
        c.build_object({"city"}, {{}}, {nibj::Node::STR}, {true});
        return c;
    };
    expect_ok("object string", obj_city(), R"({"city":"Lisbon"})");
    expect_ok("object empty string", obj_city(), R"({"city":""})");
    expect_ok("object escaped", obj_city(), R"({"city":"a\"b\\c\n"})");
    expect_ok("object unicode escape", obj_city(), R"({"city":"a\u00e9"})");
    expect_bad("object wrong key", obj_city(), R"({"town":"Lisbon"})");
    expect_bad("object missing value", obj_city(), R"({"city"})");
    expect_bad("object unquoted value", obj_city(), R"({"city":Lisbon)");
    expect_bad("object no close", obj_city(), R"({"city":"Lisbon")");

    // two properties, in schema order
    Constraint two;
    two.build_object({"a", "b"}, {{}, {}}, {nibj::Node::INT, nibj::Node::BOOL}, {true, true});
    expect_ok("two props", two, R"({"a":-42,"b":true})");
    Constraint two2 = two;
    expect_bad("two props reversed", two2, R"({"b":true})");

    // enum
    Constraint en;
    en.build_object({"unit"}, {{"metric", "imperial"}}, {nibj::Node::ENUMV}, {true});
    expect_ok("enum metric", en, R"({"unit":"metric"})");
    expect_ok("enum imperial", en, R"({"unit":"imperial"})");
    Constraint en2 = en, en3 = en;
    expect_bad("enum other", en2, R"({"unit":"kelvin"})");
    expect_bad("enum prefix only", en3, R"({"unit":"metr"})");

    // numbers
    Constraint num;
    num.build_object({"n", "i"}, {{}, {}}, {nibj::Node::NUM, nibj::Node::INT}, {true, true});
    expect_ok("numbers", num, R"({"n":-3.5e10,"i":7})");
    Constraint num2 = num;
    expect_bad("int with fraction", num2, R"({"n":1.5,"i":1.5})");

    // canonical numbers only: the machine must never emit invalid JSON
    Constraint anynum;
    anynum.build_object({"n"}, {{}}, {nibj::Node::ANY}, {true});
    expect_bad("double minus", anynum, R"({"n":--1})");
    expect_bad("plus leading", anynum, R"({"n":+1})");
    expect_bad("double exponent sign", anynum, R"({"n":1e+-5})");
    expect_bad("leading zero", anynum, R"({"n":01})");
    expect_bad("trailing dot", anynum, R"({"n":1.})");
    expect_ok("exponent forms", anynum, R"({"n":1e-5})");
    expect_ok("zero", anynum, R"({"n":0})");
    expect_ok("negative zero fraction", anynum, R"({"n":-0.5})");

    // null / bool
    Constraint nul;
    nul.build_object({"x", "y"}, {{}, {}}, {nibj::Node::NUL, nibj::Node::BOOL}, {true, true});
    expect_ok("null+bool", nul, R"({"x":null,"y":false})");

    // array of strings
    Constraint arr;
    arr.build_array(nibj::Node::STR, {});
    expect_ok("array empty", arr, R"([])");
    expect_ok("array 2", arr, R"(["a","b"])");
    expect_bad("array trailing comma", arr, R"(["a",])");

    // any JSON
    Constraint any;
    any.build_any();
    expect_ok("any object", any, R"({"k":[1,2,{"z":null}]})");
    Constraint any2;
    any2.build_any();
    // a bare number is complete only when something terminates it, so accept
    // "no rejection" rather than "done" here
    bool accepted = true;
    for (char raw : std::string("42")) if (!any2.feed((unsigned char)raw)) accepted = false;
    std::printf("%s any scalar number accepted\n", accepted ? "ok  " : "FAIL");
    if (!accepted) ++failures;

    // required-only: optional props must be skipped
    Constraint req;
    req.build_object({"keep", "drop"}, {{}, {}}, {nibj::Node::STR, nibj::Node::STR}, {true, false});
    expect_ok("required only", req, R"({"keep":"y"})");

    // ---- token masking ---------------------------------------------------
    Constraint m;
    m.build_object({"city"}, {{}}, {nibj::Node::STR}, {true});
    m.advance("{\"city\":\"");
    std::vector<std::string> toks = {
        "",            // 0 special mid-value: blocked, or the model escapes the grammar
        "Lisbon",      // 1 inside the string: allowed
        "\"",          // 2 closes the string: allowed
        "}",           // 3 closes the object: allowed after close
        "abc",         // 4 plain text: not allowed inside a JSON string? it is
        "\n",          // 5 raw control char: not allowed inside a string
        "{",           // 6 structural noise inside string: allowed as content
        "Lisbon\"}",   // 7 completes the whole value: allowed
        "x y z",       // 8 spaces inside string are content: allowed
        "\x01",        // 9 control char: rejected
    };
    std::vector<uint8_t> mask;
    m.fill(mask, toks);
    auto allowed = [&](size_t i) { return mask[i] != 0; };
    std::printf("mask: special=%d 'Lisbon\"}'=%d control=%d newline=%d\n",
                allowed(0), allowed(7), allowed(9), allowed(5));
    if (allowed(0))  { std::printf("FAIL special token must be blocked mid-value\n"); ++failures; }
    if (!allowed(7)) { std::printf("FAIL completing token must be allowed\n"); ++failures; }
    if (allowed(9))  { std::printf("FAIL raw control char must be masked\n"); ++failures; }
    if (allowed(5))  { std::printf("FAIL raw newline inside string must be masked\n"); ++failures; }

    // once the value is complete only turn-ending tokens may follow, otherwise
    // the model appends prose after the JSON
    Constraint fin;
    fin.build_object({"city"}, {{}}, {nibj::Node::STR}, {true});
    fin.advance(R"({"city":"Lisbon"})");
    std::vector<std::string> ftoks = {"", " sure"};
    std::vector<uint8_t> fmask;
    fin.fill(fmask, ftoks);
    if (!fmask[0]) { std::printf("FAIL special must be allowed after completion\n"); ++failures; }
    if (fmask[1])  { std::printf("FAIL prose must be masked after completion\n"); ++failures; }

    // an unconstrained object may not close empty
    Constraint anyobj;
    anyobj.build_any_object();
    if (anyobj.feed('}')) { std::printf("FAIL empty unconstrained object was accepted\n"); ++failures; }
    expect_ok("any object with one member", anyobj, R"({"a":1})");

    // whitespace between tokens is legal and must not be rejected: models emit
    // pretty-printed JSON, and forcing a canonical layout mangles their output
    expect_ok("pretty printed object", anyobj, "{\n  \"a\": 1,\n  \"b\": [1, 2]\n}");
    Constraint ws;
    ws.build_object({"city"}, {{}}, {nibj::Node::STR}, {true});
    expect_ok("pretty printed typed object", ws, "{\n  \"city\": \"Lisbon\"\n}");
    // but an empty key is not a key
    Constraint emptykey;
    emptykey.build_any_object();
    expect_bad("empty key", emptykey, R"({"":"Tokyo"})");

    // a declared key must be complete: a prefix would silently drop the property
    Constraint prefix;
    prefix.build_object({"condition"}, {{}}, {nibj::Node::STR}, {true});
    expect_bad("truncated key", prefix, R"({"co":"Sunny"})");
    expect_ok("full key", prefix, R"({"condition":"Sunny"})");

    // after a completed value the machine deactivates
    Constraint d;
    d.build_object({"city"}, {{}}, {nibj::Node::STR}, {true});
    d.advance(R"({"city":"Lisbon"})");
    if (!d.done()) { std::printf("FAIL should be done after a full object\n"); ++failures; }

    // ====================================================================
    // Regression tests for the PR #15 review blockers (json_constraint.hpp)
    // ====================================================================

    // (4a) Node::NUL must verify its first byte: "xull" is not null.
    Constraint nulc;
    nulc.build_object({"x"}, {{}}, {nibj::Node::NUL}, {true});
    expect_bad("null first byte", nulc, R"({"x":xull})");
    Constraint nulc2;
    nulc2.build_object({"x"}, {{}}, {nibj::Node::NUL}, {true});
    expect_bad("null digit first byte", nulc2, R"({"x":9ull})");
    Constraint nulc3;
    nulc3.build_object({"x"}, {{}}, {nibj::Node::NUL}, {true});
    expect_ok("null valid", nulc3, R"({"x":null})");

    // (4b) Bytes after a completed value are not part of it.
    Constraint trail;
    trail.build_object({"city"}, {{}}, {nibj::Node::STR}, {true});
    trail.advance(R"({"city":"Lisbon")");
    std::vector<std::string> ttoks = {"}", "} Hello!", "\"}"};
    std::vector<uint8_t> tmask;
    trail.fill(tmask, ttoks);
    if (!tmask[0]) { std::printf("FAIL closing brace must be allowed\n"); ++failures; }
    if (tmask[1])  { std::printf("FAIL bytes after a complete value were accepted\n"); ++failures; }
    if (tmask[2])  { std::printf("FAIL stray close was accepted\n"); ++failures; }

    // (4c) A leading comma is not a separator: [,1]
    Constraint lead;
    lead.build_array(nibj::Node::INT, {});
    expect_bad("leading comma in array", lead, "[,1]");
    Constraint lead2;
    lead2.build_array(nibj::Node::INT, {});
    expect_ok("array ok again", lead2, "[1,2]");

    // (4d) A complete root number must let EOS end the turn.  7 is the EOS id;
    // without this the sampler is blocked until max_tokens.
    Constraint rnum;
    rnum.build_root(nibj::Node::INT, {});
    rnum.set_terminal_tokens({7});
    rnum.advance("42");
    if (rnum.done()) { std::printf("FAIL root number reported done too early\n"); ++failures; }
    std::vector<std::string> rtoks = {"3", "7", "x", "", "}", "", "", ""};  // index 7 = EOS id
    std::vector<uint8_t> rmask;
    rnum.fill(rmask, rtoks);
    if (!rmask[1]) { std::printf("FAIL root number cannot be extended\n"); ++failures; }
    if (!rmask[7]) { std::printf("FAIL EOS not allowed after a complete root number\n"); ++failures; }
    if (rmask[2])  { std::printf("FAIL junk allowed after a root number\n"); ++failures; }

    // (4e) Nested empty containers and escaped-only keys are valid JSON.
    Constraint nempty;
    nempty.build_any_object();
    expect_ok("nested empty object", nempty, R"({"meta":{}})");
    Constraint nempty2;
    nempty2.build_any_object();
    expect_ok("empty object in array", nempty2, R"({"a":[{}]})");
    Constraint esckey;
    esckey.build_any_object();
    expect_ok("escaped-only key", esckey, R"({"\"":1})");

    // (4f) When done, only registered end-of-turn ids are legal: allowing every
    // special let a second content block arm a second JSON object.
    Constraint term;
    term.build_object({"city"}, {{}}, {nibj::Node::STR}, {true});
    term.set_terminal_tokens({9});
    term.advance(R"({"city":"Lisbon"})");
    std::vector<std::string> ft2 = {"", "", "", "", "", "", "", "", "", ""};
    std::vector<uint8_t> fm2;
    term.fill(fm2, ft2);
    size_t allowed_specials = 0;
    for (size_t i = 0; i < fm2.size(); ++i) if (fm2[i]) ++allowed_specials;
    if (!fm2[9])      { std::printf("FAIL registered terminal id must be allowed\n"); ++failures; }
    if (allowed_specials != 1) {
        std::printf("FAIL %zu specials allowed after completion, expected 1\n", allowed_specials);
        ++failures;
    }

    // (4g) An unsatisfiable schema (enum value containing a backslash) must
    // degrade, never hand the sampler an all-zero mask.
    Constraint degr;
    degr.build_object({"u"}, {{"a\\b"}}, {nibj::Node::ENUMV}, {true});
    degr.advance(std::string("{\"u\":\"a"));
    std::vector<std::string> dtoks = {"b", "\"", "\\", "x"};
    std::vector<uint8_t> dmask;
    degr.fill(dmask, dtoks);
    size_t dallowed = 0;
    for (uint8_t v : dmask) if (v) ++dallowed;
    if (dallowed == 0) { std::printf("FAIL all-zero mask reached the sampler\n"); ++failures; }

    // (5/6) Nested schema nodes work when the caller builds the graph itself
    // (this is what the recursive server-side builder produces).
    {
        std::vector<nibj::Node> nodes(3);
        nodes[0].kind  = nibj::Node::INT;              // array element
        nodes[1].kind  = nibj::Node::ARR;
        nodes[1].items = 0;                            // "tags": [int]
        nodes[2].kind  = nibj::Node::OBJ;              // root
        nodes[2].keys  = {"tags"};
        nodes[2].kids  = {1};
        Constraint nested;
        nested.build_from_nodes(nodes, 2);
        expect_ok("nested array property", nested, R"({"tags":[1,2,3]})");
        Constraint nested2;
        nested2.build_from_nodes(nodes, 2);
        expect_bad("nested array rejects string", nested2, R"({"tags":"x"})");
    }

    // (review round 2, blocker 1) Every array element is validated against the
    // item schema.  cur used to stay on element 1's leaf, so element 2 was
    // forced to be the same kind.
    {
        std::vector<nibj::Node> an(3);
        an[0].kind = nibj::Node::OBJ;
        an[0].keys = {"a"};
        an[0].kids = {1};
        an[1].kind = nibj::Node::INT;
        an[2].kind = nibj::Node::ARR;
        an[2].items = 0;
        Constraint ao1; ao1.build_from_nodes(an, 2);
        expect_ok("array of objects, element 2", ao1, R"([{"a":1},{"a":2}])");
        Constraint ao2; ao2.build_from_nodes(an, 2);
        expect_ok("array of objects, element 3", ao2, R"([{"a":1},{"a":2},{"a":3}])");
        Constraint ao3; ao3.build_from_nodes(an, 2);
        expect_bad("array of objects rejects int element", ao3, R"([{"a":1},999])");

        std::vector<nibj::Node> aa(3);
        aa[0].kind = nibj::Node::INT;
        aa[1].kind = nibj::Node::ARR;
        aa[1].items = 0;
        aa[2].kind = nibj::Node::ARR;
        aa[2].items = 1;
        Constraint ar1; ar1.build_from_nodes(aa, 2);
        expect_ok("array of arrays, element 2", ar1, R"([[1,2],[3,4]])");
        Constraint ar2; ar2.build_from_nodes(aa, 2);
        expect_bad("array of arrays rejects scalar element", ar2, R"([[1,2],3])");
    }

    // (review round 2, blocker 2) Whitespace is legal between tokens but never
    // before the root value, where a stuck model could emit it until max_tokens.
    Constraint lw;
    lw.build_object({"a"}, {{}}, {nibj::Node::INT}, {true});
    expect_bad("leading whitespace before root value", lw, " {\"a\":1}");

    Constraint lwm;
    lwm.build_object({"a"}, {{}}, {nibj::Node::INT}, {true});
    std::vector<std::string> wtoks = {" ", "{", "\n", "\t", "\"a\""};
    std::vector<uint8_t> wmask;
    lwm.fill(wmask, wtoks);
    if (wmask[0] || wmask[2] || wmask[3]) {
        std::printf("FAIL whitespace token allowed at the root value\n");
        ++failures;
    }
    if (!wmask[1]) { std::printf("FAIL '{{' must be allowed at the root value\n"); ++failures; }

    Constraint wsr;
    wsr.build_object({"a"}, {{}}, {nibj::Node::INT}, {true});
    wsr.feed('{');
    bool run_ok = true;
    for (int i = 0; i < nibj::kJMaxWsRun; ++i) {
        if (!wsr.feed(' ')) { run_ok = false; break; }
    }
    if (!run_ok) { std::printf("FAIL interior whitespace run of kJMaxWsRun rejected\n"); ++failures; }
    if (wsr.feed(' ')) { std::printf("FAIL whitespace run is unbounded\n"); ++failures; }

    std::printf(failures ? "\n%d FAILURES\n" : "\nall tests passed\n", failures);
    return failures ? 1 : 0;
}
