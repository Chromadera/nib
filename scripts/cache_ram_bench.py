#!/usr/bin/env python3
"""cache_ram_bench.py - HTTP-level benchmark of nib's host-RAM prompt cache (--cache-ram).

Runs against a running `nib serve` (OpenAI-compatible API) and writes one JSON line per request
and per scenario summary to <out>/<tag>.jsonl.  `report` turns every .jsonl in a directory into a
Markdown report that compares --cache-ram off vs on (and the slot counts with each other).

Scenarios
  basic    functional smoke: text, SSE stream, tool call + tool result, multimodal, N concurrent
  scale    decode throughput vs concurrency (1 / 2 / 4 streams of --gen-tokens tokens)
  evict    one conversation evicted by another: next turn restored from host RAM vs cold prefill
  multi    N conversations x 2 turns (all turn 1 first, then all turn 2), --doc-tokens contexts
  reason   turn that sends the assistant message back WITHOUT its reasoning: same slot, and with
           slot 0 kept busy (so the conversation lives on another slot)
  stress   N conversations x 3 turns fired in concurrent rounds, compared with each one alone
  stall    decode-time cost: long generations stream while a request evicts a conversation, one
           that evicts nothing (control) and the evicted conversation's next turn
  mm       multimodal conversation (image + document) evicted and restored
  reset    POST /api/reset-kv empties the host cache
  With --long-doc-tokens > 0, `multi` and `stall` also run with that context length.

usage:
  cache_ram_bench.py run    [--host 127.0.0.1] [--port 18444] --out DIR --tag NAME
                            [--scenarios basic,scale,evict,multi,reason,stress,stall,mm,reset]
                            [--doc-tokens 6000] [--long-doc-tokens 0] [--n-conv 8]
                            [--gen-tokens 256] [--repeat 1] [--max-streams 4]
  cache_ram_bench.py report DIR [--markdown FILE]
  cache_ram_bench.py health [--host 127.0.0.1] [--port 18444] [--wait SECONDS]

Python 3.8+, standard library only.  Every request uses temperature=0; each conversation carries a
seeded fictional "record sheet" (access code, ship, dock day, harbor master), so an answer can only
come from the context: a restored conversation that lost context answers wrong.
"""
import argparse
import base64
import glob
import http.client
import json
import os
import random
import statistics
import struct
import sys
import threading
import time
import zlib

# ----------------------------------------------------------------------------------------------------
# Conversation material
# ----------------------------------------------------------------------------------------------------
WORDS = ("harbor lantern ledger quiet meadow compass timber anchor velvet cascade orbit thistle cobalt "
         "raster beacon fjord cinder tessera willow quartz sombre kettle parcel drift ember sable lattice "
         "corridor mantle bramble fissure gust zephyr crescent tarn vellum").split()
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
SHIPS = ["Meridian", "Cassiopeia", "Vagrant Wind", "Halcyon", "Iron Tern", "Selene", "Low Sun", "Pale Horse",
         "Aurora", "Petrel", "Sable Kite", "Wandering Star"]
GATES = ["northern", "southern", "eastern", "western", "upper", "lower", "inner", "outer"]
MASTERS = ["Ines Valera", "Tomas Reig", "Marta Coll", "Jordi Serra", "Nuria Vidal", "Pere Font",
           "Alba Mari", "Dani Roca", "Sole Mar", "Ivo Lluch", "Lena Pons", "Ramon Vives"]
TOKENS_PER_WORD = 1.9  # this vocabulary with the o200k tokenizer; the report shows the real token counts

STORY_TOPICS = ["a storm at sea and a lighthouse keeper", "a desert caravan and a lost city",
                "a mountain rescue in a blizzard", "a night train through the mountains",
                "a small ship crossing an ocean", "an expedition into a vast cave system",
                "a long journey on horseback", "a year in a remote observatory"]
SHORT_PROMPTS = ["In one short sentence, what is the sum of 2 and 3?",
                 "In one short sentence, what is the sum of 7 and 9?"]
TOOLS = [{"type": "function", "function": {
    "name": "get_current_weather", "description": "Get the current weather in a given city",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"},
                                                    "unit": {"type": "string", "enum": ["c", "f"]}},
                   "required": ["city"]}}}]
HOST_CACHE_KEYS = ("enabled", "budget_mib", "entries", "used_mib", "shadow_mib", "offloads",
                   "incremental_offloads", "hits", "hit_tokens", "prompt_end_hits", "mtp_restores",
                   "evictions", "failures", "offload_ms_avg", "restore_ms_avg",
                   "checkpoint_saves", "checkpoint_rewinds", "checkpoint_save_ms_avg", "checkpoint_mib")


class Sheet:
    """A conversation: a long document with three fictional facts and one question per fact."""

    def __init__(self, seed, n_words):
        rnd = random.Random(seed)
        self.code = "%04d-%s" % (rnd.randint(1000, 9999),
                                 "".join(rnd.choice("ABCDEFGHJKLMNPQRSTUVWXYZ") for _ in range(2)))
        self.ship = rnd.choice(SHIPS)
        self.day = rnd.choice(DAYS)
        self.gate = rnd.choice(GATES)
        self.master = rnd.choice(MASTERS)
        body = []
        while len(body) < n_words:
            body.extend(rnd.choice(WORDS) for _ in range(rnd.randint(7, 14)))
            body[-1] += "."
        body.insert(len(body) // 3, "The access code for the %s gate is %s." % (self.gate, self.code))
        body.insert((2 * len(body)) // 3, "The supply ship %s docks on %s." % (self.ship, self.day))
        body.insert(min(len(body) - 1, (2 * len(body)) // 3 + 20),
                    "The harbor master of this port is %s." % self.master)
        head = "Record sheet %d, revision %d. " % (rnd.randint(100, 999), rnd.randint(1, 40))
        self.doc = head + " ".join(body)
        self.q1 = ("According to the record sheet above, what is the access code for the %s gate? "
                   "Reply with only the code." % self.gate)
        self.a1 = self.code
        self.q2 = ("According to the record sheet above, on which day of the week does the supply ship dock? "
                   "Reply with only the day.")
        self.a2 = self.day
        self.q3 = ("According to the record sheet above, who is the harbor master of this port? "
                   "Reply with only the name.")
        self.a3 = self.master

    def turn1(self):
        return [{"role": "user", "content": self.doc + "\n\n" + self.q1}]

    def turn2(self, answer1):
        return self.turn1() + [{"role": "assistant", "content": answer1},
                               {"role": "user", "content": self.q2}]

    def turn3(self, answer1, answer2):
        return self.turn2(answer1) + [{"role": "assistant", "content": answer2},
                                      {"role": "user", "content": self.q3}]


def sheet(seed, tokens):
    return Sheet(seed, max(64, int(tokens / TOKENS_PER_WORD)))


def correct(rec, answer):
    return bool(rec.get("content")) and answer.lower() in rec["content"].lower()


def red_png(w=96, h=96):
    """A solid red PNG, so the multimodal checks need no image file."""
    raw = b"".join(b"\x00" + b"\xff\x00\x00" * w for _ in range(h))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xffffffff)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def red_image_part():
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(red_png()).decode()}}


def rnd(v, n=1):
    return round(v, n) if isinstance(v, float) else v


def mean(vals):
    vals = [v for v in vals if v is not None]
    return statistics.mean(vals) if vals else None


def quant(sorted_vals, q):
    if not sorted_vals:
        return None
    return sorted_vals[min(len(sorted_vals) - 1, int(len(sorted_vals) * q))]


# ----------------------------------------------------------------------------------------------------
# HTTP
# ----------------------------------------------------------------------------------------------------
def http_request(host, port, method, path, body=None, timeout=1800, on_piece=None):
    """One HTTP request.  With on_piece(t, piece) the SSE chat stream is parsed and a dict with
    content / times / timings / usage / ttft_s / itl_* keys is returned; otherwise the JSON body."""
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    data = json.dumps(body).encode() if body is not None else None
    headers = {"Content-Type": "application/json"} if data else {}
    t0 = time.perf_counter()
    conn.request(method, path, data, headers)
    resp = conn.getresponse()
    if on_piece is None or resp.status != 200:
        raw = resp.read()
        conn.close()
        try:
            return resp.status, json.loads(raw)
        except ValueError:
            return resp.status, {"raw": raw[:600].decode("utf-8", "replace")}
    pieces, times, finish, last = [], [], None, None
    while True:
        line = resp.readline()
        if not line:
            break
        now = time.perf_counter()
        line = line.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            break
        try:
            obj = json.loads(payload)
        except ValueError:
            continue
        choices = obj.get("choices") or []
        if choices and choices[0].get("finish_reason"):
            finish = choices[0]["finish_reason"]
        delta = (choices[0].get("delta") or {}) if choices else {}
        piece = delta.get("content") or ""
        if piece:
            times.append(now - t0)
        pieces.append(piece)
        if "usage" in obj or "timings" in obj:
            last = obj
        on_piece(now - t0, piece)
    conn.close()
    gaps = sorted((b - a) * 1000.0 for a, b in zip(times, times[1:]))
    return resp.status, {"content": "".join(pieces), "times": times, "finish_reason": finish,
                         "timings": (last or {}).get("timings"), "usage": (last or {}).get("usage"),
                         "ttft_s": times[0] if times else None, "wall_s": time.perf_counter() - t0,
                         "itl_p50_ms": quant(gaps, 0.5), "itl_p99_ms": quant(gaps, 0.99),
                         "itl_max_ms": gaps[-1] if gaps else None}


def get_health(host, port):
    try:
        status, js = http_request(host, port, "GET", "/health", timeout=10)
    except OSError:
        return {}
    return js if status == 200 else {}


# ----------------------------------------------------------------------------------------------------
# Benchmark client
# ----------------------------------------------------------------------------------------------------
class Bench:
    def __init__(self, args):
        self.host, self.port, self.model, self.args = args.host, args.port, args.model, args
        self.file = open(os.path.join(args.out, args.tag + ".jsonl"), "a")
        self.server = self.describe_server()

    def http(self, method, path, body=None, timeout=1800, on_piece=None):
        return http_request(self.host, self.port, method, path, body, timeout, on_piece)

    def health(self):
        return get_health(self.host, self.port)

    def describe_server(self):
        h = self.health()
        hc = h.get("host_cache") or {}
        return {"version": h.get("version"), "gpu_name": h.get("gpu_name"), "gpu_arch": h.get("gpu_arch"),
                "max_slots": h.get("max_slots"), "kv_type": h.get("kv_type"), "sparse_pages": h.get("sparse_pages"),
                "mtp": h.get("mtp"), "vision": h.get("vision"), "cache": bool(hc.get("enabled")),
                "budget_mib": hc.get("budget_mib"), "vram_gib": h.get("vram_gib")}

    def host_cache(self):
        hc = self.health().get("host_cache") or {}
        return {k: rnd(hc[k], 2) for k in HOST_CACHE_KEYS if k in hc}

    def chat(self, messages, max_tokens=32, tools=None, stream=False, effort="none", on_piece=None):
        body = {"model": self.model, "messages": messages, "temperature": 0,
                "max_tokens": max_tokens, "stream": stream}
        if tools:
            body["tools"] = tools
        if effort:
            body["reasoning_effort"] = effort
        if stream:
            body["stream_options"] = {"include_usage": True}
            on_piece = on_piece or (lambda *_: None)
        return self.http("POST", "/v1/chat/completions", body, on_piece=on_piece)

    # ---- records -------------------------------------------------------------------------------------
    def record(self, res, scenario, name, **extra):
        status, js = res
        rec = {"kind": "request", "scenario": scenario, "name": name, "status": status, "ts": round(time.time(), 3)}
        usage, timings = js.get("usage"), js.get("timings")
        if status == 200 and "choices" in js:
            choice = js["choices"][0]
            msg = choice.get("message") or {}
            rec.update(content=msg.get("content") or "", reasoning_chars=len(msg.get("reasoning_content") or ""),
                       tool_calls=[tc.get("function") or {} for tc in (msg.get("tool_calls") or [])],
                       finish_reason=choice.get("finish_reason"))
        elif status == 200 and "times" in js:      # streamed reply, parsed by http_request()
            rec.update(content=js.get("content") or "", tool_calls=[], finish_reason=js.get("finish_reason"))
        else:
            rec.update(content="", error=(js.get("error") if isinstance(js, dict) else None) or js.get("raw"))
        rec.update(prompt_tokens=(usage or {}).get("prompt_tokens"),
                   completion_tokens=(usage or {}).get("completion_tokens"),
                   cached_tokens=((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens"),
                   prompt_ms=(timings or {}).get("prompt_ms"), slot=(timings or {}).get("slot"),
                   mtp_used=(timings or {}).get("mtp_used"), decode_tps=(timings or {}).get("predicted_per_second"))
        for k in ("ttft_s", "wall_s", "itl_p50_ms", "itl_p99_ms", "itl_max_ms"):
            if k in js:
                rec[k] = rnd(js[k], 4)
        rec.update(extra)
        return rec

    def emit(self, rec):
        rec = {k: rnd(v, 3) for k, v in rec.items() if k not in ("server", "times")}
        rec["server"] = self.server
        self.file.write(json.dumps(rec) + "\n")
        self.file.flush()

    def summary(self, scenario, **fields):
        rec = {"kind": "summary", "scenario": scenario, "ts": round(time.time(), 3)}
        rec.update(fields)
        self.emit(rec)
        shown = {k: v for k, v in fields.items() if k not in ("host_cache", "turns")}
        print("  [%s] %s" % (scenario, json.dumps(shown)[:400]))

    # ---- helpers -------------------------------------------------------------------------------------
    def wait_idle(self, timeout=600.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            h = self.health()
            if h and h.get("active_requests", 0) == 0 and not h.get("busy"):
                return h
            time.sleep(0.1)
        return self.health()

    def reset_kv(self):
        self.http("POST", "/api/reset-kv", {})
        time.sleep(1.0)
        self.wait_idle()

    def parallel(self, fn, n):
        out = [None] * n

        def one(i):
            out[i] = fn(i)

        threads = [threading.Thread(target=one, args=(i,)) for i in range(n)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        return out

    def streamed(self, messages, max_tokens):
        """Streamed generation; keeps the arrival time of every piece in rec["times"]."""
        times = []
        rec = self.record(self.chat(messages, max_tokens, stream=True, on_piece=lambda t, _p: times.append(t)),
                          "stream", "stream")
        rec["times"] = times
        rec["decode_tps_client"] = ((len(times) - 1) / (times[-1] - times[0])) if len(times) > 2 else None
        return rec

    def activity(self, n):
        status, js = self.http("GET", "/api/activity")
        if isinstance(js, list):
            rows = js
        elif isinstance(js, dict):
            rows = js.get("activity") or js.get("items") or []
        else:
            rows = []
        return rows[-n:] if rows else []

    # ---- scenarios -----------------------------------------------------------------------------------
    def sc_basic(self):
        self.wait_idle()
        question = "Write a haiku about GPUs."
        text = self.record(self.chat([{"role": "user", "content": question}], 60), "basic", "text")
        stream = self.record(self.chat([{"role": "user", "content": question}], 60, stream=True), "basic", "text-stream")
        ask = "What's the weather in Barcelona right now? Use the tool."
        call = self.record(self.chat([{"role": "user", "content": ask}], 200, tools=TOOLS, effort=None), "basic", "tool-call")
        tool_name, result = None, self.record((0, {"error": "no tool call"}), "basic", "tool-result")
        if call["tool_calls"]:
            fn = call["tool_calls"][0]
            tool_name = fn.get("name")
            try:
                city = json.loads(fn.get("arguments") or "{}").get("city", "Barcelona")
            except ValueError:
                city = "Barcelona"
            result = self.record(self.chat([
                {"role": "user", "content": ask},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "call_0", "type": "function", "function": fn}]},
                {"role": "tool", "tool_call_id": "call_0",
                 "content": json.dumps({"city": city, "temperature_c": 22, "condition": "sunny"})}],
                120, tools=TOOLS, effort=None), "basic", "tool-result")
        mm = self.record(self.chat([{"role": "user", "content": [
            {"type": "text", "text": "What is the dominant color of this image? Answer with one word."},
            red_image_part()]}], 20), "basic", "multimodal")
        topics = ["the sea", "autumn rain", "a train station", "old libraries"]

        def haiku(i):
            msg = [{"role": "user", "content": "Write a haiku about %s." % topics[i]}]
            return self.record(self.chat(msg, 60, stream=True), "basic", "concurrent-%d" % i, stream_index=i)

        n = min(len(topics), self.server["max_slots"] or 1)
        conc = self.parallel(haiku, n) if n > 1 else []
        for r in [text, stream, call, result, mm] + conc:
            self.emit(r)
        self.summary("basic", text_ok=bool(text["content"]),
                     stream_equals_text=(stream["content"].strip() == text["content"].strip()),
                     tool_name=tool_name, tool_result_mentions_weather=("22" in result.get("content", "")),
                     multimodal_answer=mm["content"].strip()[:20], multimodal_ok=("red" in mm["content"].lower()),
                     concurrent_statuses=[r["status"] for r in conc], concurrent_mtp=[r["mtp_used"] for r in conc],
                     non_200=[r["name"] for r in [text, stream, call, result, mm] + conc if r["status"] != 200])

    def sc_scale(self):
        n_max = min(self.args.max_streams, self.server["max_slots"] or 1)
        for n in [k for k in (1, 2, 3, 4, 6, 8) if k <= n_max]:
            for rep in range(self.args.repeat):
                self.wait_idle()

                def story(i):
                    msg = [{"role": "user", "content": "Write a long, detailed and vivid story about %s, in many chapters. "
                                                       "Do not stop early." % STORY_TOPICS[i % len(STORY_TOPICS)]}]
                    return self.streamed(msg, self.args.gen_tokens)

                t0 = time.perf_counter()
                res = self.parallel(story, n)
                wall = time.perf_counter() - t0
                for r in res:
                    self.emit(r)
                act = self.activity(n)
                toks = sum(r["completion_tokens"] or 0 for r in res)
                self.summary("scale", n_streams=n, rep=rep, wall_s=wall, completion_tokens=toks,
                             aggregate_tps=(toks / wall) if wall else None,
                             per_stream_tps_client=mean([r["decode_tps_client"] for r in res]),
                             per_stream_tps_server=mean([a.get("decode_tps") for a in act]),
                             prefill_tps=mean([a.get("prompt_tps") for a in act]),
                             itl_p50_ms=mean([r["itl_p50_ms"] for r in res]),
                             itl_max_ms=max([r["itl_max_ms"] or 0 for r in res]),
                             ttft_s_mean=mean([r["ttft_s"] for r in res]),
                             ttft_s_max=max([r["ttft_s"] or 0 for r in res]),
                             mtp=[a.get("mtp") for a in act], statuses=[r["status"] for r in res])

    def sc_evict(self):
        A, B = sheet(1001, self.args.doc_tokens), sheet(1002, self.args.doc_tokens)
        self.wait_idle()
        a1 = self.record(self.chat(A.turn1(), 32), "evict", "ref-A1")
        ref = self.record(self.chat(A.turn2(a1["content"].strip()), 32), "evict", "ref-A2-vram")
        self.emit(a1)
        ref["correct"] = correct(ref, A.a2)
        self.emit(ref)
        self.reset_kv()
        a1 = self.record(self.chat(A.turn1(), 32), "evict", "A1")
        self.emit(a1)
        self.emit(self.record(self.chat(B.turn1(), 32), "evict", "B1"))
        t2 = self.record(self.chat(A.turn2(a1["content"].strip()), 32), "evict", "A2-evicted")
        t2["correct"] = correct(t2, A.a2)
        self.emit(t2)
        self.summary("evict", tokens=a1["prompt_tokens"], cold_prompt_ms=a1["prompt_ms"],
                     vram_prompt_ms=ref["prompt_ms"], vram_cached=ref["cached_tokens"],
                     evicted_prompt_ms=t2["prompt_ms"], evicted_cached=t2["cached_tokens"],
                     evicted_mtp=t2["mtp_used"], correct=t2["correct"], host_cache=self.host_cache())

    def _multi(self, scenario, tokens):
        sheets = [sheet(2000 + i, tokens) for i in range(self.args.n_conv)]
        self.wait_idle()
        r1 = self.record(self.chat(sheets[0].turn1(), 32), scenario, "ref-A1")
        r2 = self.record(self.chat(sheets[0].turn2(r1["content"].strip()), 32, stream=True), scenario, "ref-A2-vram")
        r2["correct"] = correct(r2, sheets[0].a2)
        self.emit(r1)
        self.emit(r2)
        self.reset_kv()
        answers, t1, t2 = {}, [], []
        for i, s in enumerate(sheets):
            r = self.record(self.chat(s.turn1(), 32, stream=True), scenario, "turn1", conv=i, turn=1)
            r["correct"] = correct(r, s.a1)
            answers[i] = r["content"].strip()
            t1.append(r)
            self.emit(r)
        for i, s in enumerate(sheets):
            r = self.record(self.chat(s.turn2(answers[i]), 32, stream=True), scenario, "turn2", conv=i, turn=2)
            r["correct"] = correct(r, s.a2)
            t2.append(r)
            self.emit(r)
        if self.server["cache"] and (mean([r["cached_tokens"] for r in t2]) or 0) < 1:
            print("  WARNING: nothing was restored, although --cache-ram is on: the budget is smaller than %d "
                  "conversations of %s tokens, so every entry is evicted before its next turn" % (len(sheets), r1["prompt_tokens"]))
        t1_ms = mean([r["prompt_ms"] for r in t1]) if t1[0]["prompt_ms"] is not None else None
        self.summary(scenario, tokens=r1["prompt_tokens"], n_conv=len(sheets),
                     vram_ref_prompt_ms=r2["prompt_ms"], vram_ref_cached=r2["cached_tokens"],
                     turn1_ttft_s_mean=mean([r["ttft_s"] for r in t1]),
                     turn2_prompt_ms=mean([r["prompt_ms"] for r in t2]) if t2[0]["prompt_ms"] is not None else None,
                     turn2_ttft_s_mean=mean([r["ttft_s"] for r in t2]),
                     turn2_ttft_s_max=max([r["ttft_s"] or 0 for r in t2]),
                     turn2_cached_tokens=mean([r["cached_tokens"] for r in t2]),
                     turn1_correct=sum(r["correct"] for r in t1), turn2_correct=sum(r["correct"] for r in t2),
                     turn2_mtp=sorted({str(r["mtp_used"]) for r in t2}), host_cache=self.host_cache())
        if t1_ms is not None:
            print("  (%s: turn-1 prefill prompt_ms mean %s)" % (scenario, round(t1_ms)))

    def sc_multi(self):
        self._multi("multi", self.args.doc_tokens)
        if self.args.long_doc_tokens > 0:
            self._multi("multi-long", self.args.long_doc_tokens)

    def _t2_without_reasoning(self, s, answer1):
        return s.turn1() + [{"role": "assistant", "content": answer1.strip()}, {"role": "user", "content": s.q2}]

    def sc_reason(self):
        s = sheet(4200, self.args.doc_tokens)
        self.wait_idle()
        r1 = self.record(self.chat(s.turn1(), 400, effort=None), "reason", "same-slot-t1")
        r2 = self.record(self.chat(self._t2_without_reasoning(s, r1["content"]), 400, effort=None), "reason", "same-slot-t2")
        r1["correct"], r2["correct"] = correct(r1, s.a1), correct(r2, s.a2)
        self.emit(r1)
        self.emit(r2)
        out = {"same_slot": {"had_reasoning": r1["reasoning_chars"] > 0, "slot": r2["slot"],
                             "prompt_tokens": r2["prompt_tokens"], "cached_tokens": r2["cached_tokens"],
                             "prompt_ms": r2["prompt_ms"], "mtp_used": r2["mtp_used"], "correct": r2["correct"]}}
        if (self.server["max_slots"] or 1) > 1:
            s2 = sheet(4100, self.args.doc_tokens)
            holder = {}

            def hold():
                msg = [{"role": "user", "content": "Write an extremely long and detailed essay on the history of "
                                                   "computing. Do not stop early; at least 3000 words."}]
                holder["res"] = self.streamed(msg, 1500)

            th = threading.Thread(target=hold)
            th.start()
            time.sleep(2.5)
            q1 = self.record(self.chat(s2.turn1(), 400, effort=None), "reason", "other-slot-t1")
            q2 = self.record(self.chat(self._t2_without_reasoning(s2, q1["content"]), 400, effort=None), "reason", "other-slot-t2")
            th.join()
            q1["correct"], q2["correct"] = correct(q1, s2.a1), correct(q2, s2.a2)
            for r in (holder["res"], q1, q2):
                self.emit(r)
            out["other_slot"] = {"turn1_slot": q1["slot"], "slot": q2["slot"], "prompt_tokens": q2["prompt_tokens"],
                                 "cached_tokens": q2["cached_tokens"], "prompt_ms": q2["prompt_ms"],
                                 "cached_fraction": (q2["cached_tokens"] or 0) / max(1, q2["prompt_tokens"] or 1),
                                 "mtp_used": q2["mtp_used"], "correct": q2["correct"]}
        self.summary("reason", **out, host_cache=self.host_cache())

    def sc_stress(self):
        sheets = [sheet(5000 + i, self.args.doc_tokens) for i in range(self.args.n_conv)]
        ref, tokens = {}, None
        for i, s in enumerate(sheets):
            self.reset_kv()
            r1 = self.record(self.chat(s.turn1(), 24), "stress", "ref-t1", conv=i, turn=1)
            a1 = r1["content"].strip()
            r2 = self.record(self.chat(s.turn2(a1), 24), "stress", "ref-t2", conv=i, turn=2)
            a2 = r2["content"].strip()
            r3 = self.record(self.chat(s.turn3(a1, a2), 24), "stress", "ref-t3", conv=i, turn=3)
            for r in (r1, r2, r3):
                self.emit(r)
            ref[i] = (a1, a2, r3["content"].strip())
            tokens = r1["prompt_tokens"]
        self.reset_kv()
        answers = {i: ["", "", ""] for i in range(len(sheets))}
        per_turn = []
        for turn in (1, 2, 3):
            def one(i, turn=turn):
                s = sheets[i]
                if turn == 1:
                    msgs = s.turn1()
                elif turn == 2:
                    msgs = s.turn2(answers[i][0])
                else:
                    msgs = s.turn3(answers[i][0], answers[i][1])
                return self.record(self.chat(msgs, 24, stream=True), "stress", "turn%d" % turn, conv=i, turn=turn)

            rs = self.parallel(one, len(sheets))
            for i, r in enumerate(rs):
                c = r["content"].strip()
                answers[i][turn - 1] = c
                expected = [sheets[i].a1, sheets[i].a2, sheets[i].a3][turn - 1]
                r["correct"] = expected.lower() in c.lower()
                r["identical_to_reference"] = (c == ref[i][turn - 1])
                self.emit(r)
            per_turn.append({"turn": turn, "n": len(rs), "ttft_s_mean": mean([r["ttft_s"] for r in rs]),
                             "ttft_s_max": max([r["ttft_s"] or 0 for r in rs]),
                             "cached_tokens_mean": mean([r["cached_tokens"] for r in rs]),
                             "correct": sum(r["correct"] for r in rs),
                             "identical": sum(r["identical_to_reference"] for r in rs),
                             "statuses": sorted({r["status"] for r in rs})})
        self.summary("stress", tokens=tokens, n_conv=len(sheets), turns=per_turn, host_cache=self.host_cache())

    def _stall(self, scenario, tokens):
        n_slots = self.server["max_slots"] or 1
        longs = [sheet(8000 + i, tokens) for i in range(n_slots)]

        def fill(i):
            return self.record(self.chat(longs[i].turn1(), 16), scenario, "fill", conv=i)

        for r in self.parallel(fill, n_slots):
            self.emit(r)
        time.sleep(1.0)
        n_holders = n_slots - 1 if n_slots > 1 else 1
        holders = [None] * n_holders
        t0h = time.perf_counter()

        def hold(i):
            msg = [{"role": "user", "content": "Write a long, vivid and detailed story about %s. Do not stop early."
                                               % STORY_TOPICS[i % 4]}]
            holders[i] = self.streamed(msg, 900)

        threads = [threading.Thread(target=hold, args=(i,)) for i in range(n_holders)]
        for t in threads:
            t.start()
        marks, reqs = {}, {}

        def probe(label, msgs, max_tokens=24):
            t_start = time.perf_counter() - t0h
            r = self.record(self.chat(msgs, max_tokens), scenario, label)
            marks[label] = (t_start, time.perf_counter() - t0h)
            reqs[label] = r
            self.emit(r)
            return r

        last = longs[-1]
        if n_slots > 1:   # with one slot the holder owns it: the probes run after it, only their own latency counts
            time.sleep(2.5)
            marks["baseline"] = (1.5, 2.5)
            probe("evict", [{"role": "user", "content": SHORT_PROMPTS[0]}])
            probe("control", [{"role": "user", "content": SHORT_PROMPTS[1]}])
            probe("restore", last.turn2("x"))
        for t in threads:
            t.join()
        if n_slots == 1:
            probe("restore", last.turn2("x"))
            probe("evict", [{"role": "user", "content": SHORT_PROMPTS[0]}])

        windows = {}
        for i, r in enumerate(holders):
            times = r.pop("times", [])
            r["decode_tps_client"] = ((len(times) - 1) / (times[-1] - times[0])) if len(times) > 2 else None
            r["scenario"], r["name"] = scenario, "holder"
            for label, (t_a, t_b) in marks.items():
                inside = [t for t in times if t_a <= t <= t_b]
                g = sorted((b - a) * 1000.0 for a, b in zip(inside, inside[1:]))
                windows.setdefault(label, []).append({"holder": i, "itl_max_ms": g[-1] if g else None,
                                                      "stalled_ms": sum(g), "tokens": len(inside)})
            self.emit(r)
        events = {}
        for label, r in reqs.items():
            t_a, t_b = marks[label]
            events[label] = {"wall_ms": (t_b - t_a) * 1000.0, "prompt_ms": r["prompt_ms"], "slot": r["slot"],
                             "prompt_tokens": r["prompt_tokens"], "cached_tokens": r["cached_tokens"],
                             "correct": correct(r, last.a2) if label == "restore" else None,
                             "holder_gaps": windows.get(label, [])}
        self.summary(scenario, tokens=reqs["restore"]["prompt_tokens"], slots=n_slots, holders=len(holders),
                     holder_prompt_ms=[r["prompt_ms"] for r in holders],
                     holder_decode_tps=[r["decode_tps_client"] for r in holders],
                     holder_gap_baseline=windows.get("baseline", []), **events, host_cache=self.host_cache())

    def sc_stall(self):
        self._stall("stall", self.args.doc_tokens)
        if self.args.long_doc_tokens > 0:
            self._stall("stall-long", self.args.long_doc_tokens)

    def sc_mm(self):
        M, B = sheet(7001, self.args.doc_tokens), sheet(7002, self.args.doc_tokens)

        def turn1():
            return [{"role": "user", "content": [
                {"type": "text", "text": M.doc}, red_image_part(),
                {"type": "text", "text": "What is the dominant color of the image? Answer with one word."}]}]

        def turn2(answer1):
            return turn1() + [{"role": "assistant", "content": answer1}, {"role": "user", "content": M.q2}]

        self.wait_idle()
        r1 = self.record(self.chat(turn1(), 16), "mm", "ref-t1")
        r2 = self.record(self.chat(turn2(r1["content"].strip()), 16), "mm", "ref-t2-vram")
        r2["correct"] = correct(r2, M.a2)
        self.emit(r1)
        self.emit(r2)
        self.reset_kv()
        r1 = self.record(self.chat(turn1(), 16), "mm", "t1")
        self.emit(r1)
        self.emit(self.record(self.chat(B.turn1(), 16), "mm", "B1"))
        t2 = self.record(self.chat(turn2(r1["content"].strip()), 16), "mm", "t2-evicted")
        t2["correct"] = correct(t2, M.a2)
        self.emit(t2)
        self.summary("mm", tokens=r1["prompt_tokens"], image_answer=r1["content"].strip()[:10],
                     vram_prompt_ms=r2["prompt_ms"], evicted_prompt_ms=t2["prompt_ms"],
                     evicted_cached=t2["cached_tokens"], correct=t2["correct"], host_cache=self.host_cache())

    def sc_reset(self):
        before = self.host_cache()
        self.reset_kv()
        after = self.host_cache()
        self.summary("reset", entries_before=before.get("entries"), entries_after=after.get("entries"),
                     used_mib_before=before.get("used_mib"), used_mib_after=after.get("used_mib"))


SCENARIOS = {"basic": Bench.sc_basic, "scale": Bench.sc_scale, "evict": Bench.sc_evict, "multi": Bench.sc_multi,
             "reason": Bench.sc_reason, "stress": Bench.sc_stress, "stall": Bench.sc_stall, "mm": Bench.sc_mm,
             "reset": Bench.sc_reset}


def cmd_run(args):
    os.makedirs(args.out, exist_ok=True)
    bench = Bench(args)
    print("server: %s" % json.dumps(bench.server))
    if not bench.server.get("max_slots"):
        print("ERROR: /health did not answer on %s:%d (start `nib serve` first, or use --host/--port)"
              % (args.host, args.port), file=sys.stderr)
        return 2
    bench.emit({"kind": "start", "scenario": "start", "args": {k: v for k, v in vars(args).items()}})
    for name in [n.strip() for n in args.scenarios.split(",") if n.strip()]:
        if name not in SCENARIOS:
            print("ERROR: unknown scenario '%s' (choose from %s)" % (name, ", ".join(SCENARIOS)), file=sys.stderr)
            return 2
        print("scenario %s ..." % name)
        SCENARIOS[name](bench)
    print("results: %s" % os.path.join(args.out, args.tag + ".jsonl"))
    return 0


# ----------------------------------------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------------------------------------
def fmt(v, unit="", digits=0):
    if v is None:
        return "-"
    if isinstance(v, float):
        return ("%." + str(digits) + "f%s") % (v, unit)
    return "%s%s" % (v, unit)


def ms(v, digits=0):
    return "-" if v is None or v == "-" else fmt(v, " ms", digits)


def cfg_label(key):
    return "--slots %s, %s" % (key[0], "`--cache-ram`" if key[1] else "no cache")


def extra_gap(event, control, n_slots):
    """Largest inter-token gap the holders saw during an event, minus the control's (same run)."""
    if (n_slots or 0) <= 1:
        return "-"
    base = max([g["itl_max_ms"] or 0 for g in (control or {}).get("holder_gaps") or [{"itl_max_ms": 0}]])
    top = max([g["itl_max_ms"] or 0 for g in (event or {}).get("holder_gaps") or [{"itl_max_ms": 0}]])
    return "0" if abs(top - base) < 0.5 else fmt(top - base)


def cmd_report(args):
    records = []
    files = sorted(glob.glob(os.path.join(args.dir, "*.jsonl")))
    for path in files:
        for line in open(path):
            if line.strip():
                records.append(json.loads(line))
    configs = {}   # (slots, cache) -> records + server description
    for r in records:
        s = r.get("server") or {}
        key = (s.get("max_slots"), bool(s.get("cache")))
        c = configs.setdefault(key, {"records": [], "server": s})
        c["records"].append(r)
    order = sorted(configs, key=lambda k: (k[0] or 0, k[1]))
    summ = {}
    for key, c in configs.items():
        for r in c["records"]:
            if r.get("kind") == "summary" and r["scenario"] != "scale":
                summ[(key, r["scenario"])] = r
    lines = []
    w = lines.append

    def table(headers, rows):
        w("| " + " | ".join(headers) + " |")
        w("|" + "|".join("---" for _ in headers) + "|")
        for row in rows:
            w("| " + " | ".join(str(c) for c in row) + " |")
        w("")

    w("# Host-RAM prompt cache (`--cache-ram`) benchmark")
    w("")
    w("Generated by `scripts/cache_ram_bench.py report` from %d result files. Every request uses `temperature=0`. "
      "`prompt_ms` is the server-reported prompt phase (restore + prefill); TTFT is client wall-clock to the first "
      "streamed token." % len(files))
    w("")
    w("## Environment")
    w("")
    table(["config", "nib", "GPU", "KV", "sparse pages", "MTP", "vision", "VRAM", "cache budget"],
          [[cfg_label(k), s.get("version"), s.get("gpu_name"), s.get("kv_type"), s.get("sparse_pages"), s.get("mtp"),
            s.get("vision"), fmt(s.get("vram_gib"), "", 2), fmt(s.get("budget_mib"), " MiB") if k[1] else "-"]
           for k in order for s in [configs[k]["server"]]])
    w("Hardware and toolchain: see `environment.txt` next to `raw/`.")
    w("")
    rows = [[cfg_label(k), "ok" if s["text_ok"] else "EMPTY", "yes" if s["stream_equals_text"] else "NO",
             "`%s`" % s.get("tool_name"), "ok" if s.get("tool_result_mentions_weather") else "-",
             "`%s`" % s.get("multimodal_answer"), "%s, MTP %s" % (s.get("concurrent_statuses") or "-", s.get("concurrent_mtp") or "-"),
             s.get("non_200") or "none"]
            for k in order for s in [summ.get((k, "basic"))] if s]
    if rows:
        w("## Functional checks (`basic`)")
        w("")
        table(["config", "text", "stream == non-stream", "tool call", "tool result", "image color", "concurrent", "non-200"], rows)
    rows = []
    for k in order:
        by_n = {}
        for r in configs[k]["records"]:
            if r.get("kind") == "summary" and r["scenario"] == "scale":
                by_n.setdefault(r["n_streams"], []).append(r)
        for n in sorted(by_n):
            rs = by_n[n]
            rows.append([k[0], "on" if k[1] else "off", n,
                         "%s (client) / %s (server)" % (fmt(mean([x["per_stream_tps_client"] for x in rs]), "", 1),
                                                        fmt(mean([x["per_stream_tps_server"] for x in rs]), "", 1)),
                         fmt(mean([x["aggregate_tps"] for x in rs]), "", 1), fmt(mean([x["itl_p50_ms"] for x in rs]), "", 1),
                         fmt(mean([x["itl_max_ms"] for x in rs])),
                         fmt(1000 * (mean([x["ttft_s_mean"] for x in rs]) or 0)), fmt(1000 * (mean([x["ttft_s_max"] for x in rs]) or 0)),
                         ",".join(sorted({str(m) for x in rs for m in (x.get("mtp") or [])}))])
    if rows:
        w("## Decode throughput vs concurrency (`scale`)")
        w("")
        w("Short prompts, long generations, no cache activity; the `--slots` setting only bounds how many streams run at once.")
        w("")
        table(["--slots", "cache", "streams", "tok/s per stream", "aggregate tok/s", "inter-token p50 (ms)",
               "inter-token max (ms)", "TTFT mean (ms)", "TTFT max (ms)", "MTP"], rows)
    rows = [[k[0], fmt(s.get("tokens")), fmt(s.get("cold_prompt_ms")), fmt(s.get("vram_prompt_ms")), fmt(s.get("vram_cached")),
             "**%s**" % fmt(s.get("evicted_prompt_ms")), fmt(s.get("evicted_cached")), s.get("evicted_mtp"),
             "yes" if s.get("correct") else "NO"]
            for k in order for s in [summ.get((k, "evict"))] if s]
    if rows:
        w("## One evicted conversation, next turn (`evict`)")
        w("")
        table(["--slots", "context tokens", "turn 1 (cold)", "turn 2 in VRAM", "tok cached", "turn 2 after eviction",
               "tok restored", "MTP on restored turn", "answer from context"],
              [[r[0], r[1], ms(r[2]), ms(r[3]), r[4], r[5] + " ms" if r[5] != "-" else "-", r[6], r[7], r[8]] for r in rows])
    for scen, title in (("multi", "Conversations x 2 turns, all turn 1 first, then all turn 2"),
                        ("multi-long", "Long contexts: conversations x 2 turns")):
        rows = [[k[0], "on" if k[1] else "off", s.get("n_conv"), fmt(s.get("tokens")), fmt(s.get("vram_ref_prompt_ms")),
                 fmt(s.get("vram_ref_cached")), "**%s**" % fmt(s.get("turn2_prompt_ms")),
                 fmt(1000 * (s.get("turn2_ttft_s_mean") or 0)), fmt(1000 * (s.get("turn2_ttft_s_max") or 0)),
                 fmt(s.get("turn2_cached_tokens")), "%s/%s" % (s.get("turn2_correct"), s.get("n_conv")),
                 "/".join(str(m) for m in (s.get("turn2_mtp") or [])) or "-"]
                for k in order for s in [summ.get((k, scen))] if s]
        if rows:
            w("## %s (`%s`)" % (title, scen))
            w("")
            table(["--slots", "cache", "conversations", "context tokens", "turn 2 in VRAM", "tok cached", "turn 2 after eviction",
                   "TTFT mean (ms)", "TTFT max (ms)", "tok restored", "answers from context", "MTP on restored turns"],
                  [[r[0], r[1], r[2], r[3], ms(r[4]), r[5], r[6] + " ms" if r[6] != "-" else "-", ms(r[7]), ms(r[8]), r[9], r[10],
                    r[11]] for r in rows])
            rows = [[k[0], s["host_cache"].get("offloads"), s["host_cache"].get("hits"), s["host_cache"].get("mtp_restores"),
                     s["host_cache"].get("incremental_offloads"), s["host_cache"].get("failures"),
                     fmt(s["host_cache"].get("offload_ms_avg"), "", 1),
                     fmt(s["host_cache"].get("restore_ms_avg"), "", 1), fmt(s["host_cache"].get("used_mib"), "", 0),
                     fmt(s["host_cache"].get("shadow_mib"), "", 0)]
                    for k in order for s in [summ.get((k, scen))] if s and k[1]]
            w("Host cache after the scenario:")
            w("")
            table(["--slots", "offloads", "restores", "of which keep MTP", "incremental offloads", "failures",
                   "offload ms (avg)", "restore ms (avg)", "host RAM", "shadows"], rows)
    rows = []
    for k in order:
        s = summ.get((k, "stress"))
        if s:
            for t in s["turns"]:
                rows.append([k[0], "on" if k[1] else "off", t["turn"], fmt(1000 * (t["ttft_s_mean"] or 0)),
                             fmt(1000 * (t["ttft_s_max"] or 0)), fmt(t["cached_tokens_mean"]),
                             "%s/%s" % (t["correct"], t["n"]), "%s/%s" % (t["identical"], t["n"]), ",".join(map(str, t["statuses"]))])
    if rows:
        w("## Concurrent rounds (`stress`)")
        w("")
        w("Turn *r* of every conversation is fired at once, with more conversations than slots: evictions and restores "
          "while the other slots decode. The reference is the same conversation run alone.")
        w("")
        table(["--slots", "cache", "turn", "TTFT mean (ms)", "TTFT max (ms)", "tok restored (mean)", "answers from context",
               "identical to reference", "status"], rows)
    rows = [[k[0], "on" if k[1] else "off", fmt(s["same_slot"].get("cached_tokens")), fmt(s["same_slot"].get("prompt_ms")),
             o.get("slot") if o else "-", fmt(o.get("cached_tokens")) if o else "-", fmt(o.get("prompt_ms")) if o else "-",
             o.get("mtp_used") if o else "-", s["host_cache"].get("checkpoint_rewinds"), s["host_cache"].get("prompt_end_hits")]
            for k in order for s in [summ.get((k, "reason"))] if s for o in [s.get("other_slot") or {}]]
    if rows:
        w("## Turn that drops the previous reasoning (`reason`)")
        w("")
        w("The assistant message is sent back without its `reasoning_content`, as most chat clients do. "
          "`other slot` keeps slot 0 busy with another request first, so the conversation lands on another slot "
          "(needs more than one slot; `-` otherwise).")
        w("")
        table(["--slots", "cache", "same slot: tok cached", "prompt_ms", "other slot: slot", "tok cached", "prompt_ms",
               "MTP", "checkpoint rewinds", "prompt-end hits"],
              [[r[0], r[1], r[2], ms(r[3]), r[4], r[5], ms(r[6]), r[7], r[8], r[9]] for r in rows])
    for scen, title in (("stall", "Decode-time cost (`stall`)"), ("stall-long", "Decode-time cost, long contexts (`stall-long`)")):
        rows = [[k[0], "on" if k[1] else "off", fmt(s.get("tokens")), "/".join(fmt(x) for x in s.get("holder_prompt_ms") or []),
                 fmt(s.get("evict", {}).get("wall_ms")), fmt(s.get("evict", {}).get("prompt_ms")),
                 extra_gap(s.get("evict"), s.get("control"), s.get("slots")),
                 fmt(s.get("restore", {}).get("wall_ms")), fmt(s.get("restore", {}).get("prompt_ms")),
                 fmt(s.get("restore", {}).get("cached_tokens")), extra_gap(s.get("restore"), s.get("control"), s.get("slots"))]
                for k in order for s in [summ.get((k, scen))] if s]
        if rows:
            w("## %s" % title)
            w("")
            w("Long generations stream on the other slots while three requests arrive in turn: one that evicts a "
              "conversation, one that evicts nothing (control) and the evicted conversation's next turn. *Extra gap* is "
              "the largest inter-token gap the streaming slots saw during the request minus the control's.")
            w("")
            table(["--slots", "cache", "context", "streams' own prompt phase (ms)", "evict: request", "evict: prompt phase",
                   "evict: extra gap", "restore: request", "restore: prompt phase", "tok restored", "restore: extra gap"],
                  [[r[0], r[1], r[2], r[3], ms(r[4]), ms(r[5]), r[6] + " ms" if r[6] != "-" else "-",
                    ms(r[7]), ms(r[8]), r[9], r[10] + " ms" if r[10] != "-" else "-"] for r in rows])
    rows = [[k[0], "on" if k[1] else "off", fmt(s.get("tokens")), s.get("image_answer"), fmt(s.get("vram_prompt_ms")),
             "**%s**" % fmt(s.get("evicted_prompt_ms")), fmt(s.get("evicted_cached")), "yes" if s.get("correct") else "NO"]
            for k in order for s in [summ.get((k, "mm"))] if s]
    if rows:
        w("## Multimodal conversation evicted and restored (`mm`)")
        w("")
        table(["--slots", "cache", "prompt tokens", "image answer", "turn 2 in VRAM", "turn 2 after eviction", "tok restored",
               "answer from context"],
              [[r[0], r[1], r[2], "`%s`" % r[3], ms(r[4]), r[5] + " ms" if r[5] != "-" else "-", r[6], r[7]] for r in rows])
    rows = [[k[0], "on" if k[1] else "off", "%s -> %s" % (s.get("entries_before"), s.get("entries_after")),
             "%s -> %s MiB" % (fmt(s.get("used_mib_before"), "", 1), fmt(s.get("used_mib_after"), "", 1))]
            for k in order for s in [summ.get((k, "reset"))] if s]
    if rows:
        w("## `POST /api/reset-kv` (`reset`)")
        w("")
        table(["--slots", "cache", "host cache entries", "host cache used"], rows)
    logs = sorted(glob.glob(os.path.join(args.dir, "selftest-*.txt")) + glob.glob(os.path.join(args.dir, "selftest-*.log")))
    if logs:
        rows = []
        for path in logs:
            gate, timing, exit_code, parity = [], [], "-", "-"
            for line in open(path, errors="replace"):
                if "[SELFTEST] Slot snapshot" in line:
                    gate.append(line)
                elif "[selftest] slot snapshot:" in line and "MiB" in line:
                    timing.append(line.split("slot snapshot:")[1].strip())
                elif "Prefill vs Decode" in line:
                    parity = (line.split("|")[-1] or "").strip()
                elif line.startswith("exit="):
                    exit_code = line.strip()[5:]
            n_pass = sum(1 for g in gate if "-> PASS" in g)
            n_exact = sum(1 for g in gate if "bit-exact" in g)
            rows.append([os.path.basename(path), "exit %s" % exit_code, parity,
                         "%d/%d PASS" % (n_pass, len(gate)) if gate else "no gate lines",
                         "%d/%d" % (n_exact, len(gate)),
                         "<br>".join(t[:170] for t in timing) or "-"])
        w("## Engine-level selftest (`nib selftest -m <model> --mtp <drafter> --slots N`)")
        w("")
        w("`exit` is the process exit status (0 = every gate passed); `prefill vs decode` is that gate's cosine similarity.")
        w("")
        table(["log", "exit", "prefill vs decode", "slot snapshot gate", "bit-exact", "transfer timings"], rows)
    text = "\n".join(lines) + "\n"
    if args.markdown:
        with open(args.markdown, "w") as f:
            f.write(text)
        print("report written to %s (%d lines)" % (args.markdown, len(lines)))
    else:
        sys.stdout.write(text)
    return 0


def cmd_health(args):
    deadline = time.time() + (args.wait or 0)
    while True:
        h = get_health(args.host, args.port)
        if h:
            print(json.dumps(h))
            return 0
        if time.time() >= deadline:
            print("ERROR: no /health answer on %s:%d" % (args.host, args.port), file=sys.stderr)
            return 1
        time.sleep(1.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd")
    r = sub.add_parser("run", help="run the scenarios against a running server")
    r.add_argument("--host", default="127.0.0.1")
    r.add_argument("--port", type=int, default=18444)
    r.add_argument("--model", default=os.environ.get("NIB_MODEL", "inkling-2-mini"))
    r.add_argument("--out", required=True, help="directory for <tag>.jsonl")
    r.add_argument("--tag", required=True, help="name of this server configuration, e.g. slots4-cacheon")
    r.add_argument("--scenarios", default="basic,scale,evict,multi,reason,stress,stall,mm,reset")
    r.add_argument("--doc-tokens", type=int, default=6000)
    r.add_argument("--long-doc-tokens", type=int, default=0, help="also run `multi` and `stall` with this context length")
    r.add_argument("--n-conv", type=int, default=8)
    r.add_argument("--gen-tokens", type=int, default=256, help="tokens generated per stream in `scale`")
    r.add_argument("--repeat", type=int, default=1, help="repetitions of each `scale` stream count")
    r.add_argument("--max-streams", type=int, default=4, help="largest stream count in `scale`")
    p = sub.add_parser("report", help="Markdown report from every .jsonl in DIR")
    p.add_argument("dir")
    p.add_argument("--markdown", help="also write the report to this file")
    h = sub.add_parser("health", help="print /health, optionally waiting for the server")
    h.add_argument("--host", default="127.0.0.1")
    h.add_argument("--port", type=int, default=18444)
    h.add_argument("--wait", type=int, default=0, help="seconds to wait for the server to answer")
    args = ap.parse_args()
    if args.cmd == "run":
        return cmd_run(args)
    if args.cmd == "report":
        return cmd_report(args)
    if args.cmd == "health":
        return cmd_health(args)
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
