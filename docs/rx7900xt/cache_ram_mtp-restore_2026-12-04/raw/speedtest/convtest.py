"""Round-robin multi-conversation test: N conversations of ~T tokens, R rounds, each turn appends
the assistant reply + a short user message (so turn k+1 extends turn k's prompt exactly)."""
import json, sys, time, urllib.request
import os; THINK = os.environ.get("THINK") == "1"
url, n, chars, rounds = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
src = open(sys.argv[5]).read(); OFF = int(sys.argv[6]) if len(sys.argv) > 6 else 0
convs = []
for i in range(n):
    off = (i * 97_000 + OFF) % max(1, len(src) - chars)
    convs.append([{"role": "user", "content": f"Documento {i}:\n{src[off:off+chars]}\n\n" + os.environ.get("ASK", "Resume en una frase.")}])
for r in range(rounds):
    for i, msgs in enumerate(convs):
        body = {"model": "x", "max_tokens": int(os.environ.get("MAXTOK", "200")), "temperature": 0, "messages": msgs,
                "chat_template_kwargs": {"enable_thinking": THINK}}
        t = time.time()
        req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
        d = json.load(urllib.request.urlopen(req, timeout=900))
        dt = time.time() - t
        msg = d["choices"][0]["message"]["content"] or ""
        print(f"round {r} conv {i}: {dt:6.1f} s  prompt={d['usage']['prompt_tokens']}", flush=True)
        msgs += [{"role": "assistant", "content": msg}, {"role": "user", "content": f"Ronda {r+1}: " + os.environ.get("ASK2", "¿y otra frase?")}]
