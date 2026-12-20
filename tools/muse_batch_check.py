# SPDX-License-Identifier: Apache-2.0
"""Loopback HTTP parity checks and repeated throughput probes for the Muse EXL3 server."""
import argparse
import concurrent.futures
import hashlib
import json
import statistics
import threading
import time
import urllib.request
from pathlib import Path

BASE = "http://127.0.0.1:18189"
MODEL = "Muse-Glimmer-1.5-30B"
PROMPTS = [
    "Implement a streaming CSV parser in Python with escaped quotes, multiline fields and chunked input. Show tests including boundary cases.",
    "Implement a concurrent TTL cache in Rust using only std. Include full code, invariants and integration tests.",
    "Write a complete React TypeScript hook for an async autocomplete with debouncing, cancellation, stale response prevention and tests.",
    "Design a database migration for PostgreSQL adding a unique username to a very large online table without downtime. Provide SQL, rollback and checks.",
]


def request(data, path="/v1/chat/completions"):
    req = urllib.request.Request(BASE + path, json.dumps(data).encode(), {"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=1800)


def payload(i, text, n, greedy=False):
    return dict(model=MODEL, messages=[dict(role="user", content=text)], seed=90+i,
                reasoning_effort="off", temperature=0 if greedy else 1, top_k=64,
                top_p=.95, max_tokens=n)


def generate(body, barrier):
    barrier.wait(timeout=10)
    start = time.monotonic()
    with request(body) as r:
        j = json.load(r)
    end = time.monotonic()
    content = j["choices"][0]["message"]["content"] or ""
    return dict(start=start, end=end, usage=j["usage"], timings=j["timings"],
                sha=hashlib.sha256(content.encode()).hexdigest())


def wave(cases):
    barrier = threading.Barrier(len(cases))
    with concurrent.futures.ThreadPoolExecutor(len(cases)) as pool:
        rows = list(pool.map(lambda x: generate(x, barrier), cases))
    elapsed = max(x["end"] for x in rows) - min(x["start"] for x in rows)
    total = sum(x["usage"]["completion_tokens"] for x in rows)
    return dict(seconds=elapsed, tokens=total, tps=total/elapsed, rows=rows)


def check_equal(ref, current):
    def signature(rows):
        return [(x["sha"], x["usage"]["completion_tokens"]) for x in rows]
    if signature(ref) != signature(current):
        raise AssertionError(f"Different outputs: {signature(ref)} vs {signature(current)}")


def boundaries():
    # Cross the local window, the assistant ring, and the 4096+2048 target ring.
    return [payload(i, "//" + " x"*n + "\n" + PROMPTS[i], 100+i*9, True)
            for i, n in enumerate((1850, 1910, 5960, 8030))]


def disconnect():
    body = payload(0, PROMPTS[0], 1024, True)
    body["stream"] = True
    with request(body) as stream:
        if not stream.readline().startswith(b"data:"):
            raise AssertionError("missing SSE event")
    # A new client must make progress while the disconnected request is reclaimed.
    return wave([payload(i, p, 35+i, True) for i, p in enumerate(PROMPTS)])


def vision_cases():
    """Generate small deterministic PNGs without bringing in image dependencies."""
    import base64
    import struct
    import zlib

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    def png(color):
        header = struct.pack(">IIBBBBB", 448, 448, 8, 2, 0, 0, 0)
        data = (b"\x00" + bytes(color)*448)*448
        return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) +
                chunk(b"IDAT", zlib.compress(data)) + chunk(b"IEND", b""))

    def case(images, pad=0):
        parts = []
        if pad:
            parts.append(dict(type="text", text="//" + " x"*pad + "\n"))
        for raw in images:
            url = "data:image/png;base64," + base64.b64encode(raw).decode()
            parts.append(dict(type="image_url", image_url=dict(url=url)))
        parts.append(dict(type="text", text="Name each image color in order. Only list colors."))
        return payload(0, parts, 24, True)

    red, blue = png((255, 0, 0)), png((0, 0, 255))
    return ([case([red]), case([blue, red]), case([blue], 1800), case([red], 3850),
             payload(1, PROMPTS[1], 48, True)], case([red[:50]]))


def check_vision(save):
    from urllib.error import HTTPError
    cases, corrupt = vision_cases()
    refs = [wave([case])["rows"][0] for case in cases]
    if refs[0]["sha"] == refs[2]["sha"]:
        raise AssertionError("different colors produced identical output")
    for invalid in (corrupt, dict(cases[0], thinking_token_budget=32)):
        for streaming in (False, True):
            try:
                with request(dict(invalid, stream=streaming)):
                    raise AssertionError("corrupt PNG or unsupported thinking budget accepted")
            except HTTPError as err:
                if err.code != 400:
                    raise
    actual = wave(cases[:3] + cases[4:])
    save("vision", dict(refs=refs, **actual))
    check_equal(refs[:3] + refs[4:], actual["rows"])
    reverse = wave(cases[3::-1])
    save("vision-reuse", reverse)
    check_equal(refs[3::-1], reverse["rows"])
    print("vision matched, including mixed text, slot reuse and damaged PNG isolation", flush=True)


def run(directory, repeats, widths, parity, adaptive=False, vision=False):
    directory.mkdir(parents=True, exist_ok=True)

    def save(name, value):
        (directory/(name+".json")).write_text(json.dumps(value, indent=2))

    wave([payload(0, PROMPTS[0], 32)])
    if vision:
        check_vision(save)
    if parity:
        from urllib.error import HTTPError
        for invalid in (dict(top_k=65), dict(presence_penalty=0.1), dict(logprobs=True),
                        dict(repetition_guard=True), dict(max_generation_seconds=0.25)):
            for stream in (False, True):
                try:
                    with request({**payload(0, PROMPTS[0], 4), **invalid, "stream": stream}):
                        raise AssertionError(f"server accepted unsupported sampling {invalid}")
                except HTTPError as err:
                    if err.code != 400:
                        raise
        # Explicitly disabling the guards must keep the normal request path.
        with request({**payload(0, PROMPTS[0], 4), "repetition_guard": False,
                      "max_generation_seconds": 0}) as response:
            if not json.load(response)["choices"]:
                raise AssertionError("disabled guards should be accepted")
        for label, cases in [
            ("ring", boundaries()),
            ("tails", [payload(i, p, n, True) for i, (p, n) in enumerate(zip(PROMPTS, (1, 2, 5, 33)))]),
            ("reuse", [payload(i, PROMPTS[i % 4], 35+i, True) for i in range(8)]),
        ]:
            refs = [wave([case])["rows"][0] for case in cases]
            actual = wave(cases)
            save(label, dict(refs=refs, **actual))
            if label == "reuse":
                disconnect_refs = refs[:4]
            check_equal(refs, actual["rows"])
            print(label, "matched", len(refs), flush=True)
        after = disconnect()
        save("disconnect", after)
        check_equal(disconnect_refs, after["rows"])
    for rep in range(repeats):
        for c in (widths if rep % 2 == 0 else widths[::-1]):
            cases = [payload(i, PROMPTS[i], 384) for i in range(c)]
            result = wave(cases)
            save(f"coding-{c}-{rep}", result)
            print("coding", c, rep, round(result["tps"], 2), flush=True)
            if not adaptive and rep:
                prior = json.loads((directory/f"coding-{c}-0.json").read_text())
                check_equal(prior["rows"], result["rows"])
    for c in widths:
        values = [json.loads((directory/f"coding-{c}-{rep}.json").read_text())["tps"]
                  for rep in range(repeats)]
        if values:
            print("median", c, round(statistics.median(values), 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--port", type=int, default=18189)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--widths", type=int, nargs="+", choices=range(1, 5), default=[1, 2, 3, 4])
    parser.add_argument("--parity", action="store_true")
    parser.add_argument("--adaptive", action="store_true")
    parser.add_argument("--vision", action="store_true", help="check batched vision on a vision-enabled server")
    a = parser.parse_args()
    BASE = f"http://127.0.0.1:{a.port}"
    run(a.output, a.repeats, a.widths, a.parity, a.adaptive, a.vision)
