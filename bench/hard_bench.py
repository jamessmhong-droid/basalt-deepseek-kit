#!/usr/bin/env python3
"""Deterministic high-difficulty benchmark (`hard_bench.py`) for comparing
quantized MoE `.basalt` packs on OpenAI-compatible local inference servers.

Uses `temperature=0` (greedy deterministic decoding) with `think=True` so sampling luck is eliminated,
testing 10 hard problems (4 AIME-level exact math + 5 algorithmic/systems Python problems + 1 multi-constraint logic puzzle).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

MATH_PROBLEMS = [
    (
        "math:octahedron_trap",
        "A bug starts at vertex A of a regular octahedron (6 vertices total; each vertex has degree 4, and vertex F is directly opposite A). "
        "One specific neighbor B of A is a trap. At each step, the bug moves uniformly at random to one of the 4 vertices adjacent to its current vertex. "
        "If the probability that the bug reaches F before ever visiting B is written as an irreducible fraction p/q, find p + q. "
        "Put ONLY the final integer inside \\boxed{}.",
        "7",
    ),
    (
        "math:derange_no_2cycle",
        "How many permutations of (1, 2, 3, 4, 5, 6, 7, 8) have EXACTLY 2 fixed points and ZERO cycles of length 2? "
        "Put ONLY the final integer inside \\boxed{}.",
        "4480",
    ),
    (
        "math:crt_4mod",
        "Find the smallest positive integer n such that n ≡ 2 (mod 7), n ≡ 5 (mod 11), n ≡ 9 (mod 13), and n ≡ 14 (mod 17). "
        "Put ONLY the final integer inside \\boxed{}.",
        "7562",
    ),
    (
        "math:newton_p5",
        "Let r1, r2, r3, r4 be the four complex roots of x^4 - 3x^3 + 5x^2 - 7x + 2 = 0. "
        "Compute the exact value of r1^5 + r2^5 + r3^5 + r4^5. "
        "Put ONLY the final integer inside \\boxed{}.",
        "53",
    ),
]

CODE_PROBLEMS = [
    (
        "code:regex_engine",
        "Write a self-contained Python 3 function `full_match(s: str, p: str) -> bool` (without importing `re`) "
        "that returns True iff pattern `p` matches the ENTIRE string `s`. "
        "Supported metacharacters in `p`: `.` (any single char), `*` (0 or more of preceding atom), `+` (1 or more of preceding atom), "
        "`?` (0 or 1 of preceding atom), `|` (alternation, lowest precedence), and `(` `)` (nested grouping). "
        "All other characters match literally. Output ONLY one ```python code block.",
        """
assert full_match("aa", "a*") is True
assert full_match("ab", ".*") is True
assert full_match("aab", "c*a*b") is True
assert full_match("mississippi", "mis*is*ip*.") is True
assert full_match("mississippi", "mis*is*p*.") is False
assert full_match("abbbbc", "a(b+|c)+") is True
assert full_match("ac", "a(b+|c)+") is True
assert full_match("a", "a(b+|c)+") is False
assert full_match("catdogcat", "(cat|dog)+") is True
assert full_match("catdogfox", "(cat|dog)+") is False
assert full_match("", "(a|b)*") is True
assert full_match("ab", "((a|b)+c?)+") is True
assert full_match("abcac", "((a|b)+c?)+") is True
assert full_match("cc", "((a|b)+c?)+") is False
""",
    ),
    (
        "code:min_cost_flow",
        "Write a self-contained Python 3 function `min_cost_flow(n: int, edges: list[tuple[int,int,int,int]], s: int, t: int, k: int) -> tuple[int, int]` "
        "where vertices are `0..n-1` and each tuple in `edges` is `(u, v, cap, cost)` for a directed edge (parallel edges and negative costs allowed; no negative-cost cycles initially). "
        "Send as much flow as possible up to `k` units from `s` to `t`, and return `(sent_flow, min_total_cost)`. Output ONLY one ```python code block.",
        """
edges = [(0,1,3,2),(0,2,2,5),(1,2,2,-2),(1,3,2,4),(2,3,4,1)]
assert min_cost_flow(4, edges, 0, 3, 4) == (4, 14)
assert min_cost_flow(4, edges, 0, 3, 10) == (5, 20)
assert min_cost_flow(3, [(0,1,5,3),(1,2,2,-1),(0,1,2,1)], 0, 2, 2) == (2, 0)
assert min_cost_flow(3, [(0,1,5,3)], 0, 2, 3) == (0, 0)
""",
    ),
    (
        "code:eval_rational",
        "Write a self-contained Python 3 function `eval_rat(expr: str) -> str` that evaluates an exact rational arithmetic expression "
        "and returns it as `'num/den'` in lowest terms with `den > 0` (e.g. `'6/1'`, `'-3/4'`, `'0/1'`), or `'DIV0'` if any division by zero (or `0 ^ negative`) occurs. "
        "Supported operators: `+`, `-` (binary and unary prefix, e.g. `-2^2` means `-(2^2) = -4`, `2^-3` means `2^(-3) = 1/8`), `*`, `/`, "
        "`^` (exponentiation, RIGHT-associative, higher precedence than unary `-`, exponent is always an integer after evaluation; raise ValueError if exponent is non-integer), and parentheses `(` `)`. "
        "Output ONLY one ```python code block.",
        """
assert eval_rat("2 ^ 3 ^ 2") == "512/1"
assert eval_rat("-2 ^ 2") == "-4/1"
assert eval_rat("(-2) ^ 2") == "4/1"
assert eval_rat("2 ^ -3") == "1/8"
assert eval_rat("(1/2 - 1/3) ^ -2") == "36/1"
assert eval_rat("3 / (1/2 - 2/4)") == "DIV0"
assert eval_rat("0 ^ -1") == "DIV0"
assert eval_rat("0 ^ 0") == "1/1"
assert eval_rat("--3 * -2 + 1/3") == "-17/3"
""",
    ),
    (
        "code:rect_union_fast",
        "Write a self-contained Python 3 function `rect_union_area(rects: list[tuple[int,int,int,int]]) -> int` "
        "that computes the exact area of the union of axis-aligned rectangles `(x1, y1, x2, y2)` with `0 <= x1 < x2 <= 10**9`, `0 <= y1 < y2 <= 10**9`, "
        "and `len(rects)` up to `2500` in O(N log N) time using sweep-line + segment tree. Output ONLY one ```python code block.",
        """
assert rect_union_area([(0,0,2,2),(1,1,3,3)]) == 7
assert rect_union_area([]) == 0
assert rect_union_area([(0,0,10**9,10**9),(0,0,10**9,10**9)]) == 10**18
big = [(i*3, i*5, i*3 + 100, i*5 + 100) for i in range(1500)]
t0 = __import__('time').time()
ans = rect_union_area(big)
assert __import__('time').time() - t0 < 2.5
assert ans == 10000 + 1499 * (10000 - 97 * 95)
""",
    ),
    (
        "code:scc_max_collect",
        "Write a self-contained Python 3 function `max_walk_sum(n: int, weights: list[int], edges: list[tuple[int,int]]) -> int` "
        "for a directed graph on vertices `0..n-1` where `weights[v] >= 0` is collected AT MOST ONCE even if vertex `v` is visited multiple times along a directed walk. "
        "You may start at ANY vertex and end at ANY vertex (for `n == 0` return `0`). Support `n` up to `50000` (avoid recursion limit errors). "
        "Output ONLY one ```python code block.",
        """
assert max_walk_sum(4, [10, 20, 30, 40], [(0,1),(1,0),(1,2),(3,2)]) == 70
assert max_walk_sum(4, [10, 20, 30, 100], [(0,1),(1,0),(1,2),(3,2)]) == 130
assert max_walk_sum(5, [5, 5, 5, 5, 5], [(0,1),(1,2),(2,3),(3,4),(4,0)]) == 25
n = 20000
assert max_walk_sum(n, [1]*n, [(i, i+1) for i in range(n-1)]) == n
""",
    ),
]

KO_LOGIC_PROBLEM = (
    "ko:logic_schedule",
    "월요일부터 금요일까지 하루에 한 명씩 김, 이, 박, 최, 정 5명이 당직을 선다. 다음 5가지 조건을 모두 만족하는 유일한 배정을 찾아 JSON 객체로만 출력하라 "
    "(키: `\"월\"`, `\"화\"`, `\"수\"`, `\"목\"`, `\"금\"`, 값: 성씨 1글자).\n"
    "1. 박은 월요일도 화요일도 금요일도 아니다.\n"
    "2. 김은 최보다 정확히 이틀 뒤에 당직을 선다.\n"
    "3. 정은 박보다 정확히 이틀 뒤에 당직을 선다.\n"
    "4. 이는 정보다 앞선 요일에 당직을 선다.\n"
    "5. 최는 월요일이 아니다.\n"
    "오직 JSON 한 줄만 출력하라.",
    {"월": "이", "화": "최", "수": "박", "목": "김", "금": "정"},
)


def extract_code(txt: str) -> str:
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", txt, flags=re.S)
    return blocks[-1].strip() if blocks else txt.strip()


def extract_boxed(txt: str) -> str:
    boxes = re.findall(r"\\boxed\{([^{}]+)\}", txt)
    if boxes:
        return re.sub(r"[,\s]", "", boxes[-1])
    nums = re.findall(r"-?\d+", txt)
    return nums[-1] if nums else ""


def call_chat(host: str, port: int, model: str, prompt: str, max_tokens: int = 12288) -> tuple[str, str, int, float]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "seed": 42,
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(
        f"http://{host}:{port}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=600) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.time() - t0
    msg = data["choices"][0]["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    toks = (data.get("usage") or {}).get("completion_tokens") or 0
    return content, reasoning, toks, dt


def run_suite(port: int, label: str, host: str = "127.0.0.1", model: str = "deepseek") -> dict:
    passed = 0
    total = 0
    tot_s = 0.0
    tot_tok = 0
    details = []

    for pid, prompt, expected in MATH_PROBLEMS:
        total += 1
        content, _, toks, dt = call_chat(host, port, model, prompt)
        got = extract_boxed(content)
        ok = got == expected
        passed += int(ok)
        tot_s += dt
        tot_tok += toks
        print(f"[{label}] {pid:24s} {'PASS' if ok else 'FAIL'} ({dt:5.1f}s, {toks:5d} tok) got={got!r} exp={expected!r}", flush=True)
        details.append({"id": pid, "ok": ok, "seconds": round(dt, 2), "tokens": toks, "got": got})

    for pid, prompt, test_code in CODE_PROBLEMS:
        total += 1
        content, _, toks, dt = call_chat(host, port, model, prompt)
        code = extract_code(content)
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(code + "\n\n" + test_code + "\n")
            tf_path = tf.name
        r = subprocess.run([sys.executable, tf_path], capture_output=True, text=True, timeout=15)
        Path(tf_path).unlink(missing_ok=True)
        ok = r.returncode == 0
        passed += int(ok)
        tot_s += dt
        tot_tok += toks
        err_tail = "" if ok else (r.stderr.strip().splitlines()[-1] if r.stderr.strip() else "exit!=0")
        print(f"[{label}] {pid:24s} {'PASS' if ok else 'FAIL'} ({dt:5.1f}s, {toks:5d} tok) {err_tail}", flush=True)
        details.append({"id": pid, "ok": ok, "seconds": round(dt, 2), "tokens": toks, "err": err_tail})

    pid, prompt, exp_obj = KO_LOGIC_PROBLEM
    total += 1
    content, _, toks, dt = call_chat(host, port, model, prompt)
    ok = False
    got_obj = None
    m = re.search(r"\{[^{}]+\}", content)
    if m:
        try:
            got_obj = json.loads(m.group(0))
            ok = got_obj == exp_obj
        except Exception:
            ok = False
    passed += int(ok)
    tot_s += dt
    tot_tok += toks
    print(f"[{label}] {pid:24s} {'PASS' if ok else 'FAIL'} ({dt:5.1f}s, {toks:5d} tok) got={got_obj}", flush=True)
    details.append({"id": pid, "ok": ok, "seconds": round(dt, 2), "tokens": toks, "got": got_obj})

    summary = {
        "label": label,
        "passed": passed,
        "total": total,
        "seconds": round(tot_s, 1),
        "tokens": tot_tok,
        "eff_tok_s": round(tot_tok / max(tot_s, 0.1), 2),
        "details": details,
    }
    print("HARD_RESULT " + json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8093)
    ap.add_argument("--model", default="deepseek")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    res = run_suite(args.port, args.label, host=args.host, model=args.model)
    if args.out:
        args.out.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
