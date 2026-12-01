"""Plumbing for aria_replication.ipynb: running code, calling local models, saving runs, statistics, plot style.

Nothing here is part of the ARIA idea itself. The controller, the agent loop and the experiments live in the notebook.
"""
import hashlib, json, math, os, re, subprocess, sys, tempfile, threading, urllib.request, random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parent
DATA, RUNS, RES = ROOT / "data", ROOT / "runs", ROOT / "results"
for _d in (DATA, RUNS, RES):
    _d.mkdir(exist_ok=True)

RUN_LLM = os.environ.get("ARIA_RUN_LLM") == "1"  # off → only replay saved runs, never call the models
OLLAMA = "http://localhost:11434"
PARAMS_B = {"qwen2.5-coder:1.5b": 1.54, "qwen2.5-coder:3b": 3.09, "qwen2.5-coder:14b": 14.7}  # billions of parameters


# ---------------------------------------------------------------- running model-written programs
# shortcut: subprocess + temp dir + timeout + empty env, no OS sandbox; fine for short stdin/stdout programs,
# use a container for anything bigger.
def run_program(code, stdin, timeout=4.0):
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "sol.py"
        p.write_text(code)
        try:
            r = subprocess.run([sys.executable, "-I", str(p)], input=stdin, capture_output=True, text=True,
                               errors="replace", timeout=timeout, cwd=d, env={"PATH": os.environ.get("PATH", "")})
            return r.returncode, r.stdout, r.stderr
        except subprocess.TimeoutExpired:
            return None, "", "TIMEOUT (4s)"


def run_tests(code, tests):
    """Run a program on (input, expected_output) pairs; output compared token by token."""
    out = []
    for inp, want in tests:
        rc, got, err = run_program(code, inp) if code else (1, "", "no program")
        out.append(dict(ok=(rc == 0 and got.split() == want.split()), want=want, got=got, err=err[-400:]))
    return out


def feedback(results):
    """Test results as the text the executor sees."""
    lines = []
    for i, r in enumerate(results, 1):
        if r["ok"]:
            lines.append(f"Example {i}: PASSED")
        else:
            why = r["err"].strip() or f"wrong answer\n  expected: {r['want'].strip()[:300]}\n  got: {r['got'].strip()[:300]}"
            lines.append(f"Example {i}: FAILED - {why}")
    return "\n".join(lines)


def extract_code(text):
    """The program in a reply: the last ```python block, else the last untagged block ('' if none).

    Fences are read line by line, so a closing fence is never mistaken for an opening one, and a trailing untagged
    block (e.g. sample input) cannot replace a tagged program. Unclosed blocks (cut-off replies) are ignored."""
    tagged, untagged, lang, body = [], [], None, []
    for line in text.splitlines():
        fence = re.match(r"\s*```\s*([\w+-]*)\s*$", line)
        if lang is None:
            if fence:
                lang, body = fence.group(1).lower(), []
        elif fence and not fence.group(1):
            if lang in ("python", "py", "python3"):
                tagged.append("\n".join(body))
            elif not lang:
                untagged.append("\n".join(body))
            lang = None
        else:
            body.append(line)
    blocks = tagged or untagged
    return blocks[-1].strip() if blocks else ""


def norm(code):
    return re.sub(r"\s+", " ", code or "").strip()


# ---------------------------------------------------------------- local models (Ollama), compute metering
def load_jsonl(path):
    """Read a .jsonl file. A half-written last line (a run killed mid-write) is skipped with a warning, so runs can resume."""
    if not Path(path).exists():
        return []
    out = []
    for i, line in enumerate(open(path), 1):
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            print(f"WARNING: skipping unreadable line {i} of {Path(path).name} (interrupted write?)")
    return out


def _load_spent():
    return sum(r["cost"] for p in RUNS.glob("*.jsonl") for r in load_jsonl(p))


_spent, _lock = _load_spent(), threading.Lock()
WARNINGS = Counter()   # replies cut off at max_tokens, and prompts that (nearly) filled the context window


def compute_used():
    return _spent


def llm(model, system, messages, max_tokens=1024, num_ctx=8192):
    """One chat call to a local model. Returns (text, cost, info) with cost in TFLOP = 2 * params * tokens / 1e12.
    info records token counts and why generation stopped ('length' = cut off at max_tokens)."""
    global _spent
    if not RUN_LLM:
        raise RuntimeError("ARIA_RUN_LLM is off: not calling the local models")
    body = dict(model=model, stream=False, messages=[{"role": "system", "content": system}] + messages,
                options=dict(num_ctx=num_ctx, num_predict=max_tokens))
    req = urllib.request.Request(OLLAMA + "/api/chat", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        out = json.loads(r.read())
    tokens = out.get("prompt_eval_count", 0) + out.get("eval_count", 0)
    cost = 2 * PARAMS_B[model] * 1e9 * tokens / 1e12
    with _lock:
        _spent += cost
    info = dict(prompt_tokens=out.get("prompt_eval_count", 0), output_tokens=out.get("eval_count", 0),
                done_reason=out.get("done_reason"))
    with _lock:   # Ollama silently drops the oldest prompt text when the context is full; count both problems
        WARNINGS["length"] += info["done_reason"] == "length"
        WARNINGS["context"] += info["prompt_tokens"] >= 0.95 * num_ctx
    return out["message"]["content"], cost, info


# ---------------------------------------------------------------- tasks (APPS)
APPS_URL = "https://huggingface.co/datasets/codeparrot/apps/resolve/main/test.jsonl"


def load_apps(path=DATA / "apps_subset.json", per_level=200):
    """APPS stdin/stdout problems (interview + competition). Downloads a filtered subset once (streams the 1.3 GB file).
    First 2 tests are public (the agent sees them), the rest (up to 20) are hidden and decide success."""
    if not Path(path).exists():
        keep, counts = [], Counter()
        with urllib.request.urlopen(APPS_URL) as r:
            for line in r:
                row = json.loads(line)
                lvl = row["difficulty"]
                if lvl not in ("interview", "competition") or counts[lvl] >= per_level:
                    continue
                if row.get("starter_code") or len(row["question"]) > 6000 or not row["input_output"]:
                    continue
                io = json.loads(row["input_output"])
                if io.get("fn_name") or len(io.get("inputs", [])) < 3:
                    continue
                if sum(len(str(x)) for x in io["inputs"] + io["outputs"]) > 20000:
                    continue
                if not all(isinstance(x, str) for x in io["inputs"] + io["outputs"]):
                    continue
                keep.append({"id": row["id"], "difficulty": lvl, "question": row["question"],
                             "inputs": io["inputs"][:22], "outputs": io["outputs"][:22]})
                counts[lvl] += 1
                if all(counts[l] >= per_level for l in ("interview", "competition")):
                    break
        json.dump(keep, open(path, "w"))
    pool = json.load(open(path))
    for t in pool:
        t["public"] = list(zip(t["inputs"][:2], t["outputs"][:2]))
        t["hidden"] = list(zip(t["inputs"][2:], t["outputs"][2:]))
    return pool


# ---------------------------------------------------------------- saved, resumable runs
def task_rng(seed, name, task_id):
    """A reproducible random stream per (condition, task)."""
    return random.Random(int(hashlib.sha256(f"{seed}|{name}|{task_id}".encode()).hexdigest()[:12], 16))


def run_condition(name, tasks, run_one, workers=4, stamp=None):
    """Run run_one(task) on every task not yet in runs/<name>.jsonl (parallel, resumable). Returns records in task order.

    `stamp` (a dict of the settings that define this condition) is saved in every new record. Saved records whose stamp
    differs from the current one are still used, but a warning says so, since they may come from other settings."""
    path, lock = RUNS / f"{name}.jsonl", threading.Lock()
    done = {r["task"]: r for r in load_jsonl(path)}
    if stamp is not None:
        stale = sum(1 for r in done.values() if "stamp" in r and r["stamp"] != stamp)
        if stale:
            print(f"WARNING [{name}]: {stale} saved episodes were made with different settings than now ({stamp}); "
                  "move runs/ aside for a clean re-run")
    todo = [t for t in tasks if t["id"] not in done]
    if todo and not RUN_LLM:
        print(f"[{name}] {len(todo)} episodes not run yet (ARIA_RUN_LLM off): using the {len(done)} saved ones")
    elif todo:
        def one(t):
            r = run_one(t)
            if stamp is not None:
                r["stamp"] = stamp
            with lock:
                done[t["id"]] = r
                with open(path, "a") as f:
                    f.write(json.dumps(r) + "\n")
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(one, todo))
        print(f"[{name}] {len(todo)} new episodes; compute so far {_spent:.0f} TFLOP")
        if WARNINGS:
            print(f"WARNING: {WARNINGS['length']} replies hit the token limit and {WARNINGS['context']} prompts filled the "
                  f"context window so far (see 'turns' / 'advisor_call' in the records)")
    return [done[t["id"]] for t in tasks if t["id"] in done]


# ---------------------------------------------------------------- statistics
def match_p(K, Cs, B):
    """Random-control probability p with sum_i E[min(Bin(C_i, p), B)] = sum_i K_i (paper App. B.3, eq. 5)."""
    def expected(p):
        return sum(sum(min(k, B) * math.comb(c, k) * p**k * (1 - p)**(c - k) for k in range(c + 1)) for c in Cs)
    lo, hi = 0.0, 1.0
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if expected(mid) < sum(K) else (lo, mid)
    return round(lo, 3)


def paired_test(ra, rb, n_boot=5000, seed=1):
    """Task-by-task comparison of two conditions: mean success difference, bootstrap CI, discordant counts, sign-test p."""
    ya = {r["task"]: r["success"] for r in ra}
    yb = {r["task"]: r["success"] for r in rb}
    ids = sorted(set(ya) & set(yb))
    d = np.array([ya[i] - yb[i] for i in ids])
    rng = np.random.default_rng(seed)
    boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)]
    only_a, only_b = int((d == 1).sum()), int((d == -1).sum())
    n = only_a + only_b
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(only_a, only_b) + 1)) / 2**n) if n else 1.0
    return dict(diff=100 * d.mean(), lo=100 * np.percentile(boot, 2.5), hi=100 * np.percentile(boot, 97.5),
                only_a=only_a, only_b=only_b, p=p)


def metrics_table(results, order, n_boot=2000, seed=0):
    """Success, compute, consults, PGR, CostShare, ER (paper §4) on the tasks all conditions share, with bootstrap CIs."""
    import pandas as pd
    names = [k for k in order if results.get(k)]
    ids = sorted(set.intersection(*[{r["task"] for r in results[k]} for k in names]))
    col = lambda k, f: np.array([{r["task"]: r[f] for r in results[k]}[i] for i in ids])
    S = {k: col(k, "success") for k in names}
    C = {k: col(k, "cost") for k in names}
    N = {k: col(k, "n_consult") for k in names}

    def stats(idx):
        s = {k: S[k][idx].mean() for k in names}
        c = {k: C[k][idx].mean() for k in names}
        gap, cgap = s["Advisor-only"] - s["Executor-only"], c["Advisor-only"] - c["Executor-only"]
        pgr = {k: (s[k] - s["Executor-only"]) / gap if gap else np.nan for k in names}
        cs = {k: (c[k] - c["Executor-only"]) / cgap if cgap else np.nan for k in names}
        return s, c, pgr, cs

    s, c, pgr, cs = stats(np.arange(len(ids)))
    rng = np.random.default_rng(seed)
    boots = [stats(rng.integers(0, len(ids), len(ids))) for _ in range(n_boot)]
    ci = lambda f: (np.nanpercentile([f(b) for b in boots], 2.5), np.nanpercentile([f(b) for b in boots], 97.5))
    rows = []
    for k in names:
        lo, hi = ci(lambda b: b[0][k])
        elo, ehi = ci(lambda b: b[2][k] - b[3][k])
        rows.append({"condition": k, "success %": 100 * s[k], "success 95% CI": f"[{100*lo:.0f}, {100*hi:.0f}]",
                     "TFLOP/task": c[k], "consults/task": N[k].mean(), "PGR": pgr[k], "CostShare": cs[k],
                     "ER": pgr[k] - cs[k], "ER 95% CI": f"[{elo:.2f}, {ehi:.2f}]"})
    return pd.DataFrame(rows).set_index("condition")


# ---------------------------------------------------------------- plot style
# Categorical hues in fixed order (blue, orange, aqua, yellow, magenta, green); the two anchors in gray/ink.
C = dict(blue="#257de0", orange="#f47230", aqua="#00b894", yellow="#f2a600", magenta="#ee7fac",
         green="#008a17", gray="#8c8c8c", ink="#191919", ink2="#666666")
COND_COLOR = {"Executor-only": C["gray"], "Advisor-only": C["ink"], "Always": C["orange"],
              "Random": C["yellow"], "ARIA": C["blue"], "ARIA + uptake": C["aqua"],
              "ARIA B=1": C["magenta"], "ARIA B=2": C["green"]}
DIVERGING = LinearSegmentedColormap.from_list("bluered", ["#d64545", "#efefef", "#257de0"])
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "axes.edgecolor": "#bdbdbd", "axes.labelcolor": C["ink2"], "xtick.color": C["ink2"],
                     "ytick.color": C["ink2"], "font.size": 10, "legend.frameon": False})


def title(ax, text, size=11):
    ax.set_title(text, loc="left", fontsize=size, color=C["ink"])


def save(fig, name):
    fig.savefig(RES / f"{name}.png", bbox_inches="tight", dpi=160)


# ---------------------------------------------------------------- self-checks (run on import, take <1 s)
assert run_tests("print(int(input())*2)", [("3\n", "6\n")])[0]["ok"]
assert not run_tests("print(int(input())*2)", [("4\n", "9\n")])[0]["ok"]
assert extract_code("x\n```python\nprint(1)\n```\n```python\nprint(2)\n```") == "print(2)"
assert extract_code("```python\nprint(1)\n```\nSample:\n```\n3 3\n```") == "print(1)"   # sample data is not the program
assert extract_code("```bash\nls\n```\n```python\nprint(1)\n```") == "print(1)"          # other languages are skipped
assert extract_code("```\nprint(1)\n```") == "print(1)"                                     # untagged fallback
import io, contextlib
_f = RUNS / "_selfcheck.jsonl"
_f.write_text('{"a": 1}\n{"a": 2')   # second line is cut off
with contextlib.redirect_stdout(io.StringIO()):
    assert load_jsonl(_f) == [{"a": 1}]
_f.unlink()
assert extract_code("```python\nprint(1)") == ""                                            # cut-off reply
assert run_tests("import sys; sys.stdout.buffer.write(bytes([255]))", [("", "x")])[0]["ok"] is False
assert abs(match_p([2, 2], [4, 4], 4) - 0.5) < 1e-3
