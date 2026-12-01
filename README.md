# ARIA, simplified: learning *when* a small model should ask a big one

A small-scale replication of **"Ask Your Advisor: Learning When to Consult Stronger Models in Agentic Systems"** (ARIA).

**Original paper:** Pascal Sowietzki, Steffen Holter, Yannick Metz, Emil Kasper, Raphael Baur, Mennatallah El-Assady.
*Ask Your Advisor: Learning When to Consult Stronger Models in Agentic Systems.* arXiv:2610.13870v1, 2026.
<https://arxiv.org/abs/2610.13870> · authors' code: <https://github.com/Pasl4/aria>

**External resources:** APPS dataset ([`codeparrot/apps`](https://huggingface.co/datasets/codeparrot/apps); Hendrycks et al., 2021),
[Ollama](https://ollama.com), `qwen2.5-coder:1.5b` and `qwen2.5-coder:14b`.

A cheap **executor** model solves a task step by step. At fixed contact points it can stay SILENT or CONSULT a stronger **advisor** model.
ARIA learns a small table, 24 states × 2 actions, that says when consulting is worth the extra cost. It uses Monte Carlo control with a reward of task success minus a per-consultation penalty κ.
We keep that controller exactly as in the paper and shrink everything around it so it runs on a laptop for **$0**.

Everything is in **`aria_replication.ipynb`**, in four parts:

| Part | Contents |
|---|---|
| 1 · Model setup & architecture | config, data, the ARIA controller (state abstraction, returns, MC update, ε-greedy, budget), the agent loop and prompts, smoke test |
| 2 · Original experiment | pilot/screening, κ, training, the paper's 5 conditions, predictions, results table, paired tests, Fig A–B, interpretation |
| 3 · Changed experiment | everything we changed, and our two new tests: **T1 advice uptake** and **T2 budget B = 1/2/4**, Fig E–F, interpretation |
| 4 · Supporting details | synthetic sanity check (Fig 0), Q-table heatmap (Fig C), where consults happen (Fig D), example traces, limitations |

## Results (40 held-out APPS problems, 1 seed)

| Condition | Success | 95% CI | Consults / task | Compute / task (TFLOP) | PGR | CostShare | ER |
|---|---|---|---|---|---|---|---|
| Executor-only (Qwen2.5-Coder 1.5B) | 12.5% | [2, 25] | 0 | 31 | 0.00 | 0.00 | 0.00 |
| Advisor-only (Qwen2.5-Coder 14B) | 22.5% | [10, 35] | 0 | 303 | 1.00 | 1.00 | 0.00 |
| Always (B = 4) | 17.5% | [8, 30] | 3.9 | 242 | 0.50 | 0.78 | −0.28 |
| Random (volume-matched, p = 0.74) | 17.5% | [5, 30] | 3.5 | 250 | 0.50 | 0.81 | −0.31 |
| **ARIA** | **22.5%** | [10, 38] | 3.5 | 260 | **1.00** | 0.85 | **+0.16** |
| ARIA + uptake fix (T1) | 5.0% | | 3.7 | 281 | | | |
| ARIA, B = 1 (T2) | 20.0% | | 0.95 | 77 | | | |
| ARIA, B = 2 (T2) | 20.0% | | 1.9 | 132 | | | |

PGR is the share of the small-to-big success gap recovered. CostShare is the share of the cost gap spent. ER = PGR − CostShare.

**Takeaways**
* **ARIA vs. Random:** at the same advice volume, ARIA is +5 pts. That is the paper's direction, but it is not significant: sign test p = 0.77, 7 tasks only ARIA solved vs. 5 only Random solved.
* **Efficiency:** ARIA recovers the whole small-to-big gap at 85% of the big model's compute, and it is the only condition with positive ER.
* **Learned policy:** unlike the paper's SWE-bench policy (consult before delivery), ours learned *"consult right after a visible test fails"*. DELIVER states were too rarely reached to learn.
* **T1** (force the executor to state its response to advice) **hurt**: −17.5 pts, p = 0.016. The executor already changed its code after about 80% of consultations, so uptake was not the bottleneck for a 1.5B model.
* **T2:** diminishing returns. One consultation gives 20% at 30% of the B = 4 compute.

Figures are in `results/`:

| Figure | Shows |
|---|---|
| `fig0_synthetic_sanity.png` | the learner recovers a known optimal policy (sanity check) |
| `figA_pgr_vs_costshare.png` | gap recovered vs. cost spent |
| `figB_placement.png` | ARIA vs. Random vs. Always at similar volume |
| `figC_q_table.png` | the learned table, with visit counts |
| `figD_consult_phase.png` | where consults happen, by phase |
| `figE_t1_uptake.png` | T1 result |
| `figF_t2_budget.png` | T2 result |

Tables are in `results/*.csv`.

## Reproducing

**Dependencies:** Python 3.12 or newer (`requirements.txt`), and [Ollama](https://ollama.com) only if you want to re-run the models.

```bash
uv venv --python 3.12 .venv            # or: python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt   # with uv: uv pip install -r requirements.txt
```

**1 · Replay mode (default, under a minute, no models needed).** Every episode is saved in `runs/*.jsonl`. With `ARIA_RUN_LLM` unset, the notebook never calls a model. It rebuilds every table and figure from the saved runs
(this overwrites the files in `results/`; PNG bytes can differ between machines even when the numbers match):

```bash
.venv/bin/jupyter nbconvert --to notebook --execute --inplace aria_replication.ipynb
```

**2 · Full re-run with local models (about 6 h on an Apple-silicon Mac, $0).**

```bash
brew install ollama && ollama serve &        # separate terminal is fine
ollama pull qwen2.5-coder:1.5b && ollama pull qwen2.5-coder:14b
mv runs runs_saved                           # otherwise saved episodes are reused
ARIA_RUN_LLM=1 jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 aria_replication.ipynb
```

Runs are resumable: an interrupted run continues where it stopped. `SMOKE=1` adds a 2-task-per-condition check first.

**Data access:** the notebook streams the APPS test split (`codeparrot/apps`, Hugging Face) on first use. It caches 200 interview and 200 competition stdin/stdout problems in `data/apps_subset.json`, which is included. `data/tasks.json` holds the frozen train/test split chosen by the pilot.

### Code changes made after the saved runs

The runs in `runs/` were produced **before** these changes. Replay mode reads the saved records, so its tables are unaffected.
A new full re-run could give different numbers.

* **Code extraction fixed.** The old pattern accepted any untagged block and could mistake a closing fence for an opening one.
  In `runs/test_aria_uptake.jsonl`, some extracted "programs" are only sample input. Raw replies were not saved, so the old runs cannot be re-parsed.
* **Empty or broken programs after mid-trajectory advice** in the saved runs (ARIA → ARIA + uptake):
  no code extracted 4 → 20; extracted code with a syntax error 2 → 12.
* **New logging.** Each new record stores raw executor replies, token counts and the stop reason (`turns`, `advisor_call`).
* Program output that is not valid UTF-8 now counts as a wrong answer instead of crashing the run.

## Design decisions

1. **APPS coding problems with *visible* and *hidden* tests instead of SWE-bench.**
   The executor sees 2 public tests, which gives the CLEAN/ERROR evidence that ARIA's state needs. Success is judged on up to 20 hidden tests.
   This keeps the paper's key trap, "visible tests pass but the answer is still wrong", at a tiny fraction of SWE-bench's setup cost.
   The pilot screened the difficulty level: interview problems were too hard for both models (1/15 each). Competition problems gave a 23-point gap (35% vs. 12%), above our 15-point go/no-go bar.
2. **Local Qwen2.5-Coder 1.5B → 14B via Ollama, with compute (TFLOP) as the cost.**
   We had no API budget. Cost is measured as 2 × parameters × tokens, which is proportional to what a per-token bill would be.
   κ is set the paper's way, κ = λ·c̄/Δ with λ = 0.10. We estimate it from the pilot as λ / N̄_always = 0.026, close to the paper's 0.0295.
3. **Small, honest statistics.** We use 1 seed, 96 training episodes on 24 tasks, and 40 test tasks.
   To avoid over-reading this, we add a **paired task-level test** (bootstrap CI plus exact sign test) to every comparison.
   We also run a **synthetic environment with a known optimal policy** to check the learning code. It shows the learner needs about 1000 episodes to reliably find the helpful states, so our 96 is at the low end.

Other changes from the paper: a short custom agent loop instead of Magentic-One, with the same three contact kinds (PRE_STEP, STALL, PRE_DELIVERY). Training updates in parallel batches of 4. We dropped the task-level router baselines (FrugalGPT, RouteLLM, AutoMix, LLM-Router), MAST labelling and the λ sweep. The full table is in notebook §3.0.

## Limitations

* With 40 test tasks, 1 task = 2.5 pts. Only the T1 drop is statistically significant.
* The Q-table is sparse: 15 of 24 states were never visited in training.
* Training uses only tasks some model solved, which is easier than the test set (as in the paper).
* **Safety:** model-written programs run locally in a subprocess with a 4 s timeout, a temp directory and an empty environment. This is *not* a full OS sandbox.

## Files

```
aria_replication.ipynb   the whole project (run top to bottom)
aria_helpers.py          plumbing: Ollama client, test runner, APPS loader, metrics, stats, plot style
data/                    cached APPS subset + frozen train/test split
runs/                    every episode, one JSON line each (replay source)
results/                 figures (.png) and tables (.csv)
```

## AI use

_TODO (team): state how AI was used._

## Team contributions

_TODO (team): each member's contribution to research understanding, design, coding, experiments and presentation._
