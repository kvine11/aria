# ARIA: Learning When to Consult Stronger Models

A simplified replication of *Ask Your Advisor: Learning When to Consult Stronger Models in Agentic Systems*.

**Original paper:** Pascal Sowietzki, Steffen Holter, Yannick Metz, Emil Kasper, Raphael Baur, and Mennatallah El-Assady. *Ask Your Advisor: Learning When to Consult Stronger Models in Agentic Systems.* arXiv:2610.13870v1, 2026.

- [Research paper](https://arxiv.org/abs/2610.13870)
- [Original implementation](https://github.com/Pasl4/aria)

**External resources:** [APPS dataset](https://huggingface.co/datasets/codeparrot/apps) (Hendrycks et al., 2021), [Ollama](https://ollama.com), `qwen2.5-coder:1.5b`, and `qwen2.5-coder:14b`.

## Overview

ARIA (Allocation of Reasoning in Agentic Systems) is a reinforcement learning controller that learns when a smaller executor model should consult a stronger advisor model. At each contact point, ARIA chooses between SILENT (continue independently) and CONSULT (request advice).

ARIA uses a Q-table with 24 nominal states and two actions per state. Each state combines the workflow phase (FRAME/EXPLORE/REASON/DELIVER), execution evidence (NONE/CLEAN/ERROR), and whether the advisor has previously been consulted (yes/no). It learns through every-visit Monte Carlo control, rewarding task success while penalizing consultations.

We retain the original state representation and core learning algorithm while simplifying the models, dataset, execution environment, and consultation penalty calculation. This allows us to run the experiments locally without paid API access.

The implementation is contained in [`aria_replication.ipynb`](aria_replication.ipynb):

| Part | Contents |
|---|---|
| 1. Model setup and architecture | Configuration, dataset, ARIA controller, execution loop, prompts |
| 2. Original experiment | Pilot study, training, baseline comparisons, predictions, results |
| 3. Modified experiments | T1: advice uptake; T2: consultation budget |
| 4. Supporting details | Synthetic sanity check, Q-table, consultation phases, example traces, limitations |

The notebook contains the original experiments and interpretations. This README also incorporates additional analysis of the saved results and provides updated interpretations.

## Results

All real-model evaluation conditions use the same 40 held-out APPS problems and one experimental seed.

| Condition | Success | 95% CI (%) | Consults/Task | TFLOPs/Task | PGR | CostShare | ER |
|---|---:|---:|---:|---:|---:|---:|---:|
| Executor-only | 12.5% | [2, 25] | 0 | 31 | 0.00 | 0.00 | 0.00 |
| Advisor-only | 22.5% | [10, 35] | 0 | 303 | 1.00 | 1.00 | 0.00 |
| Always (B = 4) | 17.5% | [8, 30] | 3.9 | 242 | 0.50 | 0.78 | −0.28 |
| Random (p = 0.744) | 17.5% | [5, 30] | 3.5 | 250 | 0.50 | 0.81 | −0.31 |
| **ARIA (B = 4)** | **22.5%** | [10, 38] | 3.5 | 260 | 1.00 | 0.845 | +0.16 |
| ARIA + uptake (T1) | 5.0% | — | 3.7 | 281 | — | — | — |
| ARIA, B = 1 (T2) | 20.0% | — | 0.95 | 77 | — | — | — |
| ARIA, B = 2 (T2) | 20.0% | — | 1.88 | 132 | — | — | — |

Success is measured using hidden tests. PGR (Performance Gap Recovered) is the fraction of the executor–advisor performance gap recovered. CostShare is the fraction of the executor–advisor computational cost gap incurred. ER (Excess Recovery) = PGR − CostShare.

### Predictions and Outcomes

| Prediction | Outcome |
|---|---|
| ARIA outperforms Random at similar consultation frequency, but by less than the paper's 20-point improvement. | Five-point improvement, but statistically inconclusive. |
| Consultations concentrate during DELIVER. | Not supported; ARIA consults after failed public tests instead. |
| ARIA achieves positive ER. | Positive observed ER, but its confidence interval includes zero. |
| T1: Explicitly responding to advice improves performance and reduces ignored advice. | Measured success decreased; the cause and actual advice uptake remain unresolved. |
| T2: Additional consultations provide diminishing returns. | Suggestive results, but insufficient evidence for a firm conclusion. |

### Interpretation

- **ARIA vs. Random:** Both averaged approximately 3.5 consultations per task. ARIA achieved a five-percentage-point improvement, with seven problems solved only by ARIA and five only by Random. However, the difference was not statistically significant (paired sign test, p = 0.774; 95% CI: −12.5 to +22.5 percentage points). Random's consultation probability was calibrated using ARIA's evaluation trajectories. Its probability of 0.744 is higher than the original paper's range of 0.17–0.62, reflecting ARIA's frequent consultations in our environment.

- **Efficiency:** ARIA matched the advisor-only success rate while using approximately 86% of its estimated computation. Its normalized CostShare is 0.845. However, the performance gap consists of only four problems, making PGR sensitive to individual outcomes. ARIA and Advisor-only each solved nine problems, but only five were solved by both. ARIA's ER confidence interval (−1.45 to +3.19) also includes zero.

- **Learned policy:** ARIA consults in EXPLORE/ERROR regardless of consultation history and in REASON/ERROR after a previous consultation. Unlike the paper's SWE-bench policy, it never consults during final delivery. Every training episode reached DELIVER, but CONSULT was attempted there only 13 times, including five times with CLEAN evidence. Limited exploration may have contributed to this behavior. ARIA averaged nearly as many consultations as Always (3.5 vs. 3.9).

- **T1 — Advice uptake:** We modified the executor prompt to require a brief explanation of how it would incorporate advice before generating code. Measured success decreased by 17.5 percentage points (p = 0.016; 95% CI: −30 to −7.5). However, the intended uptake metric had no qualifying observations because ARIA never consulted during final delivery. Code changes after consultations (80.1% originally vs. 76.0% with the modified prompt) do not establish whether advice was followed. The extraction issue described below and limitations of the success metric also prevent us from isolating the prompt's effect.

- **T2 — Consultation budget:** We evaluate the same frozen Q-table with maximum consultation budgets of one, two, and four, without retraining. Allowing one consultation uses approximately 30% of the B = 4 computation, while hidden-only success decreases from 22.5% to 20.0%. This suggests a potential efficiency benefit, but the difference represents only one problem, and limited test coverage prevents us from establishing diminishing returns.

### Synthetic Sanity Check

We test the Monte Carlo controller in a simulated environment with predefined beneficial and harmful consultation opportunities. An optimal oracle consults at every beneficial opportunity because the expected benefit exceeds the penalty, the budget is sufficient, and consultation does not affect future execution feedback or contact points.

Across five seeds, increasing training from 120 to 10,000 episodes improved average return from 0.334 to 0.472, approaching the oracle's return of 0.483. The learner identified all helpful states at 10,000 episodes. This supports the functionality of the learning algorithm but does not establish how many episodes are needed in the real coding environment.

### Figures

| Figure | Description |
|---|---|
| [Fig 0](results/fig0_synthetic_sanity.png) | Synthetic learning results |
| [Fig A](results/figA_pgr_vs_costshare.png) | Performance–cost trade-off |
| [Fig B](results/figB_placement.png) | ARIA vs. Random and Always |
| [Fig C](results/figC_q_table.png) | Learned Q-table and visit counts |
| [Fig D](results/figD_consult_phase.png) | Consultations by phase |
| [Fig E](results/figE_t1_uptake.png) | Advice uptake experiment |
| [Fig F](results/figF_t2_budget.png) | Consultation budget experiment |

Result tables are available in `results/*.csv`.

## Supplementary Evaluation

The original experiments measure success using hidden tests only. However, of our 40 evaluation problems, 23 contain one hidden test, 12 contain two, and five contain three.

A program can therefore pass all hidden tests despite failing a public test. Five of ARIA's nine originally reported successes also failed public tests.

We conducted a supplementary analysis in which success requires the final submitted program to pass all available tests, both public and hidden.

| Condition | Hidden-Only Success | Supplementary Success |
|---|---:|---:|
| Executor-only | 12.5% | 5.0% |
| Advisor-only | 22.5% | 15.0% |
| Always | 17.5% | 7.5% |
| Random | 17.5% | 12.5% |
| ARIA | 22.5% | 10.0% |
| ARIA + uptake | 5.0% | 5.0% |

These results were computed after the original experiments using saved records in `runs/`. We reran the submitted programs against their public tests to verify the recorded outcomes. Two recorded outcomes differed, but the supplementary success totals were unchanged.

Under this measure, ARIA solves four problems compared with five for Random. The T1 performance difference is also no longer statistically significant (p = 0.5). These findings indicate that our conclusions are sensitive to how task success is defined.

The supplementary measure has its own limitations: public tests are visible to the executor, and passing all available tests does not guarantee correctness for every input.

We retain the original results as our primary evaluation and treat this analysis as a sensitivity check. It was conducted separately and is not currently regenerated by notebook replay.

## Reproducing the Results

**Dependencies:** Python 3.12 or newer, dependencies listed in `requirements.txt`, and Ollama (only required for fresh model runs).

```bash
git clone https://github.com/kvine11/aria.git
cd aria

python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 1. Replay Saved Results

Replay mode uses saved episode records in `runs/*.jsonl` to regenerate the original tables and figures without calling the language models.

```bash
unset ARIA_RUN_LLM
.venv/bin/jupyter nbconvert --to notebook --execute --inplace aria_replication.ipynb
```

Replay takes under a minute and overwrites the generated files in `results/`.

### 2. Full Model Rerun

Install and start [Ollama](https://ollama.com), then download both models:

```bash
ollama pull qwen2.5-coder:1.5b
ollama pull qwen2.5-coder:14b
```

Preserve the original runs before starting a fresh experiment. Ensure `runs_saved` does not already exist.

```bash
mv runs runs_saved

ARIA_RUN_LLM=1 .venv/bin/jupyter nbconvert --to notebook \
    --execute --inplace \
    --ExecutePreprocessor.timeout=-1 \
    aria_replication.ipynb
```

A full run takes approximately six hours on an Apple-silicon Mac without paid API access. Interrupted runs can resume using existing episode records; a half-written last line is skipped. New records are stamped with their settings (models, steps, B, uptake), and the notebook warns if saved episodes came from different settings, if replies were cut off at the token limit, or if a prompt filled the 8,192-token context. Setting `SMOKE=1` adds a preliminary two-task-per-condition check.

Use an isolated environment when executing model-generated programs.

**Data access:** The repository includes a cached subset of 200 interview and 200 competition problems in `data/apps_subset.json`. The notebook streams the APPS test split from Hugging Face only if this cached file is missing. The selected training and testing sets are stored in `data/tasks.json`.

### Code Changes After the Original Runs

The saved results were collected before the following fixes:

- **Code extraction:** The original extractor could mistake a closing code fence for an opening one. Some extracted programs contained only sample input. Raw responses were not saved, so the original runs cannot be re-parsed.
- **Extraction failures after mid-trajectory advice:** Among executor replies immediately following mid-task advice, comparing original ARIA with T1, the number with no code extracted increased from 4 to 20, while extracted programs with syntax errors increased from 2 to 12.
- **Logging:** New records store raw executor responses, token counts, and stop reasons.
- **Test execution:** Invalid UTF-8 program output now counts as an incorrect answer instead of terminating the experiment.

Replay mode continues to use the original records. Fresh runs may produce different results due to these fixes and model variability.

## Design Decisions

1. **Simplified coding environment.** We use APPS programming problems and a custom Python execution loop instead of the original benchmarks and Magentic-One. This reduces setup requirements while preserving execution feedback and final correctness checks. The executor sees two public tests and can consult at PRE_STEP, STALL, and PRE_DELIVERY. Each task allows up to five initial coding attempts, with an additional revision if final review identifies a problem.

   We first evaluated both models on 15 problems at each difficulty level. Both solved 1/15 interview problems, while competition problems produced a 33-point gap (6.7% vs. 40%), exceeding our initial 15-point threshold. A second screening stage on 60 competition problems produced success rates of 11.7% and 35.0%. We selected 24 problems solved by at least one model for training and reserved 40 unscreened problems for testing.

2. **Local models and estimated computation.** We replace Gemini 3 Flash and Gemini 3.1 Pro with Qwen2.5-Coder 1.5B and 14B through Ollama to avoid paid API access. Instead of monetary cost, we estimate computation as `2 × model parameters × processed tokens`. We also approximate the original consultation penalty using pilot contact-point counts: `κ ≈ λ / average Always consultations`. With λ = 0.10, this gives κ ≈ 0.0256.

3. **Reduced experimental scope.** We use 96 training episodes (four passes over 24 problems), 40 test problems, and one seed (0) to limit computational requirements. The default consultation budget is four, and epsilon decreases from 0.4 to 0.1 during training. Episodes run in parallel batches of four, with Q-values updated after each batch. We use bootstrap confidence intervals and paired sign tests to quantify uncertainty, and include a synthetic sanity check to evaluate the learning algorithm independently of the language models.

We omit six baselines from the original paper (FrugalGPT, RouteLLM, AutoMix, Plan, Heuristic, and LLM-Router), as well as the consultation-price sweep and MAST failure analysis. A detailed comparison with the original implementation is available in notebook Section 3.0.

## Limitations

- **Experimental size:** With 40 test problems and one seed, each solved problem changes the success rate by 2.5 percentage points.
- **State coverage:** Only nine of the 24 nominal states are reachable, mainly because passing public tests moves the executor directly to final delivery. FRAME also occurs only at the beginning, before any execution feedback or prior consultation. All nine reachable states were visited, but some state-action pairs received limited exploration.
- **Test coverage and training selection:** Training problems were screened based on model success, unlike the test problems. Seventeen of the 24 training problems contain only one hidden test, limiting the reliability of the learning signal.
- **Estimated computation:** TFLOPs approximate computational requirements rather than directly measuring runtime, energy consumption, or hardware operations.
- **Execution safety:** Generated programs run in subprocesses with a four-second timeout, temporary directories, and a restricted environment. This is not a complete OS sandbox.

Future work could use more comprehensive hidden tests, larger training and evaluation sets, multiple seeds, and different model pairs. Rerunning T1 with the corrected extractor would help isolate the effect of the modified prompt.

## Repository Structure

| File or Directory | Description |
|---|---|
| `aria_replication.ipynb` | Implementation, training, experiments, and analysis |
| `aria_helpers.py` | Model calls, test execution, dataset loading, metrics, and plotting |
| `data/` | Cached APPS problems and train/test splits |
| `runs/` | Saved experimental episode records |
| `results/` | Figures and CSV result tables |
| `requirements.txt` | Python dependencies |

## AI Use

Claude was used to assist with the code implementation. Claude and ChatGPT were also used to assist with understanding the research paper

## Team Contributions
Kevin: Code Generation + Slides
Chelsea: Code Generation + Slides
Yiyuan: Slides
Alan: Code Generation 
