<div align="center">

<h1>CARAMeL</h1>

<p><b>Cost-Aware Early Stopping for Runtime Monitoring of LLM Agents</b></p>

<p>A black-box monitor reads each step of a coding agent's run, predicts the chance of success p and the tokens still to come ĉ, and stops the run when p'/ĉ falls below a calibrated threshold. We test it on 6,000 SWE-bench Verified runs of 12 agents. The monitor never sees the test agent in training.</p>

<p>
<img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white">
<img alt="LightGBM 4.7" src="https://img.shields.io/badge/LightGBM-4.7-9ACD32">
<img alt="pandas 3.1" src="https://img.shields.io/badge/pandas-3.1-150458?logo=pandas&logoColor=white">
<img alt="scikit-learn 1.9" src="https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white">
<img alt="pytest 92 passed" src="https://img.shields.io/badge/pytest-92%20passed-4C9A2A">
</p>

<p>
<a href="#the-method"><b>Method</b></a> ·
<a href="#results"><b>Results</b></a> ·
<a href="#which-runs-get-stopped"><b>Stopped runs</b></a> ·
<a href="#reproducing"><b>Reproducing</b></a> ·
<a href="#limitations"><b>Limitations</b></a> ·
<a href="https://github.com/luminolous/CARAMeL/issues"><b>Report an issue</b></a>
</p>

</div>

<hr>

<p align="center">
<img src="docs/assets/poster.jpg" width="100%" alt="Comic poster of CARAMeL in six panels: an agent keeps spending tokens, a watcher reads the run so far, it predicts remaining cost and chance of success, a value rule stops the run, the threshold comes from other agents, and the result is 4.6 percentage points more tokens saved at the same recall">
</p>

A coding agent that will fail often runs longer and burns more tokens than one that will succeed. If you stop it early, you save those tokens, and you lose every successful run you stop by mistake. CARAMeL fixes the second quantity, success recall, and asks how many tokens each stop rule saves at that recall.

The main comparison holds the information constant. Rule (b) stops when p' drops below a threshold, and p' already sees the predicted remaining cost ĉ as a feature. Rule (d), the CARAMeL rule, stops when p'/ĉ drops below a threshold. Both rules read the same two predictions; only the decision changes.

The short answers, on unseen agents and unseen tasks (P2):

- At equal recall, rule (d) saves **3 to 5 percentage points** more tokens than rule (b): 4.6 [2.5, 6.7] at recall 0.90, 3.1 [1.1, 5.0] at 0.95, and 4.1 [2.5, 5.8] over the recall range 0.80 to 1.00.
- Most of that gain comes from ĉ. A rule that only uses ĉ comes within 1.5 points of rule (d).
- An oracle with the true remaining cost saves 20.5 points more than rule (d) at recall 0.90. Rule (d) closes 15 to 18 % of the gap between rule (b) and that oracle.
- With thresholds calibrated on other agents, rule (d) reaches recall 0.881 against a target of 0.90, and only 0.640 on deepseek-3-2-high.
- Rule (d) stops runs early, at a median of 34 % of their length, and picks them by large ĉ. Log measures of deviation (loops, error streaks, repeated commands) do not separate the runs it stops from the runs rule (b) stops.

## Contents

- [The method](#the-method)
- [Results](#results)
- [Which runs get stopped](#which-runs-get-stopped)
- [Reproducing](#reproducing)
- [Repository layout](#repository-layout)
- [Design notes](#design-notes)
- [Process evidence](#process-evidence)
- [Limitations](#limitations)
- [References](#references)

## The method

<p align="center">
<img src="docs/assets/pipeline.png" width="100%" alt="CARAMeL pipeline: after each step the prefix features feed a remaining-cost head and a success head, and a value rule p'/ĉ below τ stops the run; offline, both heads train on other agents and τ comes from calibration runs of other agents">
</p>
<p align="center"><sub>After each step k ≥ 3, two LightGBM heads read the prefix of the run. The success head also reads ĉ. The value rule stops the run when p'/ĉ drops below τ. Each fold holds out one agent: the heads train on the other agents, and τ comes from calibration runs of the other agents.</sub></p>

### Data

Trajectories of 12 agents from the SWE-bench Verified Bash Only leaderboard: one scaffold (mini-SWE-agent v2.0.0), 12 base LLMs, 500 tasks each, 6,000 runs and 305,972 steps. Resolve rates range from 0.562 (gpt-5-mini) to 0.768 (claude-4-5-opus-high). A separate audit repository (D0) parsed the logs, fixed the labels, built the splits, and recorded 24 data decisions. This repository reads its output and never writes to it.

| Agent                  | Resolve rate | Agent             | Resolve rate |
| ---------------------- | ------------ | ----------------- | ------------ |
| claude-4-5-haiku-high  | 0.670        | gemini-3-pro-high | 0.706        |
| claude-4-5-opus-high   | 0.768        | glm-5-high        | 0.728        |
| claude-4-5-sonnet-high | 0.715        | gpt-5-2-high      | 0.728        |
| claude-4-6-opus        | 0.756        | gpt-5-mini        | 0.562        |
| deepseek-3-2-high      | 0.700        | kimi-k2-5-high    | 0.708        |
| gemini-3-flash-high    | 0.758        | minimax-2-5-high  | 0.758        |

The trajectories are not part of this repository. [`data/MANIFEST.sha256`](data/MANIFEST.sha256) holds the checksum of each data file, and every experiment checks it before it starts.

### Splits

Each fold holds out one agent, so the test agent never appears in training or in threshold calibration.

| Scheme              | Folds                    | Test runs | What the monitor has seen      |
| ------------------- | ------------------------ | --------- | ------------------------------ |
| P1                  | 12 (one per agent)       | 5,088     | other agents on the same tasks |
| **P2 (main)** | 60 (agent × task group) | 5,983     | other agents on other tasks    |

Each fold has three roles: `train` for the models, `calib` (other agents) for the thresholds, and `test`. We drop 4 test runs in P1 and 6 in P2 because their label is missing or the run is unusable.

### Monitor

Two LightGBM heads read features of the prefix up to step k. The features describe behaviour (`beh_`: action categories, errors, edits, tests, repeated commands) and cost so far (`cost_`: tokens in and out, cumulative tokens). A test enforces the feature contract: features at step k read steps 1 to k only, and no total, label, or evaluation column enters.

| Head                   | Predicts                           | Target                                                                |
| ---------------------- | ---------------------------------- | --------------------------------------------------------------------- |
| Success head           | p = P(run resolves the task)       | run label                                                             |
| Remaining-cost head H3 | ĉ = tokens from step k to the end | log of (1 + remaining) over (1 + current) tokens, with smearing       |
| Stacked success head   | p'                                 | run label, with log(1 + ĉ) as an extra feature, cross-fitted by task |

### Stop rules

| Rule                      | Stops at the first step k ≥ 3 where                    |
| ------------------------- | ------------------------------------------------------- |
| (a)                       | p < τ                                                  |
| (b)                       | p' < τ                                                 |
| (c)                       | p / ĉ < τ                                             |
| **(d) CARAMeL**     | **p' / ĉ < τ**                                  |
| cost-only                 | ĉ ≥ θ                                                |
| token budget, step budget | tokens or steps so far ≥ θ                            |
| rule-based flags          | a loop, error-streak, or no-progress flag fires         |
| O-cost, O-cost-only       | as (c) and cost-only, with the true remaining cost C    |
| O-outcome                 | step 3 for every failed run, never for a successful one |

### Three ways to score a rule

| View                | Threshold chosen on                                                                        | Answers                                  |
| ------------------- | ------------------------------------------------------------------------------------------ | ---------------------------------------- |
| (i) calibrated      | `calib`: quantile of the critical values of successful runs, each agent weighted equally | what you get when you deploy the rule    |
| (ii) matched recall | `test`: the most aggressive threshold with pooled recall ≥ ρ*                          | which rule saves more at the same recall |
| (iii) AUSC          | `test`: area under the savings-recall curve, recall 0.80 to 1.00                         | the same, over a range of targets        |

Savings are the percentage of all test tokens that a rule saves. A stopped run pays the tokens up to and including step k. Confidence intervals come from a paired bootstrap over tasks (1,000 resamples). Views (ii) and (iii) choose a threshold on the test runs, so we read them as diagnostics of the rule, and the claim of this work rests on them. View (i) shows the deployable result, but it mixes the value of the rule with differences in reached recall.

## Results

Savings in % of tokens, 95 % CI in brackets. The full tables, P1 included, are in [`results/paper/`](results/paper) and [`results/RESULTS.md`](results/RESULTS.md).

<p align="center"><img src="results/paper/figure1_P2.png" width="80%" alt="Token savings against success recall for each stop rule on unseen agents and unseen tasks"></p>
<p align="center"><sub>Unseen agent and unseen task (P2). Tokens saved against the share of successful runs left running, with the threshold swept on the test runs. Orange: rules that divide by ĉ. Blue: thresholds on the success probability. Green, dashed: oracles that know the true remaining cost.</sub></p>

### Stop rules on unseen agents and tasks (P2, ρ* = 0.90)

| Rule                  | (i) Savings       | (i) recall | (i) lowest agent recall | (ii) Savings                | (iii) AUSC                  |
| --------------------- | ----------------- | ---------- | ----------------------- | --------------------------- | --------------------------- |
| (a) 1 − p            | 18.8 [16.6, 21.2] | 0.905      | 0.757                   | 18.3 [16.1, 20.6]           | 17.8 [16.2, 19.7]           |
| (b) 1 − p'           | 18.3 [16.1, 20.6] | 0.909      | 0.746                   | 19.0 [17.1, 21.3]           | 18.8 [17.1, 20.6]           |
| (c) p / ĉ            | 27.8 [25.2, 30.4] | 0.881      | 0.631                   | 23.5 [21.5, 25.9]           | 22.7 [21.0, 25.0]           |
| **(d) p' / ĉ** | 27.9 [25.3, 30.6] | 0.881      | 0.640                   | **23.6 [21.7, 26.1]** | **22.8 [21.1, 25.1]** |
| cost-only ĉ          | 24.1 [21.7, 26.7] | 0.896      | 0.683                   | 22.1 [20.3, 24.8]           | 21.5 [19.8, 23.5]           |
| token budget          | 21.6 [19.5, 23.8] | 0.879      | 0.591                   | 18.6 [16.4, 20.7]           | 17.9 [16.2, 19.7]           |
| step budget           | 20.3 [18.4, 22.4] | 0.882      | 0.463                   | 17.8 [15.8, 19.9]           | 17.4 [15.7, 19.2]           |
| rule-based flags      | 86.4 [85.4, 87.4] | 0.207      | 0.040                   | n/a                         | n/a                         |
| O-cost                | 49.5 [46.3, 52.6] | 0.875      | 0.574                   | 44.2 [41.5, 47.2]           | 41.4 [38.9, 44.0]           |
| O-outcome             | 40.4 [36.1, 44.7] | 1.000      | 1.000                   | n/a                         | n/a                         |

deepseek-3-2-high has the lowest calibrated recall under every rule in this table except the oracle O-outcome. The rule-based flags fire on almost every run and stop 79 % of the successful ones.

### Paired differences (percentage points)

| Scheme | Pair                | (i) 0.90          | (ii) 0.90                | (ii) 0.95                | (iii) AUSC               |
| ------ | ------------------- | ----------------- | ------------------------ | ------------------------ | ------------------------ |
| P2     | (d) − (b)          | 9.6 [7.4, 11.7]   | **4.6 [2.5, 6.7]** | **3.1 [1.1, 5.0]** | **4.1 [2.5, 5.8]** |
| P2     | (d) − cost-only    | 3.8 [2.8, 4.9]    | 1.5 [0.4, 2.3]           | 1.6 [0.4, 2.7]           | 1.4 [0.8, 2.0]           |
| P2     | (d) − token budget | 6.3 [4.0, 8.6]    | 5.1 [2.9, 7.2]           | 2.4 [0.4, 4.3]           | 4.9 [3.1, 6.7]           |
| P2     | O-cost − (d)       | 21.6 [18.7, 24.5] | 20.5 [18.2, 23.3]        | 17.0 [14.4, 19.8]        | 18.6 [16.5, 20.7]        |
| P1     | (d) − (b)          | 5.4 [3.0, 7.8]    | 3.5 [1.4, 6.3]           | 4.1 [1.6, 6.5]           | 4.1 [2.2, 6.2]           |

The calibrated difference (i) of 9.6 points overstates the gain of the rule. Thresholds from other agents give rule (d) recall 0.881 and rule (b) 0.909, so rule (d) buys part of its savings with lost successful runs. At matched recall the difference shrinks to 4.6.

With the true remaining cost, the success probability adds nothing: O-cost minus O-cost-only is −0.8 [−1.4, −0.1] in P2 (ii). The distance to the oracle is a distance in the quality of ĉ.

### Remaining-cost heads

<p align="center"><img src="results/paper/figure2_mae_vs_savings_P2.png" width="55%" alt="Calibrated savings at recall 0.90 against the mean absolute error of each remaining-cost head"></p>

Four learned heads (H1 Tweedie, H2 log with smearing, H3 relative target, H4 median) reach almost the same error, 0.81 to 0.83 M tokens. Their savings under rule (d) still range from 24.4 to 28.0 %, so the error of ĉ alone does not rank the heads. Adding task-text features (H2_task, H3_task) does not help on unseen tasks. We chose H3 for all later experiments. Table: [`table2_cost_heads.md`](results/paper/table2_cost_heads.md).

### Validity checks (P2, (ii) at 0.90, (d) − (b))

| Condition                          | (d) − (b)       | What it tests                                                  |
| ---------------------------------- | ---------------- | -------------------------------------------------------------- |
| main model                         | 4.6 [2.5, 6.7]   |                                                                |
| A1, behaviour features only        | 5.5 [3.4, 7.6]   | the gain without cost features                                 |
| A2, cost features only             | 0.9 [−0.9, 2.0] | the gain without behaviour features                            |
| A4, plus task-text features        | 10.9 [8.3, 13.8] | task identity; AUROC of p at mid-run drops from 0.645 to 0.528 |
| R1, k_min = 5                      | 4.5 [2.4, 6.6]   | first decision step                                            |
| R2, pooled calibration             | 4.6 [2.5, 6.7]   | agent weighting in calibration                                 |
| R5, without 61 leak-candidate runs | 4.5 [2.8, 6.7]   | runs that read the fix from git history                        |
| R3, cost in USD with caching       | 5.1 [3.2, 6.9]   | other cost unit; recall (d) falls to 0.793                     |

The gain survives each robustness check. In USD a single threshold does not transfer between agents with different prices: per-agent recall correlates with price at Spearman −0.83 to −0.96. Full table: [`table3_validity.md`](results/paper/table3_validity.md).

### Recalibration on labelled runs of the test agent

If you can label a few runs of the new agent, you can set the threshold on them. We drew 10 or 25 runs of each test agent from tasks outside the test set, kept the trained models, and recalibrated (P2, ρ* = 0.90, view (i)):

| Calibration runs     | (d) Savings | (d) recall | (d) lowest agent recall | (d) − (b)      |
| -------------------- | ----------- | ---------- | ----------------------- | --------------- |
| other agents         | 27.9        | 0.881      | 0.640 (deepseek)        | 9.6 [7.4, 11.7] |
| 10 of the test agent | 28.2        | 0.842      | 0.712 (glm-5)           | 9.1 [6.9, 11.1] |
| 25 of the test agent | 24.4        | 0.886      | 0.808 (glm-5)           | 7.6 [5.6, 9.7]  |

Ten runs hold a median of six successes, too few for a quantile: targets 0.90 and 0.95 give the same threshold. Twenty-five runs lift the worst agent from 0.640 to 0.808. At ρ* = 0.95 with 25 runs, rules (d) and (b) reach the same recall (0.951) and their difference drops to 1.5 [−0.2, 3.2]. Table: [`table3b_recalibration.md`](results/paper/table3b_recalibration.md).

## Which runs get stopped

<p align="center"><img src="results/paper/figure3_stop_position_P2.png" width="90%" alt="Cumulative distribution of the stop position k over T for four rules, failed and successful stopped runs"></p>
<p align="center"><sub>P2, ρ* = 0.90, calibrated thresholds. Position of the stop step as a fraction of the run length T. Left: failed runs. Right: successful runs that the rule also stopped.</sub></p>

We compared the runs that each rule stops, using measures read from the logs: run length, tokens, edits, tests, repeated commands, error streaks, exit status, and three heuristic deviation flags. No manual annotation went into this analysis.

| Rule         | Failed runs stopped | Median k / T | Tokens cut per stopped run | No edit yet at the stop |
| ------------ | ------------------- | ------------ | -------------------------- | ----------------------- |
| (b)          | 363                 | 0.65         | 0.56                       | 19 %                    |
| (d)          | 417                 | 0.34         | 0.87                       | 55 %                    |
| cost-only    | 331                 | 0.28         | 0.90                       | 58 %                    |
| token budget | 498                 | 0.79         | 0.37                       | 1 %                     |

Of the 1,706 failed runs, both rules stop 198, only rule (d) stops 219, and only rule (b) stops 165. Against the runs that only rule (b) stops, the runs that only rule (d) stops:

- are stopped at a higher p' (median 0.621 against 0.450) and a 3.5 times larger ĉ (2.61 against 0.74 M tokens). In the p' model, `stack_c_hat` contributes most;
- are shorter (67 against 81 steps) and cheaper (1.71 against 2.65 M tokens) when run to the end;
- show no significant difference in loop, error-streak, or no-progress flags, longest error streak, or step-limit exits (Holm-corrected Mann-Whitney);
- stop before the first edit (median 0 edits against 10).

The successful runs that rule (d) stops look like the failed ones it stops: the same median k/T of 0.34, no edit yet in 52 % against 55 %, and 74 against 80 steps. Rule (d) stops 126 of 350 successful deepseek-3-2-high runs. Those runs are long and expensive (median 78 steps and 1.65 M tokens, against 40 steps and 0.61 M tokens for the other agents), which is what a large ĉ picks up. Tests: [`table4c_tests_only_d_vs_only_b.md`](results/paper/table4c_tests_only_d_vs_only_b.md).

## Reproducing

The commands assume the repository root as working directory. We ran everything on Windows 11, CPU only. The X1 model stage took 52 minutes for 72 folds, X3 about 4.1 hours.

**1. Environment** (Python 3.12).

```powershell
python -m venv .venv
```

```powershell
.venv\Scripts\Activate.ps1
```

```powershell
python -m pip install -r requirements.lock.txt
```

```powershell
python -m pip install -e .
```

**2. Data.** Place the D0 output in `data/processed/`: `runs.parquet`, `steps.parquet`, `splits.parquet`, `tasks.parquet`, `prices.csv`, and `step_text/`. Then check it against the manifest:

```powershell
python scripts/make_manifest.py --check-only
```

**3. Features.** Writes `artifacts/features/base.parquet`.

```powershell
python -m caramel.features
```

**4. Experiments**, in this order. Each script refuses an existing `--run-name`, and `--resume` continues an interrupted run. X3, X3 R6, and X4 read the predictions of the X1 run `2026-11-24_x1`, so keep that name.

| Step                 | Command                                                                                                                                                                                                                                         |
| -------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| X0, feasibility gate | `python experiments/x0_gate.py --run-name 2026-11-23_gate_behcost`                                                                                                                                                                            |
| X2, cost heads       | `python experiments/x2_cost_head.py --run-name 2026-11-23_x2`, then `x2_b3_rerun.py --source 2026-11-23_x2 --run-name 2026-11-24_x2_b3clip`, then `x2_drop_head.py --source 2026-11-24_x2_b3clip --drop B3 --run-name 2026-11-24_x2_nob3` |
| X1, main results     | `python experiments/x1_main.py --run-name 2026-11-24_x1`                                                                                                                                                                                      |
| X3, validity         | `python experiments/x3_validity.py --run-name 2026-11-24_x3`, then `python experiments/x3_diag.py --run-name 2026-11-24_x3`                                                                                                                 |
| X3 R6, recalibration | `python experiments/x3_r6_recal.py --run-name 2026-12-01_x3_r6`                                                                                                                                                                               |
| X4, stopped runs     | `python experiments/x4_stopped.py --run-name 2026-12-01_x4`                                                                                                                                                                                   |

Each run writes `config.yaml`, `manifest.json` (seed, data checksum, package versions, times), metrics, and a `summary.md` to `results/<experiment>/<run_name>/`. The models of each fold go to `artifacts/models/`.

**5. Tables, figures, and tests.**

```powershell
python notebooks/build_paper_figures.py
```

```powershell
jupyter nbconvert --to notebook --execute --inplace notebooks/paper_figures.ipynb
```

```powershell
python -m pytest tests -q
```

## Repository layout

```
CARAMeL/
├── src/caramel/
│   ├── data.py, paths.py, manifest.py, io.py   read-only loaders, checksum check, run manifests
│   ├── features.py, prefix.py, text.py         causal step features, rare-category handling, text features (ablation)
│   ├── heads.py                                success, remaining-cost, and stacked heads (LightGBM)
│   ├── rules.py, calibration.py                stop rules, critical values, weighted threshold calibration
│   ├── evaluation.py, curves.py                savings, recall, matched recall, AUSC, bootstrap
│   ├── baselines.py, deviation.py              budget caps, rule-based flags
│   ├── pipeline.py                             per-fold model and rule stages
│   └── stopped.py                              X4 measures and tests
├── experiments/        one entry point per experiment (x0_gate.py ... x4_stopped.py)
├── configs/            experiment and LightGBM parameters, deviation flag rules
├── scripts/            manifest, feature summary, tuning helpers
├── notebooks/          paper_figures.ipynb and the script that builds it
├── tests/              pytest: feature causality, feature contract, no test leakage, calibration, rules
├── docs/               research plan, D0 data decisions and report, feature contract (Indonesian), assets/ (poster, pipeline.svg)
├── data/
│   ├── MANIFEST.sha256 checksums of the data files
│   ├── reference/      61 runs that may read the fix from git history
│   └── processed/      D0 output (not tracked)
├── results/
│   ├── x0_*/ ... x4_deviation/   one folder per run: config, manifest, metrics, summary
│   ├── paper/          tables (csv, md) and figures
│   ├── RESULTS.md      one-page answers with sources (Indonesian)
│   ├── LOG.md          log of each task (Indonesian)
│   └── X5_handoff.md   notes for the transfer experiment (Indonesian)
└── artifacts/          features and fold models (not tracked)
```

Per-step predictions (`results/**/preds/`, 1.9 GB) are not tracked. The scripts rebuild them.

## Design notes

Problems we hit, and what the code does about them.

- **Recall does not transfer between agents.** Thresholds calibrated on other agents miss the target on the test agent. We weight each agent equally in calibration, report recall per agent next to every result, and score rules at matched recall before we claim a gain.
- **p' must not see an in-sample ĉ.** On training rows the stacked head reads ĉ from a 5-fold cross-fit grouped by task. On `calib` and `test` rows it reads ĉ from the head fitted on all of `train`.
- **One cost head saturated.** Head B3 predicted the upper clip on more than 90 % of rows in 29 of 60 P2 folds. We dropped it from the cost-head table and kept its runs.
- **The cost head was chosen after seeing test numbers.** On internal validation H1 to H4 differed by at most 1 point, and we picked H3 after reading the P2 test table. Its test numbers may run high.
- **A shortcut check that cannot fire.** S3 (model identity as a feature) needs the test agent in training. Neither scheme has it, so the validity table marks S3 as not applicable.
- **USD thresholds favour cheap agents.** Converting ĉ to USD with the run's own blended price gives a threshold that stops runs of expensive models first. We keep tokens as the main unit and list the USD results as a limitation.
- **Saved models match the X1 run.** R6 and X4 rebuild p, ĉ, and p' from the stored fold models and report a maximum difference of 0.0 against the X1 predictions.

## Process evidence

- **Decisions per task:** [`results/LOG.md`](results/LOG.md), with date, key numbers, open decisions, and what remains unverified (Indonesian).
- **Run manifests:** each `results/<experiment>/<run_name>/manifest.json` records the seed (20261102), the data checksum, package versions, and wall-clock times.
- **Data audit:** [`docs/data_report_d0.md`](docs/data_report_d0.md) and [`docs/data_decisions.md`](docs/data_decisions.md) (Indonesian).
- **Feature rules:** [`docs/feature_contract.md`](docs/feature_contract.md), enforced by `tests/test_feature_contract.py` and `tests/test_feature_causality.py`.
- **Research plan:** [`docs/research_plan.md`](docs/research_plan.md) (Indonesian).

## Limitations

- One benchmark and one scaffold. The results may not transfer to other scaffolds, other benchmarks, or other cost profiles.
- One seed and one backbone (LightGBM, fixed hyperparameters). The intervals cover sampling of tasks, not training randomness.
- Calibration on other agents gives no recall guarantee on a new agent. In P2 at ρ* = 0.90, rule (d) reaches 0.640 on deepseek-3-2-high and below 0.87 on four more agents.
- Views (ii) and (iii) choose thresholds on the test runs. They measure the value of a rule, not a deployable result.
- The first decision falls at step 3 (k_min). A check at k_min = 5 changed nothing.
- The log measures in the stopped-run analysis come from regex heuristics of the data audit. The statistical tests treat runs as independent, though runs share tasks and agents.
- The recalibration experiment draws one sample of runs per fold, so it does not measure sampling variation.

## References

1. Jimenez, C. E., Yang, J., Wettig, A., Yao, S., Pei, K., Press, O., & Narasimhan, K. (2024). SWE-bench: Can language models resolve real-world GitHub issues? *ICLR*.
2. Yang, J., Jimenez, C. E., Wettig, A., Lieret, K., Yao, S., Narasimhan, K., & Press, O. (2024). SWE-agent: Agent-computer interfaces enable automated software engineering. *NeurIPS*. (mini-SWE-agent: https://github.com/SWE-agent/mini-swe-agent)
3. Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. *NeurIPS*.
4. Duan, N. (1983). Smearing estimate: A nonparametric retransformation method. *Journal of the American Statistical Association*, 78(383), 605-610.
5. Clopper, C. J., & Pearson, E. S. (1934). The use of confidence or fiducial limits illustrated in the case of the binomial. *Biometrika*, 26(4), 404-413.
