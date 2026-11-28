# Stress-Testing Simple Graph Features under Controlled Link-Anomaly Injection

HKUST COMP5331, Group 15, Fall 2026

We study how synthetic anomaly generation affects the measured performance of a temporal link detector. The controlled experiment pairs random and activity-matched injection on UCI Messages, using strict pre-timestamp graph features, chronological training/validation/test splits, and a random forest. We test three injection rates (1%, 5%, and 10%), three seeds (42–44), and two feature configurations (H1000 and Combined H).

The course submission includes `COMP5331_Group15_Research_Final_Report.pdf`, the Python source, the input dataset, and selected tables referenced by the presentation. The [project repository](https://github.com/NorthXyRan/HKUST-26-FALL-COMP5331-PROJECT) hosts the complete final experiment artifacts. The report and presentation cite [experiment snapshot `6595f32`](https://github.com/NorthXyRan/HKUST-26-FALL-COMP5331-PROJECT/tree/6595f32eaedb59c5f049882c1207c93f92175b6f).

## Installation and compilation

Use Python 3.11 and run commands from the extracted submission folder or the repository root. The Python source runs without a compile step. The optional `compileall` command checks that the source and tests compile to bytecode.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m compileall -q src tests
```

**Tested environment**

macOS 27.2.1 on Apple silicon (arm64) with Python 3.11.17. The full Git checkout passed 45 unit tests, including the formula-parity check with the pinned upstream extractor.

## Quick example

Generate a pair of labeled anomaly streams from the included UCI Messages data at 1% injection with seed 42. This command runs the injection stage from the preliminary TGF reproduction.

```bash
python -m src.pipeline inject --output work/example_injection --anomaly-percent 1 --seed 42
python -m unittest discover -s tests -p 'test_generators.py' -v
```

The run adds **597 anomalies per condition** to 59,795 original events. It writes `random_injected.tsv.gz`, `activity_matched_injected.tsv.gz`, and `run_config.json` under `work/example_injection/`. Each stream row contains a timestamp, two endpoint IDs, and a label (0 for an original link, 1 for an injected link). The seven generator tests exercise seeded sampling, eligibility, and strict historical access.

## Read the presentation results

R denotes random injection and M denotes activity-matched injection. R→M keeps the random-trained model and its validation-calibrated threshold fixed while changing the test stream. M→M retrains on matched data. AP is average precision, which is stored in columns named `pr_auc`.

| Slides | Table | How to find the result |
| --- | --- | --- |
| 4 | [TGF baseline comparison](results/full_pipeline/5p_seed_42/baseline_comparison.json) | Preliminary reproduction at 5% injection and seed 42. |
| 5–7 | [Controlled protocol](results/final_m2_m4/protocol.json) and [parameter selection](results/final_m2_m4/parameter_selection.csv) | Validation selected a 1,000-event window and 10 activity bins. |
| 8–13 | [Paired effects](results/m3/paired_effects.csv), [seed summary](results/m3/seed_summary.csv), [distances](results/m3/distances.csv), and [distributions](results/m3/distributions.csv) | Average the nine `reduction_pct` values for test, observed history, and window 1000 to obtain the 56.37% activity-error reduction. |
| 14–17, 21 | [Ablation summary](results/final_m5/ablation_summary.csv) | Filter to `omitted_group=none` for the full models. At rate 5 with `combined_H`, AP is 0.6999 (R→R), 0.2832 (R→M), and 0.5567 (M→M). Other rows drop a feature family and retrain. |
| 18 | [Grouped permutation summary](results/final_m5/permutation_seed_summary.csv) | At rate 5 with `combined_H`, R→R, and `pair_history`, the mean AP drop is 0.4907 after shuffling the group. |
| 22 | [Joint M3–M5 summary](results/final_m3_m5/joint_summary.json) | Combines generator diagnostics and feature-family effects. |

The main evaluation calibrates thresholds using validation negatives at a maximum false-positive rate of 1%. The tables also report the observed test false-positive rate. See the [results index](results/README.md) for the layout of the saved outputs.

## Verify and rerun the final experiments

Clone the repository to obtain the saved streams, features, predictions, diagnostics, and manifests. The experiment runners use Git to record the source revision. Use the snapshot cited in the report to reproduce that version.

```bash
git clone https://github.com/NorthXyRan/HKUST-26-FALL-COMP5331-PROJECT.git
cd HKUST-26-FALL-COMP5331-PROJECT
git checkout --detach 6595f32eaedb59c5f049882c1207c93f92175b6f
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run the artifact checks from this checkout. The optional upstream checkout below enables the formula-parity unit test.

```bash
python -m unittest discover -s tests -v
python -m src.final_m3_m5 --verify
```

To regenerate the main comparison (M2/M4), generator diagnostics (M3), and feature analysis (M5), choose fresh output directories. These runs are CPU-intensive. The individual verifiers can check the new M3 and M5 packages.

```bash
python -m src.final_pipeline --output work/reproduced_m2_m4
python -m src.m3 --package results/final_m2_m4 --output work/reproduced_m3
python -m src.final_m5 --input results/final_m2_m4 --output work/reproduced_m5
python -m src.m3_verify work/reproduced_m3
python -m src.final_m5_verify work/reproduced_m5
```

M3 and M5 use the saved M2/M4 inputs to match the report. To analyze a fresh M2/M4 run, point `--package` or `--input` to `work/reproduced_m2_m4`. The M5 report requires the `combined_H` feature set when filtering feature sets. To rebuild the joint evidence from the saved packages, run `python -m src.final_m3_m5 --output work/reproduced_joint`. Exact recorded environments are in the result manifests and `configs/*_environment.txt`. Numerical output can vary with platform and package versions.

## Source files

| File | Purpose |
| --- | --- |
| `src/__init__.py` | Declares the project package. |
| `src/final_pipeline.py` | Runs the controlled M2/M4 experiment, from timestamp splits and anomaly injection to feature extraction, evaluation, and manifests. |
| `src/strict_features.py` | Computes TGF-style graph features using events at earlier timestamps. |
| `src/injection.py` | Reads event data and builds reproducible labeled streams. |
| `src/generators/__init__.py` | Dispatches requests to the selected generator. |
| `src/generators/_common.py` | Implements shared history indexing and edge eligibility checks. |
| `src/generators/random.py` | Samples random eligible new edges. |
| `src/generators/activity_matched.py` | Samples eligible new edges from matching endpoint-activity bins. |
| `src/generators/activity_nearby.py` | Implements the exploratory rank-window candidate-pool generator. |
| `src/m3.py` | Replays frozen streams and computes generator diagnostics. |
| `src/m3_history.py` | Tracks historical activity, neighborhood, and timing statistics. |
| `src/m3_report.py` | Creates diagnostic figures and the M3 report. |
| `src/m3_verify.py` | Checks M3 artifact hashes, row alignment, and recomputed summaries. |
| `src/final_m5.py` | Runs final retrained ablations, grouped permutation importance, and baseline agreement checks. |
| `src/final_m5_report.py` | Renders the final M5 report and comparison figure. |
| `src/final_m5_verify.py` | Checks final M5 inputs, output integrity, and numerical relationships. |
| `src/final_m3_m5.py` | Joins and verifies M3 and M5 evidence under the shared protocol. |
| `src/pipeline.py` | Provides the staged preliminary injection, upstream extraction, and evaluation CLI. |
| `src/features.py` | Wraps the pinned upstream TGF extractor and defines shared feature constants. |
| `src/evaluation.py` | Implements paired train/test evaluation helpers for the preliminary workflow. |
| `src/modeling.py` | Provides fitting, training balance, and metric helpers for preliminary runs. |
| `src/diagnostics.py` | Compares generated and reference links under strict historical access. |
| `src/baseline_comparison.py` | Compares preliminary random-to-random results with the published TGF baseline. |
| `src/ablation.py` | Implements preliminary feature-family removal and evaluation. |
| `src/m5.py` | Runs the preliminary seed-42 feature audit, ablation, and permutation workflow. |
| `src/m5_report.py` | Renders preliminary M5 tables and figures. |
| `src/m5_verify.py` | Audits saved preliminary M5 output. |

| Test file | Purpose |
| --- | --- |
| `tests/test_generators.py` | Checks novelty, eligibility, seeded sampling, and rolling history for the generators. |
| `tests/test_final_pipeline.py` | Checks timestamp isolation, feature formulas, paired splits, and threshold calibration. |
| `tests/test_final_artifacts.py` | Validates the saved M2/M4 package, including hashes, aligned references, splits, and metrics. |
| `tests/test_m3.py` | Checks history counters, timestamp boundaries, replay, and diagnostic summaries. |
| `tests/test_final_m5.py` | Checks the saved predictor matrix, feature groups, grouped permutations, and drift rules. |
| `tests/test_m3_m5_integration.py` | Checks the saved packages' shared protocol and joint evidence. |
| `tests/test_m5.py` | Checks grouping, chronological splitting, fitting, and permutations for the preliminary analysis. |

`configs/` contains the feature-group definitions, preliminary protocol settings, and recorded dependency versions. The full test discovery command uses the frozen artifacts from the Git checkout.

## Data and upstream code

The included **UCI Messages** stream has 59,795 preprocessed events at `data/UnipartiteNetworks/opsahl-ucsocial/ucimessages.txt`. The dataset is catalogued by [KONECT](https://konect.cc/networks/opsahl-ucsocial/) and its input hash is recorded in the final protocol.

Latapy and Rajeh's Trivial Graph Features (TGF) implementation supplies the preliminary reproduction and serves as a formula reference for the group's independent strict-history extractor. To enable the preliminary feature extraction and upstream formula-parity test, set up the pinned [upstream TGF checkout](https://github.com/StephanyRajeh/TGF/tree/af9d575e07c7bc3fd0b4a0b8d0249e7cdd2eb88b) at the project root.

```bash
git clone --filter=blob:none --no-checkout https://github.com/StephanyRajeh/TGF.git TGF
git -C TGF sparse-checkout set 3-FeatureGeneration
git -C TGF checkout --detach af9d575e07c7bc3fd0b4a0b8d0249e7cdd2eb88b
```

See [PIPELINE.md](PIPELINE.md) for the preliminary extraction, evaluation, and paper-comparison commands.
