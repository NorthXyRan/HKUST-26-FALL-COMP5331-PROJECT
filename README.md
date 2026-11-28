# Stress-Testing Simple Graph Features under Controlled Link-Anomaly Injection

HKUST COMP5331, Group 15, Fall 2026

We study how the choice of synthetic anomaly generator changes the evaluation of a link detector. Starting from the same UCI Messages stream, we compare random injection with activity-matched injection. We use a random forest with historical graph features and chronological training, validation, and test splits. The comparison covers three injection rates (1%, 5%, and 10%), three seeds (42–44), and two feature configurations (H1000 and Combined H).

The slides cite [experiment snapshot `6595f32`](https://github.com/NorthXyRan/HKUST-26-FALL-COMP5331-PROJECT/tree/6595f32eaedb59c5f049882c1207c93f92175b6f). The archive includes the source, input data and selected result tables. The snapshot preserves the full generated streams, feature tables, predictions, diagnostics, and integrity manifests. The [Chinese project walkthrough](https://github.com/NorthXyRan/HKUST-26-FALL-COMP5331-PROJECT/blob/6595f32eaedb59c5f049882c1207c93f92175b6f/docs/BEGINNER_RESEARCH_GUIDE_CN.md) explains the experiment from the original messages through the M5 analysis.

## Setup and quick example

The project source is Python and requires no separate compilation step. Install Python 3.11 and run these commands from the extracted submission directory or repository root. Use Git for the full experiment workflow, which records the checkout revision in the output manifests.

The quick example was tested on **macOS arm64 with Python 3.11.15**. The full repository's [recorded artifact validation](https://github.com/NorthXyRan/HKUST-26-FALL-COMP5331-PROJECT/blob/6595f32eaedb59c5f049882c1207c93f92175b6f/results/final_m3_m5_validation/REPORT_CN.md) used Python 3.11.18 and records the package versions and checks.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -p test_generators.py -v
```

The example runs seven small generator checks using synthetic inputs. It checks seeded sampling, eligibility constraints, and strict historical access. A successful run ends with `Ran 7 tests` and `OK`.

## Read the presentation results

R denotes random injection and M denotes activity-matched injection. In R→M, the random-trained model and its validation-calibrated threshold are held fixed while the test stream changes. M→M retrains on matched data and tests on that same matched stream. AP denotes average precision. The saved column names use `pr_auc` for AP.

| Slides | Table included in the archive | How to find the result |
| --- | --- | --- |
| 4 | `results/full_pipeline/5p_seed_42/baseline_comparison.json` | Original TGF reproduction at 5% injection and seed 42. This is the preliminary reproduction. |
| 5–7 | `results/final_m2_m4/protocol.json` and `parameter_selection.csv` in the same directory | Final controlled protocol and the validation search that selected a 1,000-event window and 10 activity bins. |
| 8–13 | `results/m3/paired_effects.csv`, `seed_summary.csv`, `distances.csv`, and `distributions.csv` in the same directory | For the 56.37% activity-error reduction, average the nine `reduction_pct` values for test, observed history and window 1000. The distance and distribution tables include the structural diagnostics and timing missingness. |
| 14–17, 21 | `results/final_m5/ablation_summary.csv` | Use `omitted_group=none` for the full models. At rate 5 with `combined_H`, AP is 0.6999 (R→R), 0.2832 (R→M), and 0.5567 (M→M). Other rows drop a feature family and retrain the model. |
| 18 | `results/final_m5/permutation_seed_summary.csv` | At rate 5 with `combined_H`, R→R and `pair_history`, the mean AP drop is 0.4907. The same fitted model is scored before and after the group is shuffled. |
| 22 | `results/final_m3_m5/joint_summary.json` | Summary of the joint M3–M5 evidence. The full hash and artifact checks run from the pinned GitHub checkout. |

The main evaluation calibrates thresholds on validation data with a false-positive rate at most 1%. The observed test false-positive rate can differ. The full M5 model summaries are from the same environment as the ablations. The frozen M2/M4 package supplies the inputs and earlier reference metrics, with numerical drift checked separately.

## Verify or rerun the full experiment

Clone the repository to obtain the full saved result packages, then check out the version used in the slides:

```bash
git clone https://github.com/NorthXyRan/HKUST-26-FALL-COMP5331-PROJECT.git
cd HKUST-26-FALL-COMP5331-PROJECT
git checkout --detach 6595f32eaedb59c5f049882c1207c93f92175b6f
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r configs/m3_environment.txt
```

From that checkout, verify the saved outputs:

```bash
python -m src.m3_verify results/m3
python -m src.final_m5_verify results/final_m5
python -m src.final_m3_m5 --verify --output results/final_m3_m5
```

To rerun the experiments, choose new output directories. Run the main experiment first, then use its output as the input for the M3 diagnostics and M5 feature analysis. These runs are CPU-intensive. Numerical outputs can vary across platforms and dependency versions.

```bash
python -m src.final_pipeline --output results/reproduced_m2_m4
python -m src.m3 --package results/reproduced_m2_m4 --output results/reproduced_m3
python -m src.final_m5 --input results/reproduced_m2_m4 --output results/reproduced_m5
python -m src.m3_verify results/reproduced_m3
python -m src.final_m5_verify results/reproduced_m5
```

The joint verifier above checks the frozen packages at their original paths. The per-stage verifiers also accept fresh outputs as shown. To rerun only M3 or M5 against the saved inputs, set `--package` or `--input` to `results/final_m2_m4` and keep the fresh output directories.

## Source files

| File | Purpose |
| --- | --- |
| `src/__init__.py` | Initializes the project package. |
| `src/final_pipeline.py` | Builds chronological splits, injects anomalies, extracts features, trains and evaluates the detector, and saves the canonical M2/M4 package. |
| `src/strict_features.py` | Computes graph features from strictly prior timestamps. |
| `src/injection.py` | Reads events and constructs reproducible labeled anomaly streams. |
| `src/generators/__init__.py` | Exposes the generator dispatch interface. |
| `src/generators/_common.py` | Implements shared history indexing and edge eligibility helpers. |
| `src/generators/random.py` | Samples random eligible new edges. |
| `src/generators/activity_matched.py` | Samples eligible new edges using endpoint activity bins. |
| `src/generators/activity_nearby.py` | Implements the exploratory rank-pool generator. |
| `src/m3.py` | Replays frozen streams and calculates generator diagnostics. |
| `src/m3_history.py` | Tracks historical activity, neighborhood and timing statistics for M3. |
| `src/m3_report.py` | Produces M3 figures and the descriptive report. |
| `src/m3_verify.py` | Checks M3 inputs, artifacts, and numerical summaries. |
| `src/final_m5.py` | Runs retrained ablations, grouped permutation importance, and baseline checks. |
| `src/final_m5_report.py` | Builds the final M5 tables, report, and figure. |
| `src/final_m5_verify.py` | Checks M5 manifests, run coverage, and reported effects. |
| `src/final_m3_m5.py` | Joins and verifies the M3 and M5 evidence for the shared protocol. |
| `src/pipeline.py` | Runs the preliminary reproduction through staged injection, feature extraction, and evaluation. |
| `src/features.py` | Wraps the pinned upstream extractor for the preliminary reproduction and defines shared feature constants. |
| `src/evaluation.py` | Evaluates the three train/test settings in the earlier pipeline. |
| `src/modeling.py` | Provides shared classifier fitting and metric helpers for earlier runs. |
| `src/diagnostics.py` | Compares generated and reference links in the earlier diagnostics. |
| `src/baseline_comparison.py` | Compares preliminary run results against the published baseline. |
| `src/ablation.py` | Implements the earlier feature-family removal utilities. |
| `src/m5.py` | Runs the preliminary seed-42 feature analysis. |
| `src/m5_report.py` | Renders preliminary M5 tables from saved runs. |
| `src/m5_verify.py` | Checks saved preliminary M5 results. |

`configs/` holds feature groups, reproduction settings, and environment pins. `tests/` in the full checkout also covers feature formulas, frozen artifacts, diagnostics, and the joint M3–M5 checks.

## Data and upstream attribution

The input is the preprocessed, 59,795-event UCI Messages dataset at `data/UnipartiteNetworks/opsahl-ucsocial/ucimessages.txt`. The dataset is catalogued by [KONECT](https://konect.cc/networks/opsahl-ucsocial/). The frozen protocol records the input SHA-256.

The preliminary reproduction uses [Stephany Rajeh's upstream TGF code](https://github.com/StephanyRajeh/TGF/tree/af9d575e07c7bc3fd0b4a0b8d0249e7cdd2eb88b), pinned at `af9d575e07c7bc3fd0b4a0b8d0249e7cdd2eb88b`. The final controlled experiment uses our independent, strict-history implementation of TGF-style features. See the [preliminary reproduction instructions](https://github.com/NorthXyRan/HKUST-26-FALL-COMP5331-PROJECT/blob/6595f32eaedb59c5f049882c1207c93f92175b6f/PIPELINE.md) for the optional upstream checkout and commands.

This experiment measures controlled synthetic anomalies on one communication dataset and one detector family. M3 diagnostics describe the generated links. M5 measures the effect of feature removal or shuffling on this detector.
