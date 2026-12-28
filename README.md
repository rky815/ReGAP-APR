# ReGAP for historical PM₂.₅ reconstruction

ReGAP initializes each missing observation from concurrent neighboring stations using inverse distance weighting (IDW). A graph model learns a correction. This repository accompanies *Spatially initialized residual graph learning for reconstructing long gaps in hourly PM₂.₅ observations*.

The study uses the 2024 hourly record from 95 existing stations in Jiangsu, China. Each test case hides PM₂.₅ at specified station-hours. Other pollutants and weather retain their original availability. Inference can use later observations. Applications requiring a real-time estimate need separate evaluation.

## Where to start

| Goal | Entry point |
|---|---|
| Read the archived numbers | [14 scenarios × 13 methods](frozen/main14.csv), [five interior subsets](frozen/interior.csv), [all result files](docs/RESULTS.md) |
| Check data provenance, splits and preprocessing | [Prepared panel and fixed masks](docs/DATA.md) |
| Verify or run the five models | [Original checkpoint pairs](checkpoints/README.md), [two-pass evaluation](docs/EVALUATION.md) |
| Recompute eight classical methods | [Baseline definitions and commands](docs/RESULTS.md#classical-methods) |
| Check supplementary designs | [Alternative locations and multi-station events](docs/RESULTS.md#additional-analyses) |
| Check terms before using the data | [Rights and sources](NOTICE.md) |

The compressed panel, five original weight files, matching configurations and training records are included. There is no dependency on access to the earlier repository. Start from the directory containing this README. Use a fresh environment with Python 3.12. The first three commands require only the standard library.

~~~bash
python scripts/verify_files.py
python scripts/verify_weights.py
python scripts/verify_frozen.py
~~~

Install the numerical dependencies for the target platform. For the original CUDA environment select the matching PyTorch build described in [requirements-core.txt](requirements-core.txt). The following steps verify and extract the panel once, check all mask positions, load the five models, and exercise a small CPU sample.

~~~bash
python -m pip install -r requirements-core.txt
python scripts/prepare_inputs.py --archive data/observations.csv.gz
python scripts/verify_extensions.py
python evaluate.py --check-only
python evaluate.py --smoke-test --device cpu --batch-size 5
~~~

For an already extracted panel use **python scripts/prepare_inputs.py --check-only**. The extracted file is about 129 MiB. Keep local outputs and this file outside any redistribution. To run the full ReGAP evaluation and compare the newly computed tables with the archive, use a new output directory.

~~~bash
python evaluate.py --output results/apr
python -m apr_eval.verify results/apr
~~~

## How to read the results

The earlier protocol had 17 test configurations. This analysis excludes the three strict synchronous-pollutant interruptions of 24, 72 and 168 h. Its **14 masks** comprise three random, ten continuous and one local-event case. The five gap-interior subsets reuse the same held-out positions and model predictions. The alternative-location experiments and simultaneous multi-station experiments are separate checks.

In the paired comparisons, ReGAP had the lowest MAE and RMSE in all ten continuous cases. SPIN led both metrics in all three random cases. In the single local event, Linear24 had the lowest MAE and ReGAP the lowest RMSE. These are system comparisons. The models use different inputs. The advantage does not extend to every auxiliary-data condition.

| ReGAP subset | Mean MAE | Mean RMSE |
|---|---:|---:|
| All 14 | 4.6730 | 6.8411 |
| Continuous 10 | 4.3820 | 6.5138 |
| Random 3 | 3.3540 | 4.9415 |
| Long-gap interiors 5 | 4.6154 | 6.9648 |

Errors are in μg/m³. Each seed is scored separately, then each scenario receives equal weight. The main comparisons use a forward and a reversed 24 h context with the same trained weights, averaging the two estimates where both passes are possible. The final hour uses only the forward pass. [Details and exact denominators](docs/EVALUATION.md).

## Scope

- The provided evaluator recomputes ReGAP from the five original weight sets. The original forward-training code is included for inspection and optional separate use. Training is unnecessary for all verification commands. Training diagnostics inside the original metrics files must not be substituted for the two-pass results.
- The eight classical methods can be rerun. For SPIN, BRITS, SAITS and simplified IGNNK, this package contains archived scores, not their training code or checkpoints. The extension checker verifies archived designs, counts and tables without rerunning those experiments.
- CPU validation covered real inference on a small sample, re-scoring existing predictions across all 95 ReGAP seed/subset rows, and re-evaluating the eight classical methods. No new training, complete neural inference run, resampling or timing study was performed during packaging.
