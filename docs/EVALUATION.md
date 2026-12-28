# Reproducing the two-pass ReGAP results

The evaluator restores **historical** hourly PM₂.₅ at existing stations. It uses later observations during the reverse pass. It evaluates the 14 fixed PM₂.₅ masks and five subsets of their long gaps. It does not train models, select checkpoints or fit baselines.

## Run from the repository root

Use Python 3.12 with the packages in `requirements-core.txt`. Check the conditions in [the data notes](DATA.md). Verify the [five bundled checkpoints](../checkpoints/README.md) with scripts/verify_weights.py and extract the bundled panel with scripts/prepare_inputs.py --archive data/observations.csv.gz. Then run the following commands.

~~~bash
python evaluate.py --check-only
python evaluate.py --smoke-test --device cpu --batch-size 5
python evaluate.py --output results/apr
python -m apr_eval.verify results/apr
~~~

The first command checks the uncompressed panel digest, seed configurations, model weights, inference settings, mask axes, and station-hour pairings. It loads the weights without making predictions. The second runs the small check described below. Both leave the results directory untouched. The third evaluates every test hour with all five models. The last reads the output tables and compares them with the frozen summaries. It uses Python's standard library.

The default input locations are `data/observations.csv`, `data/masks`, `configs` and `checkpoints`. Use `--data`, `--masks`, `--configs` and `--checkpoints` to specify other locations for the same assets. Use a fresh or empty directory for `--output`. The default is `results/apr`. The default batch size is 32 test hours. Smaller batches reduce peak memory. Device selection uses CUDA when available and otherwise CPU. Use `--device cpu` or `--device cuda` to choose explicitly.

## What the evaluator does

1. **Frozen models.** Each original 100-epoch run learned a forward residual on 24-hour sequences. The five configurations use the data through 31 August 2024 for training and September–October for validation. Validation selected the checkpoints at epochs 91, 94, 92, 85 and 88 in seed order 20260331, 20260401, 20260402, 20260403 and 20260404. Original training and its diagnostics are separate from this evaluation. Both passes here use the same frozen parameters for each seed.
2. **Availability.** Training-period normalization retains the original preprocessing, including prefilling of auxiliary variables. At inference, original flags zero out unavailable standardized dynamic values and unavailable raw wind components. For each scenario, the evaluator removes hidden PM₂.₅ values and their availability flags before building either window and the current-hour inputs. The other pollutants and weather retain their original availability, including for the five- and ten-station masks. A full-station loss of all pollutants would pose a different problem.
3. **Rolling windows.** At time `t` the past pass runs from `t−24` to `t−1`, the future pass from `t+24` back to `t+1`. The recurrent input excludes `t`. The first test targets can use 31 October. Beyond 31 December the reverse sequence receives leading rows with zero dynamic values, observation flags and raw wind, retaining the static station coordinates. When no later hour exists, the evaluator uses the forward prediction alone. Out-of-window gap extension is zero for both directions.
4. **Current hour.** IDW uses all visible other stations at `t` with inverse squared distance weights and zero self-weight. An empty denominator falls back to the station's training median, then the median of station medians if needed. The neural branch also receives visible current-hour PM₂.₅ and its flags with self-aggregation disabled. The gate uses the directional gap and the fraction of the other 94 stations reporting PM₂.₅. Each prediction is the anchor plus the gated residual. The two directional estimates are averaged point by point **within each seed**.
5. **Paired targets.** Each scored cell must have both an artificial holdout and an original PM₂.₅ observation. The [mask table](DATA.md#fixed-arrays-and-scoring) gives the exact denominators. The five interior subsets require both 24-hour sides entirely inside the test period and no visible local PM₂.₅ on either side. They reuse predictions from the original masks. They add no new holdouts. The evaluator compares SHA-256 digests of C-order uint8 masks to `apr_eval/pairing.json` before inference.
6. **Scoring.** MAE and RMSE are computed independently for each seed over the same station-hours, in μg/m³. RMSE takes the square root before averaging over seeds. The reported values are means of five scores. The MAE standard deviation uses denominator four. Aggregates give each scenario equal weight. The ten continuous scenarios comprise five block lengths, three interruptions and two full-test PM₂.₅ masks. The local-event case contributes only to the all-scenario average.

ReGAP uses auxiliary variables that some baselines lack. The comparison concerns the evaluated systems. It cannot by itself isolate the contribution of their architectures.

## Files and checks

| File | Contents |
|---|---|
| `per_seed.csv` | 95 rows covering 14 full scenarios and 5 interiors for each of 5 seeds |
| `scenarios.csv` | 19 rows with paired sample size, mean MAE, sample SD of MAE and mean RMSE |
| `summary.csv` | Four equally weighted scenario averages |

Add `--save-predictions` to the full evaluation to save local `predictions/<scenario>.npz` files. Each contains `seeds`, `prediction` with shape (5, n), `index` with n zero-based flattened positions in the 1,464 × 95 test grid and `interior` with n boolean flags. Recover hour and station indices with `divmod(index, 95)`. Cases outside the five interior analyses have all flags false. These files omit truth values. Keep them local.

`python -m apr_eval.verify` checks all 95 seed rows for consistent counts, means and sample deviations. The 122 comparisons to archived values cover 14 main MAEs, RMSEs and MAE deviations, 70 seed-specific main MAEs and five interior MAEs and RMSEs. They use `frozen/main14.csv`, `frozen/main14_neural_seed_stats.csv` and `frozen/interior.csv`. The default absolute tolerance of 0.0001 μg/m³ is adjustable with `--atol`. The archived evaluation used PyTorch 2.6.0+cu124. Device, library and batch differences can affect final digits.

| Frozen group | MAE | RMSE |
|---|---:|---:|
| All 14 | 4.6730 | 6.8411 |
| Continuous 10 | 4.3820 | 6.5138 |
| Random 3 | 3.3540 | 4.9415 |
| Interiors 5 | 4.6154 | 6.9648 |

## Release validation

The smoke test replaces hidden raw and standardized PM₂.₅ values with extreme numbers and checks that all resulting model inputs remain identical. It also runs the five weights at 13 selected hours per mask for `point_5`, `block_72h` and `leave_station_out_5stations`, including both year-end and test-start boundaries. The local CPU check used PyTorch 2.15.0 and batches of five hours. Its 2,365 paired seed-by-station-hour predictions differed from the archived CUDA estimates by at most 0.0000191 μg/m³.

Separately, re-scoring the archived prediction arrays reproduced all 95 seed-specific MAEs and RMSEs within 10⁻¹¹ μg/m³. Those arrays are outside this package. This release check used a small inference sample and a complete scoring replay. It did not rerun the entire neural evaluation or retrain any model.
