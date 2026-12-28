# Frozen ReGAP checkpoints

This package includes the five original `best_model.pt` files and their complete
`metrics.json` files. Each pair belongs with the matching `configs/seed<seed>.json`.
Run the following command from the project root. It requires only the Python
standard library and reads local files without loading any model.

~~~bash
python scripts/verify_weights.py
~~~

| Seed | Training run | Selected epoch |
|---|---|---:|
| 20260331 | RUN-0054-100ep | 91 |
| 20260401 | RUN-0059-100ep | 94 |
| 20260402 | RUN-0060-100ep | 92 |
| 20260403 | RUN-0061-100ep | 85 |
| 20260404 | RUN-0062-100ep | 88 |

## Interpreting the metadata

**Do not use the scores in `metrics.json` for the APR manuscript.** These files
preserve the original training records, including validation scores, `test_loss`
and `test_metrics` from the training-time evaluation. The APR study uses separate
masked station-hours and two inference directions. Use `frozen/main14.csv` for
the archived main results and `docs/EVALUATION.md` for evaluation instructions.

The original training entry point writes to `results/training/` by default.
The training runs used CUDA. On CPU, the original training loop's saved best
epoch can share storage with subsequent parameter updates. This issue does
not affect loading the frozen weights.

## Provenance and scope

The upstream archive identifier is `rky815/ReGAP`, tree
`e9e86d8a7f97a881b296c8e5133ff21b5ccb39a9`. No upstream checkout or download is
needed. `manifest.json` records the original blob identifiers for all 15 files.
SHA-256 checks cover the exact weight bytes and JSON text with CRLF converted
to LF. The verifier restores the upstream line endings when checking the
original blob identifiers.

The original terms remain in force. The MIT notice covers the code. Inclusion
of the original checkpoints and associated records in this migration does
not grant additional rights to the weights, metadata or observational data.
