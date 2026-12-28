# Frozen results and protocol guide

Files below reside in [frozen/](../frozen/). They retain the recorded precision. MAE and RMSE are in μg/m³. Counts refer to held-out station-hours with a real observed target. The same station-hour can occur in more than one scenario. The estimates concern this 2024 Jiangsu panel, masks and trained models.

## Main analysis

- **main14.csv** contains 182 rows. The field *key* matches a stored mask. Rank columns order unrounded errors from low to high. Identical values can occupy adjacent ranks, as for the two nearest-observation rules in the 12 h block case.
- **main14_neural_seed_stats.csv** contains 70 rows, one per case and network. The last five columns give individual MAEs. The SD uses four degrees of freedom. The five-seed RMSE is the average of five RMSEs. It cannot be derived from the MAEs.
- **interior.csv** records five cases with both full 24 h windows inside the test period. Of the eligible held-out points, *n* have no visible local PM₂.₅ in either window. These five subsets sum to 75,562 station-hours. The paired MAE difference is comparator minus ReGAP. The archived 95% intervals use 5,000 synchronized circular calendar block draws with 7-day blocks. The 7.96% reduction compares the equally weighted ReGAP MAE with the mean of each scenario's lowest MAE among SPIN, IDW and Linear24.
- **interior_spatial_heterogeneity.csv** stratifies these positions by population variance among visible stations at the target hour. Each stratum's percent reduction uses the ratio of two equal-weight mean MAEs. The accompanying intervals apply to paired absolute differences.
- **interior_variants.csv** separates a visible local observation on one side (*one*) from no local observation on either side (*core*). The variants change a frozen input or component. The no_current variant removes the concurrent neighbor channel while retaining the IDW estimate. Other changes remove wind weighting, equalize propagation weights or bypass the residual gate. Effects can vary by scenario.
- **auxiliary_retention.csv** describes three draws per interior case. In the variant table, partial averages those three draws. Six represents simultaneous loss of all six pollutants at affected stations. Mean interior MAEs were 4.62 under original availability, 6.33 with partial loss and 6.74 with synchronous loss, compared with 5.03 for IDW. These availability checks do not add main scenarios.

## Classical methods

After [preparing the panel](DATA.md), run the following from the project root. The output CSV must be new. The default file is results/classical_all.csv for this command.

~~~bash
python -m pip install -r requirements-baselines.txt
python scripts/classical.py --mode all
~~~

Use **--mode fast** for the seven methods requiring only NumPy and pandas, or **--mode kriging** for ordinary kriging alone. The script compares both errors for each method and mask with the archive, with an absolute tolerance of 0.00001 μg/m³.

| Archive label | Inputs and rule |
|---|---|
| mean_fill | Target station's training mean |
| LOCF | Two ends. Use the nearest PM₂.₅ on each side within 24 h, substituting the training median for a missing side, then average. Only the past contributes in the final hour. |
| available | Average available ends, use one if that is all that is available, otherwise use the training median |
| linear24 | Interpolate by elapsed time when both ends are visible within 24 h, otherwise use the training median |
| idw | Use contemporaneous observed PM₂.₅ at other stations with inverse squared great-circle distance |
| neighbor_mean | Use the unweighted mean across contemporaneous visible stations |
| kriging | Ordinary kriging using an hourly linear variogram. Use planar IDW when there are fewer than three sites or the solver fails. If no site is visible, use the training median. |
| LR | Use local NO₂, CO, SO₂ and O₃. Use the current observation when available, otherwise the closest within each 24 h direction, then training medians. Average the directional estimates, except at the last hour. Coefficients are frozen from 534,105 complete training examples. |

All other neural systems use PM₂.₅ as their pollutant input. SPIN also uses graph and calendar features. SPIN, BRITS and SAITS include a target-time position after 24 context hours. BRITS and SAITS used PyPOTS 1.5. Simplified IGNNK uses a geographic graph and 24 h per direction. ReGAP can use additional pollutants and weather. Identical held-out positions do not establish that any difference is due to network architecture alone.

## Additional analyses

- **alternative_locations.csv** gives 16 full configurations with four methods. Four additional subsets (*new_only*) exclude station-hours shared with the corresponding original interruption mask. The fixed masks are in data/extensions/alternative_masks.npz.
- **multistation.csv** covers nearby and dispersed sets of three or five stations for 24 or 72 h. Thirty paired events define three batches per configuration in data/extensions/multistation_events.json. The eight configurations × thirteen methods give 104 rows. Run **python scripts/verify_extensions.py** with the extracted panel to verify locations, original availability, distances, counts and archived results. Without the panel the script checks only the supplied arrays, event definitions and numerical records.
- **monthly.csv** preserves the 10-case monthly mean MAEs and win counts at the available precision. **block_sensitivity.csv** preserves the paired confidence intervals across these cases with block lengths of 3, 7 and 14 days. These are existing aggregates. Individual month-by-case scores are unavailable here.
- **continuous_hourly_threshold_metrics.csv** reports ten continuous cases and their equal-weight mean. The six classes use breakpoints of 35, 75, 115, 150 and 250 μg/m³. The 75 μg/m³ hourly threshold is a reconstruction diagnostic. It cannot establish daily regulatory compliance. SPIN has the lower mean false-negative rate.
- **gap_feature_forward.csv** is a separate six-case forward-training ablation. Its reductions do not measure the effect of removing inputs during two-pass evaluation.
- **inference_efficiency.csv** contains hardware-specific timings for a 360-point workload on one RTX 3070 with PyTorch 2.5.1 and CUDA 12.1. Each seed had two warm-ups and five timed runs. The main SPIN timing used mixed precision, other networks used FP32, and SPIN_FP32 is a sensitivity check. CPU IDW is a separate reference. The table does not predict performance on other systems.

The frozen verifier checks arithmetical consistency, scopes and selected reported values. It does not rerun third-party neural systems, bootstrap intervals, ablations or timing tests.
