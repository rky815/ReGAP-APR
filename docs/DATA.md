# Study panel and fixed PM₂.₅ masks

The bundled `data/observations.csv.gz` contains the prepared Jiangsu hourly panel for 2024, version 2. It is a byte-for-byte copy of the same file in the [upstream ReGAP repository](https://github.com/rky815/ReGAP). The package also provides the APR artificial masks, their station and time axes, and an offline verifier.

**Data rights.** The software license covers code only. This copy grants no additional rights to use or redistribute air-quality observations or meteorological data. The underlying providers' terms continue to apply. The study records do not establish a separate redistribution license for the panel.

## Offline preparation

Run these commands from the repository root with Python 3.12, NumPy and pandas. No download, training, inference or GPU is involved.

```bash
python scripts/prepare_inputs.py --masks-only
python scripts/prepare_inputs.py --archive data/observations.csv.gz --check-only
python scripts/prepare_inputs.py --archive data/observations.csv.gz
python scripts/prepare_inputs.py --check-only
```

The first command checks the packaged arrays and all five model configurations without observations. The second verifies the archive in memory without writing a CSV. The third creates `data/observations.csv`. The last checks the installed file. Use `--output /path/to/observations.csv` to select another destination or verify an existing CSV there. The verifier refuses to replace an existing file. Keep the extracted CSV local. The compressed copy is sufficient for migration.

| Study artifact | Bytes | SHA-256 |
|---|---:|---|
| Original `observations.csv.gz` | 18,811,453 | `165b3a5947b7e4032c41dd314e023b56509155e3744afa640d6f830943a65a8b` |
| Extracted `observations.csv` | 135,140,736 | `5c129ee133fdc22db58d56ebb190a57ea934287c532e039615352013df5a2043` |

The verifier checks the uncompressed bytes and also checks the compressed digest when using the bundled archive. Re-saving the CSV can alter its encoding, line endings, order or precision and will invalidate the checksum. The same CSV is called `jiangsu_2024_model_dataset_v2.csv` in the original experiments. The recorded upstream tree is `e9e86d8a7f97a881b296c8e5133ff21b5ccb39a9`. The Git blob identifier for `data/observations.csv.gz` is `678064f0ab50763097f8cd89af6db21d5a5c4227`.

## Sources and preprocessing

- **Air quality.** The study used 2024 hourly [China National Ambient Air Quality Monitoring Network](https://www.cnemc.cn/sssj/) records for 95 existing stations in 13 Jiangsu cities. The link identifies the network. The original acquisition channel for the historical CSV was not recorded.
- **Weather.** [ERA5](https://doi.org/10.1002/qj.3803) was queried at station coordinates through the [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api) ([software reference](https://doi.org/10.5281/zenodo.7970649)), using `models=era5`, `timezone=Asia/Shanghai` and wind speed in m/s. Variables were 2 m temperature and relative humidity, surface pressure, and 10 m wind speed and direction. Records were joined by station code and local hour. The project performed no additional spatial interpolation.
- **Grid and validity.** Source hours 1–24 were converted to 00–23. For duplicate station-hours, the row with the most available dynamic variables was retained. Records were aligned to all 8,784 hours of 2024 at each station. Negative pollutant concentrations, relative humidity outside 0–100%, nonpositive pressure, negative wind speed and wind direction outside 0–360° were marked missing. Original availability flags were saved before any filling.
- **Auxiliary values.** PM₂.₅ gaps remained empty. The ten auxiliary series were prepared separately within each time split and station. Internal linear interpolation filled up to the first three positions in each gap. Remaining runs of 4–24 h used forward fill, then backward fill and a daily mean if needed. Remaining missing values used the station-month median followed by the split-wide median for that variable. Auxiliary prefilling can use later values within its split. The original training procedure retained these prefilled values with their availability flags.
- **APR evaluation.** The frozen training statistics are based on the training period. After standardization, the bidirectional ReGAP evaluator zeros unavailable dynamic inputs according to the original flags, including any prefilled values. It then hides the scenario's PM₂.₅ values and their flags before constructing model inputs. The other pollutants and weather retain their original availability. See `apr_eval/engine.py` and `regap/data.py`.

The CSV is UTF-8 with a byte-order mark, sorted by `Code` and then `Time`. It contains station identifiers and coordinates (`Code, SiteName, City, Lat, Lon`), `Split, Time, Year, Month, Day, Hour`, eleven dynamic columns (`PM2p5, PM10, O3_1h, NO2, CO, SO2, temperature, humidity, pressure, wind_speed, wind_direction`) and one `_observed_mask` column per dynamic variable. A flag of 1 indicates an original observation. The PM₂.₅ unit is μg/m³.

| Split | Inclusive 2024 dates | Hours per station | Station-hours | Original PM₂.₅ |
|---|---|---:|---:|---:|
| train | Jan 1 – Aug 31 | 5,856 | 556,320 | 547,612 |
| val | Sep 1 – Oct 31 | 1,464 | 139,080 | 135,988 |
| test | Nov 1 – Dec 31 | 1,464 | 139,080 | 136,723 |
| Total | Jan 1 – Dec 31 | 8,784 | 834,480 | 820,323 |

## Fixed arrays and scoring

Each file in `data/masks/` uses its own split's time axis and the same sorted station codes. The two `*_masks_pm25.npz` archives contain only boolean artificial masks in **hour × station** order, each shaped `(1464, 95)`. Each `True` hides one PM₂.₅ position. The matching `*_masks_metadata.json` files list axes, seeds, counts and SHA-256 digests of the C-order uint8 arrays. The field `source_npz_sha256` identifies the original archive before filtering. The release omits the original availability array. Reconstruct it from `PM2p5_observed_mask` in the extracted panel.

- **Validation.** The nine fixed arrays use mask seed 20260401. The five model configurations select four block and two interruption arrays. The training code adds a separate synthetic validation mask with seed 999001. The three point masks remain available for validation. Mask seeds and model initialization seeds serve different purposes.
- **Test.** The retained arrays are exact subsets of the frozen study masks. Reuse them as supplied. The base mask seed was 20260331. Random points were sampled from observed positions without replacement. Blocks and interruptions used fully observed, nonoverlapping runs with up to ten or three segments per station, respectively. For each long-term setting, five or ten stations were sampled from the highest-coverage candidates (three times the requested count). The two long-term settings hide only PM₂.₅ in APR, even though earlier metadata labeled them as multi-pollutant outages. The stored mask positions are unchanged.
- **Local pollution events.** The target's rise above its minimum in the previous three hours exceeded its station-specific training-period 95th percentile. A rise required four consecutive original observations, including the target hour. Among the eight nearest stations, at least three had to have valid rises and their mean rise had to be below half the local rise. These events form one separate test scenario.

Scoring uses `hidden & observed`. Visibility uses `observed & ~hidden`. Interior evaluation uses the original scenario masks at the same station-hours for each method. A scored position qualifies only when both 24-hour sides lie entirely inside the test period and neither side contains visible local PM₂.₅. This excludes the first and last 24 test hours. The 75,562 interior scores are summed across five scenarios, with no deduplication across scenarios. A dash means the scenario is outside this five-scenario analysis. The verifier checks both counts and station-hour digests against `apr_eval/pairing.json`.

| Test mask | Hidden | Scored | Interior |
|---|---:|---:|---:|
| point_5 | 6,836 | 6,836 | — |
| point_10 | 13,672 | 13,672 | — |
| point_20 | 27,344 | 27,344 | — |
| block_6h | 5,700 | 5,700 | — |
| block_12h | 11,400 | 11,400 | — |
| block_24h | 22,800 | 22,800 | — |
| block_48h | 45,600 | 45,600 | — |
| block_72h | 66,888 | 66,888 | 22,817 |
| outage_24h | 6,840 | 6,840 | — |
| outage_72h | 20,520 | 20,520 | 6,868 |
| outage_168h | 34,608 | 34,608 | 24,781 |
| leave_station_out_5stations | 7,320 | 7,276 | 7,036 |
| leave_station_out_10stations | 14,640 | 14,538 | 14,060 |
| local_event | 2,760 | 2,760 | — |
