# Radio signal-strength pipeline: physics vs ML vs hybrid

A small, end-to-end data pipeline for LTE drive-test measurements:

```
raw CSVs ──ingest + validate──▶ SQLite ──SQL feature queries──▶ feature table
         ──spatial-block cross-validation──▶ physics / ML / hybrid models ──▶ RMSE + figures
```

It predicts **received signal strength (RSRP, dBm)** and compares three models:

| model | idea |
|---|---|
| **physics** | log-distance path loss, `RSRP = A − 10·n·log10(d)`, with `A` and the exponent `n` fitted per cell by least squares |
| **ML** | gradient-boosted trees (scikit-learn `HistGradientBoostingRegressor`) on distance, frequency, direction and position |
| **hybrid** | physics model + the same gradient-boosting model trained only on the **residual** the physics model leaves |

Models are scored on **held-out spatial blocks** (150 m × 150 m), not random rows, so a model is
always tested on streets it has never seen.

**Headline (real DTU drive-test data, spatial-block CV):** physics 9.8 dB RMSE, gradient boosting 5.7 dB,
hybrid 5.8 dB. Learning from data cuts the error by about 40 % against the fitted path-loss model, and a naive
random-row split would have reported half the true error (2.9 dB).

## Data

**Real data (main target):** *Mobile Communication System Measurements and Satellite Images*,
J. Thrane and H. L. Christiansen, Technical University of Denmark, IEEE DataPort, 2019,
[doi:10.21227/1xf4-eg98](https://doi.org/10.21227/1xf4-eg98), licence **CC BY 4.0**.
LTE-A drive-test measurements (RSRP, RSRQ, SINR, RSSI) around the DTU campus in Lyngby from three cells
(PCI 64 and 65 at 811 MHz, PCI 302 at 2630 MHz), with position and distance to the serving cell.
Used in Thrane, Zibar & Christiansen, "Model-aided deep learning method for path loss prediction in
mobile communication systems at 2.6 GHz", *IEEE Access* 8 (2020),
[doi:10.1109/ACCESS.2020.2964103](https://doi.org/10.1109/ACCESS.2020.2964103).

The files sit behind a free IEEE login, so they are **not** committed here. To use them:

1. Download `feature_matrix.csv` and `output_matrix.csv` (the satellite images are not needed).
2. Put them in `data/raw/dtu/`.
3. Run `python -m rsp.run --source dtu`.

**Synthetic data (fallback and CI):** `src/rsp/synth.py` writes files with the same columns as the DTU set,
so the same ingest code runs on both. The synthetic "truth" is made deliberately richer than the physics
baseline: 3GPP TR 38.901 Urban Macro NLOS path loss, a 3GPP sector antenna pattern, 6 dB spatially
correlated shadowing and 2 dB residual fading. **Synthetic results say nothing about real networks;**
they only show that the pipeline and evaluation work.

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .

python -m rsp.run --source synthetic      # whole pipeline, ~30 s
python -m rsp.run --source dtu            # after downloading the DTU files
pytest -v                                 # 15 unit tests
```

Outputs go to `results/<source>/`: `rmse_table.csv`, `cv_scores.csv`, `ingest_report.json`,
`cell_summary.csv`, `error_by_distance.csv`, `learning_curve.csv` and `figures/`.

## Database schema

```
cells                                   measurements
─────────────────────────               ──────────────────────────────────────
cell_id   INTEGER PK  ◀──────────────── cell_id    INTEGER FK → cells
freq_mhz  REAL                          meas_id    INTEGER PK
site_lat  REAL  (estimated, SQL)        lat, lon   REAL
site_lon  REAL  (estimated, SQL)        dist_m, dx_m, dy_m   REAL
description TEXT                        rsrp_dbm (CHECK −160…−20), rsrq_db, sinr_db, rssi_dbm, speed_kmh
```

SQL lives in [`src/rsp/sql/`](src/rsp/sql):

* `schema.sql`: tables, foreign key, CHECK constraints and an index.
* `estimate_sites.sql`: an `UPDATE` with correlated subqueries that estimates each cell's position from its measurements.
* `features.sql`: CTEs that project to a metric grid, **bin** samples into 10 m cells, **average power in linear units**
  (mW, not dB) per cell and bin, `JOIN` the cell table for frequency, and compute `log10(d)`, bearing and the hold-out block id.
* `cell_summary.sql`: a per-cell data-quality report (`LEFT JOIN` + `GROUP BY`).

## Results

### Real DTU data (57,586 samples → 57,238 after validation → 3,483 bins of 10 m in 79 blocks)

5-fold cross-validation, mean ± std over folds:

| model | RMSE, spatial-block CV [dB] | RMSE, random-row CV [dB] |
|---|---|---|
| physics (log-distance, per cell) | **9.84 ± 1.73** | 9.27 ± 0.13 |
| ML (gradient boosting) | **5.69 ± 0.69** | 2.90 ± 0.08 |
| hybrid (physics + ML on residual) | **5.76 ± 1.54** | 2.85 ± 0.10 |

Fitted path-loss exponents (all data): n = 2.05 (PCI 64, 811 MHz), 2.96 (PCI 65, 811 MHz), 3.40 (PCI 302, 2630 MHz).

What the numbers say:

* **ML and hybrid beat physics clearly** (5.7 vs 9.8 dB). A single log-distance slope cannot capture the
  antenna pattern, buildings and terrain that a drive route crosses.
* **The random split hides half the error.** On random rows ML scores 2.9 dB; on unseen blocks it scores
  5.7 dB. Neighbouring 10 m bins share their shadowing, so with random rows the model can copy from the
  next bin along the street. The physics model has only two parameters per cell, so it cannot do that,
  and its score barely changes.
* **The hybrid did not beat pure ML overall.** It had lower error in 4 of 5 folds and in 7 of 8 distance
  bins, but it is much worse close to the mast (closest eighth of the bins, 25–190 m: 9.8 vs 6.0 dB). There the log-distance line
  extrapolates to very strong signal, while in reality the receiver sits below the main beam of the antenna.
  Its fold-to-fold spread is also larger. On this data the two are tied.
* **No "hybrid wins when data is scarce" effect.** On the learning curve (training on random subsets of
  whole blocks) the hybrid and ML stay within each other's error bars at every size. With about
  160 training bins, the two-parameter physics model is as good as either (12.5 vs 13.2 and 14.3 dB, ±2–3 dB).

![error vs distance](results/dtu/figures/error_vs_distance.png)
![learning curve](results/dtu/figures/learning_curve.png)
![data and fit](results/dtu/figures/rsrp_vs_distance.png)

### Synthetic data (check that the pipeline works; not evidence about real networks)

12,000 samples → 1,670 bins in 76 blocks. Spatial-block CV: physics 8.80 ± 2.02, ML 5.31 ± 0.74,
hybrid 5.19 ± 0.70 dB. Random-row CV: 8.75, 1.65 and 1.62 dB. Same leakage pattern as the real data.

## Repository layout

```
src/rsp/
  synth.py      synthetic generator (DTU column format)
  ingest.py     load + validate + write SQLite
  sql/*.sql     schema, site estimation, features, summary
  features.py   runs the SQL, returns DataFrames
  physics.py    free-space and log-distance models, bounded LS fit
  models.py     physics / ML / hybrid
  evaluate.py   spatial + random CV, learning curve, figures
  run.py        one-command entry point
tests/          15 pytest tests (schema, validation, known path-loss values, split leakage, end to end)
.github/workflows/tests.yml   CI: tests + an end-to-end synthetic run
```

See [WALKTHROUGH.md](WALKTHROUGH.md) for the reasoning behind each design choice.

## References

* Thrane & Christiansen, DTU LTE drive-test dataset, IEEE DataPort (2019), doi:10.21227/1xf4-eg98, CC BY 4.0.
* Thrane, Zibar & Christiansen, *IEEE Access* 8 (2020), doi:10.1109/ACCESS.2020.2964103.
* T. S. Rappaport, *Wireless Communications: Principles and Practice*, 2nd ed., Prentice Hall (2002), Sec. 4.2 and 4.9, Table 4.2.
* ITU-R Recommendation P.525, *Calculation of free-space attenuation*.
* 3GPP TR 38.901, *Study on channel model for frequencies from 0.5 to 100 GHz* (Tables 7.3-1, 7.4.1-1, 7.5-6).
* 3GPP TS 36.133, *Requirements for support of radio resource management*, Sec. 9.1.4 (RSRP reporting range).
* W. C. Y. Lee, "Estimate of local average power of a mobile radio signal", *IEEE Trans. Veh. Technol.* 34(1), 22–27 (1985).
* D. R. Roberts et al., "Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure", *Ecography* 40, 913–929 (2017).
* J. H. Friedman, "Greedy function approximation: a gradient boosting machine", *Ann. Stat.* 29(5) (2001); scikit-learn (Pedregosa et al., *JMLR* 12, 2011).
* The physics-informed ML idea follows my earlier TIF285 project (Chalmers, with Jonatan Haraldsson).

Code: MIT licence. Data: see the licences above.
