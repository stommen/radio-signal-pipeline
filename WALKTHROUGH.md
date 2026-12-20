# Walkthrough: design choices, in the order the data flows

This file explains *why* each part is built the way it is, so every line can be defended in an
interview. Read it next to the code; each section names the file.

---

## 1. Data: what the DTU columns actually mean (`ingest.py`)

The dataset page lists `Distance`, `Distance_x` and `Distance_y` but does not define them. Before
trusting them I checked them against the positions:

* `Distance_x − Latitude` and `Distance_y − Longitude` are **constant to 1e-14** over all 57,586 rows.
  So `Distance_x = Latitude − 55.7846702` and `Distance_y = Longitude − 12.523481`: offsets **in degrees**
  from one point. The names are swapped compared with what you'd guess (x is latitude).
* `Distance` (km) equals the ground distance from that point to within 0.5 m.
* So **all three cells (PCI 64, 65, 302) sit on one mast** at (55.78467 N, 12.52348 E).

*Lesson for interviews:* never trust a column name; check it against something you know. Here a
wrong assumption (km instead of degrees) would have made every bearing and offset meaningless while
the code ran without error. The ingest report's `dxdy_median_rel_error` (0.03 %) is the check that
stays in the code.

The frequencies (811 MHz for PCI 64 and 65, 2630 MHz for PCI 302) come from the dataset page and are
stored in `data/cells/dtu_cells.csv`.

## 2. Validation (`ingest.py: validate`)

| check | why | real-data result |
|---|---|---|
| matching ids in both CSVs | rows are paired by index; a shifted file would silently mix targets | OK |
| missing values in required columns | a model can't use a row with no RSRP or distance | 0 dropped |
| RSRP in −140…−44 dBm | the 3GPP reporting range (TS 36.133 §9.1.4); outside it the value is a floor, a clip or a glitch | **348 dropped** (all PCI 302, between −143 and −140 dBm) |
| distance > 0, valid lat/lon | log10(0) is undefined; bad GPS fixes | 0 dropped |
| offsets consistent with distance | catches a unit or convention error (section 1) | 0.03 % median error |

*Trade-off worth naming:* dropping the 348 weakest samples slightly biases the far end of cell 302
upwards (they could be real readings from a scanner that measures below the 3GPP range). The
alternative is to keep them and flag them. Either choice is defensible if you say it out loud.

## 3. Schema: why two tables (`sql/schema.sql`)

* **`cells`** holds what is true of a transmitter (frequency, position). **`measurements`** holds what is
  true of one sample. Storing the frequency once per cell, not on 57k rows, is normalisation: there is one
  place to fix a mistake, and the `JOIN` costs nothing at this size.
* **Foreign key** `measurements.cell_id → cells.cell_id`: the database refuses a sample from an unknown
  cell (tested).
* **CHECK constraints** (e.g. RSRP between −160 and −20 dBm) are a second line of defence *inside the
  database*: even code that bypasses `validate()` cannot insert physically impossible values (tested).
* **Index** on `cell_id`: every feature query joins and groups on it.
* `estimate_sites.sql` recovers each cell's position with a correlated `UPDATE`: lat − Δlat, averaged
  over that cell's samples. On the DTU data all three land on the same point, which confirms section 1.

## 4. SQL features (`sql/features.sql`)

Four CTE steps, each one simple:

1. **Project** lat/lon to a local metric grid: y = lat · 111,195 m; x = lon · 111,195 · cos(lat₀).
   (Over 2 km, a flat-Earth projection is accurate to centimetres.)
2. **Bin** samples into 10 m × 10 m squares, separately per serving cell.
3. **Aggregate** each (cell, bin): sample count, average RSRP, within-bin spread.
4. **Join** `cells` for the frequency, compute `log10(d)`, the bearing and the **block id** (150 m squares)
   used for the hold-out split.

**Why bin and average?** A moving receiver sees *fast fading*: multipath components add with random phases,
so power swings by 10–20 dB over half a wavelength (18 cm at 811 MHz). That is noise for a coverage model.
The classic estimate of the *local mean* averages over about 40 wavelengths (Lee 1985), about 15 m at
811 MHz, hence 10 m bins. Intuition: it's like averaging a noisy oscilloscope trace over many periods to
read its DC level.

**Why average in linear power?** dB is a log scale. The mean of the logs is not the log of the mean:
averaging −60 and −70 dBm in dB gives −65 dBm, but the mean *power* is −62.6 dBm (Jensen's inequality;
there is a unit test for exactly this). So the query does `10·log10(AVG(power(10, rsrp/10)))`.

**Why `block_m` must be a multiple of `bin_m`:** then every bin lies inside exactly one block, so a bin can
never be half in train and half in test.

## 5. Physics model (`physics.py`)

Log-distance path loss (Rappaport §4.9): `PL(d) = PL(d₀) + 10·n·log10(d/d₀) + X_σ`, which for received
power is `RSRP = A − 10·n·log10(d)`. That is a **straight line in log10(d)**, so `A` and `n` follow from
ordinary least squares, the same fit you'd do on a lab sweep with a log axis.

* **One (A, n) per cell:** each cell has its own power, antenna and frequency, all absorbed into `A`.
* **Bounded exponent, n ∈ [2, 6]:** free space gives n = 2, heavily obstructed urban paths about 6
  (Rappaport Table 4.2). With little data, or data over a narrow distance range, the slope is badly
  determined and an unbounded fit can return n < 0, which extrapolates absurdly. The squared error is
  a parabola in n, so clipping n to the nearest bound and refitting A is the exact bounded optimum.
  On the learning curve this mattered: on the synthetic data the unbounded physics model reached
  42 dB RMSE with 5 % of the data; bounded (plus a pooled fit for cells with fewer than 30 bins), it got 12 dB.
* **Fitted values on DTU:** n = 2.05, 2.96 and 3.40. The 2630 MHz cell has the steepest slope, which fits
  the usual picture that higher frequencies are attenuated more by obstacles. With only three cells
  that is an observation, not a conclusion.

`fspl_db` (Friis free-space loss) is not used by the models. It is there as a known-value test of the
units: 1 km at 2630 MHz gives 100.84 dB.

## 6. ML and hybrid (`models.py`)

**Model:** `HistGradientBoostingRegressor`, a sum of small decision trees, each one fitted to the errors
of the ones before it. It's a strong default for small tabular data, needs no feature scaling, handles
missing values and trains in under half a second here.

**Features:** `log10(d)`, frequency, cell (as a categorical), east/north offset, bearing as (sin, cos), and
position. Bearing is encoded as sin and cos because 359° and 1° are neighbours; as a raw number they'd look
358° apart. That's the same trick as representing a phase as a point on the unit circle.

**Hyperparameters are fixed** (300 trees, learning rate 0.05, 31 leaves, at least 20 samples per leaf, L2 = 1)
and were not tuned on the test folds. Tuning them properly would need a nested spatial CV. I left that out
to keep the project small, and it's a fair thing to mention as future work. `early_stopping=False`
because the built-in early stopping holds out a *random* 10 %, which would leak spatially, the very thing
the evaluation avoids.

**Hybrid = physics + ML(residual).** The trees learn only what the line misses. The hope: far from the
training data, a tree model predicts a constant, but the hybrid falls back to the physics trend. The
analogy is fitting a known lineshape first and then modelling what is left in the residuals.

**What actually happened on DTU:** the hybrid was better in 7 of 8 distance bins, but much worse close to
the mast (25–190 m). There the physics line, extrapolated to short distances, predicts very strong signal.
In reality a receiver almost under a sector antenna sits *below its main beam* (the vertical antenna
pattern), so the signal is weaker than the line says. The hybrid inherits that bias where few bins exist
to correct it. Pure ML just predicts a typical value there and is less wrong. Overall it's a tie (5.69 vs
5.76 dB). A better physics prior (for example 3GPP 38.901 with a vertical antenna pattern, as in Thrane et al.)
is the obvious next step.

## 7. Evaluation (`evaluate.py`)

**Spatial-block CV.** Shadowing (buildings, trees) is correlated over tens of metres, so neighbouring bins
are near-copies. With a random split, the test bin's twin is in the training set, and a flexible model
"interpolates" by lookup. That measures memory, not the ability to predict a new street, which is the
real use case (predicting coverage where nobody drove). `GroupKFold` on 150 m blocks makes sure no block
is on both sides of a split, and there's an `assert` and a test for it.

**Why blocks and not whole sites?** The DTU data has one mast. Holding out a site would mean no training
data at all. Holding out regions is the closest honest equivalent, and the original paper also kept
a separate test route.

**Why also run the random split?** To *measure* the leakage instead of just claiming it: ML scores
2.9 dB with random rows and 5.7 dB with blocks. Physics barely changes (9.3 vs 9.8 dB) because two
parameters per cell can't memorise anything. That contrast is the cleanest evidence that the gap is
leakage and not luck.

**Why 150 m blocks?** That's a few shadowing correlation lengths (3GPP uses about 50 m for urban macro NLOS),
and it still leaves 79 blocks for 5 folds. Larger blocks would test harder extrapolation. Making block
size a sweep parameter would be a good extension (`--block-m`).

**Learning curve:** for each spatial fold the test blocks stay fixed and we train on random subsets of
*whole* training blocks, repeated 3 times. On DTU no "hybrid wins when data is scarce" effect appeared:
ML and hybrid overlap within error bars at every size. So the README does not claim one.

## 8. Synthetic generator (`synth.py`)

It exists so the pipeline can be tested in CI without the login-protected files, and so there is a case
where the truth is known. It writes the **same columns in the same convention** as the DTU files, so the
real ingest code is what gets tested. The truth is deliberately *richer* than the physics baseline (3GPP
38.901 UMa path loss with two regimes, sector antenna pattern, correlated shadowing), so the baseline has
a known mismatch. One sanity check you can explain: the true NLOS slope is about n = 3.9, but the fit
returns about 3. Each point is served by the *strongest* cell, so the data over-represents locations with
lucky shadowing at large distances (selection bias). Real networks have the same bias.

## 9. Tests and CI

`pytest` covers known physics values (Friis, inverse-square, 3GPP UMa, antenna pattern), recovery of
known fit parameters with and without noise, the bounded fit, schema and constraints, validation,
the linear-power average, site estimation, no lost samples during binning, no block leakage, and an
end-to-end CV run. GitHub Actions runs the tests plus the whole pipeline on a small synthetic set on
every push.

## 10. Scaling to a real network (interview question)

* **Volume:** SQLite → a columnar warehouse or Parquet + Spark/DuckDB; the same SQL largely carries over.
  Partition by date and region.
* **Streaming:** compute the bin aggregates incrementally (keep the count and the sum of linear power
  per bin, then update). That works because a sum is mergeable, and another reason to average linear
  power rather than dB.
* **Data quality:** schema checks at ingest (like `validate`) as a gate, plus monitoring of drift
  (new sites, changed antenna tilt, firmware changing RSRP reporting).
* **Before trusting it in production:** a spatial (and temporal) hold-out like this one, error broken down
  by distance, cell and environment, calibrated uncertainty, and a check against a physics model as a
  sanity floor.
