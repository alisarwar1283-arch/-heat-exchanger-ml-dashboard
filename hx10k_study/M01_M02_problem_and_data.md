# M1–M2 (hx10k dataset): problem definition and data collection

## M1: Problem definition
- **Title:** Prediction of heat-exchanger heat duty from inlet operating conditions and fouling state.
- **ML task:** supervised regression. **Target:** `Heat_Duty_kW` (Q).
- **Framing:** the same as in the original project and in the RareTechSEA study. Predict the duty from quantities known *before* the reading, without using outlet readings or anything computed from Q.
- **Inputs (base):**
  - `Hot_Inlet_Temp` and `Cold_Inlet_Temp` (°C)
  - `Mass_Flow_Rate` (kg/s)
  - `Operating_Hours` since the last cleaning, which is the fouling clock
  - `Pressure_Drop_kPa`, a hydraulic measurement that is independent of the thermal readings
- **Expected outcome:** a surrogate model that is accurate across the fouling cycle. It is judged on validation and an unseen test set with R², RMSE, MAE, MAPE, median APE, nRMSE and nMAE.

## M2: Data collection
- **File:** `data/heat_exchanger_data_clean_10000.csv`, 10,000 hourly rows × 13 columns, from 2025‑01‑01 to 2026‑02‑21.
- **Missing values and duplicates:** none.
- **Nature of the data:** one water/water exchanger with two cleaning cycles of 5,000 h each. `Operating_Hours` resets from 4,999 to 0 at row 5,001.
  - Fouling resistance rises linearly with hours: Rf ≈ 5.0e‑5 + 5.0e‑8·h.
  - U, effectiveness and duty fall over each cycle. Q drops about 20 % from 0 h to 5,000 h.
- **Data quality, found in M3:**
  - **Cycle 1 (rows 1–5,000)** is exactly consistent. Q = m·4.18·(Th,in − Th,out) holds to 1e‑9, Effectiveness = ΔTh/ΔTmax exactly, and the cold side has Cc/Ch = 1.3889.
  - **Cycle 2 (rows 5,001–10,000)** breaks every identity by about 7 % (sd).
    - There is no row shift: a ±24‑row lag scan found no match.
    - The sd of Q is unchanged. The error correlates with the *recorded* mass flow (r = −0.65).
    - Together these show that the recorded cycle‑2 inlet readings are not the values that produced Q. The inlets explain essentially nothing beyond the operating hours: CV R² is 0.646 with them against 0.652 with hours alone. In cycle 1 the same inlets give 0.991.
    - Cycle 2 therefore puts a ceiling on the achievable R², much as the 15 % noise did in the old project.
- **Differences from earlier datasets:**
  - The old DWSIM file is one exchanger with 15 % noise on Q, where only Th,in and ṁc vary.
  - RareTechSEA holds noise‑free plate‑heat‑exchanger (PHE) sizing records with 28 fluids and varying geometry.
  - This file is a time series of one exchanger in which the fouling state drives most of the variance in Q.
  - Q varies little here: coefficient of variation 8.4 %, against 23 % (old) and 109 % (RareTechSEA).

### Columns excluded from the model inputs, and why

| Column | Reason |
|---|---|
| Hot_Outlet_Temp | Outlet reading. Q = m·4.18·(Th,in − Th,out) exactly on cycle 1, so it is target leakage. |
| Cold_Outlet_Temp | Outlet reading. Q = 1.3889·m·4.18·(Tc,out − Tc,in) exactly on cycle 1, so it is leakage. |
| Effectiveness | Computed from the outlet temperature, so it is leakage. |
| Overall_U | In a plant, U is computed from Q/(A·LMTD), so it is leakage. |
| Fouling_Resistance | Derived from U in a plant: Rf = 1/U − 1/U_clean. Here it is also a linear function of hours (redundant). |
| Maintenance_Required | A label, equal to Rf > 2.2e‑4 exactly. Not an operating input. |
| Timestamp | Encodes the cycle, not a physical quantity. |

`Cycle` is derived in M4 from the reset of the hours counter. It is used only for stratifying the split and for error reporting, never as a model input.

### Run v2 cleaning decision
Rows failing the hot-side energy balance by more than 1 % (4,431 rows, all in cycle 2) are excluded from modelling in M4. The split is drawn first, so the kept rows keep their v1 assignment. The excluded rows are scored separately in M9 and M11. Run v1, which used all rows, is kept in `run_v1_all_rows/`.
