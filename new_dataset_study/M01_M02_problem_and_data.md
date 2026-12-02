# M1–M2 (new dataset): problem definition and data collection

## M1: Problem definition
- **Title:** Prediction of plate-heat-exchanger heat duty from inlet operating conditions and exchanger size.
- **ML task:** supervised regression. **Target:** heat duty `Q` (kW).
- **Framing:** the same as in the original project. Predict the duty of a *given* exchanger from quantities that are known *before* it runs, without using outlet readings or anything computed from Q.
- **Inputs (base):**
  - `Temp1In` and `Temp2In`: inlet temperatures (°C)
  - `m1` and `m2`: mass flows (kg/s)
  - `Fluid1` and `Fluid2`: fluid codes. These are categorical, and are converted to a specific heat cp using a lookup built from the training rows.
  - `A`: heat-transfer area (m²)
  - `NP`: number of plates
  - `Thickness`: plate thickness (mm)
- **Expected outcome:** a surrogate model that is accurate across fluids and sizes, judged on validation and an unseen test set with R², RMSE, MAE, MAPE and median APE.

## M2: Data collection
- **File:** `data/RareTechSEA1-60.csv`, 59,265 rows × 23 columns, all numeric.
- **Nature of the data:** plate-heat-exchanger sizing records. There are 28 fluid codes per side, with water-like fluids (cp ≈ 3.9–4.2 kJ/kg·K) and oil or glycol-like fluids (cp ≈ 1.8–2.1). Four plate thicknesses appear.
- **Quality:** the values are noise-free. There are no missing values and 2 exact duplicate rows.
- **Differences from the old dataset:**
  - The old file was a DWSIM simulation of one exchanger with 15 % Gaussian noise on Q, and only Th,in and ṁc varied.
  - Here the fluids, the geometry and both inlet temperatures vary, and Q spans 0.1–10,865 kW.

### Columns excluded from the model inputs, and why

| Column | Reason |
|---|---|
| Temp1Out | Outlet reading. Q = m1·cp1·\|T1in − T1out\| holds exactly (cp is constant per fluid), so this column would leak the target. |
| Temp2Out | Outlet reading computed from Q by energy balance. Leakage. |
| Lmtd, Theta1, Theta2 | Built from the outlet temperatures. Leakage. |
| Qr | Q divided by an integer from 1 to 10 (r = 0.90 with Q). Leakage. |
| Ae, M, Me | Required area and margins. These are sizing results computed from Q. |
| dP1, dP2, V1In, V2In | Pressure drops and port velocities. These are design results of the selected plate, not operating inputs. |

The old project applied the same rule: Th,out was used for validation only, and ΔTlm was excluded.
