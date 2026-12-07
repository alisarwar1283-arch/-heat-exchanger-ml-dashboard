# Viva Guide — running `viva_notebook.ipynb` on Kaggle

## A. Tonight (setup + rehearsal, ~15 min)

1. Go to **kaggle.com → Create → New Notebook**.
2. **File → Import Notebook** → upload `viva_notebook.ipynb`.
3. Right panel → **+ Add Input → Upload → New Dataset** → upload `heat_exchanger_data_clean_10000.csv`.
   Give it a name (e.g. `hx10k`) and keep it **Private**. The notebook finds the file automatically under `/kaggle/input/`.
4. Right panel → **Session options**: Accelerator = **None** (GPU does not help these models), Internet can be off.
5. **Run → Restart & clear cell outputs**, then **Run All**. The whole notebook takes about **1–2 minutes**.
6. Check these numbers appear (they should match exactly or to the 3rd decimal):
   * M4: Train 3896 / Validation 841 / Test 832 / Excluded 4431
   * M6: selected features `['Qmax', 'Pressure_Drop_kPa']`
   * M8: best model Polynomial Regression (deg 2), val R² 0.983
   * M9: test R² 0.983, RMSE ≈ 229 kW, CI 0.980–0.985
   * M11: final = Polynomial ridge degree 3, α = 0.1, test R² 0.983
   * M12: cleaning interval ≈ 3,399 h
7. **Save Version → Save & Run All (Commit)**. This keeps a copy *with all outputs* — your backup if anything fails live.
8. Do one full rehearsal: run cell by cell and say out loud what each cell does (use part C).

## B. During the viva

1. Open the notebook ~5 minutes before your turn and wait until the session shows **"Draft session on"**.
2. **Run → Restart & clear cell outputs** (so she sees it run fresh).
3. Run cells one by one with **Shift + Enter**. Before each cell, say one sentence about what it does and why.
4. Slowest cells (so you know to keep talking while they run):
   * M6 rule comparison: ~20 s
   * M11 random searches: ~30 s
5. If something breaks: **Run → Restart & Run All**. If Kaggle itself fails, open the saved version (step A7) and walk through the saved outputs, or run it locally (`jupyter notebook viva_notebook.ipynb`; the CSV must be next to it or in a `data/` folder).

## C. What to say at each milestone (one-liners)

| Step | Say this |
|---|---|
| Settings | "All dataset-specific settings are in one cell, so the same pipeline runs on another dataset by changing only this cell." |
| M2 | "Outlet temperatures, effectiveness, U and fouling resistance are excluded because Q is calculated from them — that would be target leakage." |
| M3 | "Q drops with operating hours because of fouling. Cycle 1 satisfies the energy balance exactly, most of cycle 2 does not." |
| M4 | "I split first (70/15/15, stratified), then excluded rows failing the energy balance by more than 1 %. The test set is locked until M9." |
| M5 | "Qmax = m·cp·(Th_in − Tc_in) is the maximum possible duty; the real duty is Qmax times an effectiveness that falls with fouling." |
| M6 | "Six methods vote; highly correlated duplicates are pruned; the vote threshold is chosen by cross-validation, not by guessing." |
| M7 | "Scaling is inside a pipeline, so the scaler only ever sees training data." |
| M8 | "Seven models, compared on validation RMSE. Polynomial wins because the true relation is a smooth low-order formula." |
| M9 | "Test set used once: R² 0.983, typical error 0.68 %. Bootstrap CI is narrow, so the result is stable." |
| M10 | "The model's slopes match physics: +462 kW per kg/s of flow, ±138 kW per K of inlet temperature." |
| M11 | "Grid search for the polynomial, random search for the others, all by 5-fold CV on train. Degree 3, α 0.1 wins." |
| M12 | "Clean every ~3,400 h (≈14 % duty lost by then); a drop of more than ~3 % below prediction signals faster fouling." |

## D. Likely questions and short answers

**Concepts**
* **Why regression and not classification?** Q is a continuous number (kW).
* **What is R²?** Share of the variation in Q explained by the model. 0 = no better than predicting the average, 1 = perfect. Ours: 0.983.
* **RMSE vs MAE?** Both are average error in kW; RMSE squares errors first, so it punishes large mistakes more.
* **What is nRMSE?** RMSE ÷ standard deviation of Q. Unit-free, so it can compare datasets with different scales. 1.0 = mean predictor.
* **Why three splits?** Train = learn, validation = choose models/settings, test = one honest final score. If we chose using the test set, the score would be optimistic.
* **What is cross-validation?** Split the training set into 5 parts, train on 4, score on the 5th, rotate, average. Gives a more reliable estimate than one split.
* **What is overfitting and how did you check?** Model memorises training data and fails on new data. Train R² ≈ validation R² (gap 0.0003) and the learning curve shows train ≈ CV error → no overfitting.
* **What is regularisation (α in ridge)?** A penalty on large coefficients that keeps the model smooth; higher α = simpler model.
* **Grid search vs random search?** Grid tries every combination (fine for 2 parameters); random search samples combinations — much cheaper when there are many parameters.
* **What is permutation importance?** Shuffle one feature, see how much the error rises. Pressure drop (+1,812 kW) and Qmax (+1,130 kW) both matter.
* **What does stratified split mean?** Every split gets the same mix of cycles and Q ranges.
* **What is the bootstrap CI?** Resample the test set 2,000 times with replacement, recompute R², take the middle 95 %.

**Why-questions about our decisions**
* **Why exclude outlet temperatures?** Q = m·cp·(Th_in − Th_out). With them as inputs the model just computes the formula — useless for prediction.
* **Isn't removing 4,431 rows cheating?** It is a data-validation rule (energy balance within 1 %), the rows were removed after the split, and I report honestly that the model scores only R² 0.27 on them. With all rows R² was 0.75 because those rows taught the model the wrong flow effect (233 instead of 462 kW per kg/s).
* **Why only 2 features?** Qmax already combines flow and both inlet temperatures; pressure drop carries fouling. Adding more features lowered CV error by nothing meaningful. Using all 11 gives test R² 0.989 — I report it, but it was not the rule fixed in advance.
* **Why pressure drop and not operating hours?** They are 0.995 correlated (same information); the vote ranked pressure drop slightly higher.
* **Why did polynomial beat the neural network?** Physics is close to a low-order polynomial; the simplest model with the right shape generalises best. All good models are within ~3 % RMSE of each other.
* **Why is percentage error so small?** Partly because Q varies little (CV 8.4 %) — even the mean predictor is only 6.3 % off. That's why I also report the gain over the mean predictor (9.1×) and nRMSE (0.130).
* **Why does R² look low within each Q quarter?** Inside one quarter Q barely varies, so R²'s denominator is tiny. The kW error (~230) is the same everywhere.
* **Is random CV too optimistic for hourly data?** I checked by holding out whole 1,000-hour blocks: RMSE 225.5 vs 224.1 → no.
* **Why is this dataset better than the previous ones?** (1) Q follows the physics almost exactly, (2) inconsistent rows removed, (3) one exchanger in a narrow range — easier than RareTechSEA (28 fluids). The old DWSIM data had 15 % random noise on Q, capping R² at ~0.6.
* **Limitations?** Only valid for readings that pass the energy-balance check, and only for this exchanger and operating range.

## E. Key numbers to remember

| | Value |
|---|---|
| Rows used (train / val / test) | 3,896 / 841 / 832 |
| Selected features | Qmax, Pressure_Drop_kPa |
| Final model | Polynomial ridge, degree 3, α = 0.1 |
| Test R² (95 % CI) | 0.983 (0.980–0.985) |
| Test RMSE / nRMSE | ≈ 228 kW / 0.130 |
| Median % error / MAPE | 0.69 % / 0.84 % |
| Gain over mean predictor | 9.1× |
| Cleaning interval | ≈ 3,400 h (14.3 % duty lost) |
| Old / RareTechSEA test R² | 0.514 / 0.960 |
