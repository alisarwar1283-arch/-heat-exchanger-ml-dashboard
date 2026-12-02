# Audit log: Milestones 1–12

**Project:** Prediction of heat exchanger heat duty (regression)
**Audit date:** 2 Dec 2026

**What was checked:**
- every "students must / should" item in *Machine Learning Project Guidelines.pdf*;
- every number in the M1–M8 reports, recomputed from `heat_exchanger_dataset.csv` and the workbook (`audit_m2_m8.py`, which made 195 checks; results are in `audit_outputs/audit_numbers.csv`);
- the physical consistency of the data;
- possible leakage between the training, validation and test data;
- whether the code reproduces the reported results.

**How "redo" was applied:** a milestone was redone only where the check found an error. Milestones that passed are marked *verified*, with the evidence. The original files were not overwritten; corrected versions are saved as `*_revised`.

## Verdict per milestone

| Milestone | Verdict | Result |
|---|---|---|
| M1 Problem definition | **Verified** | All 8 required elements are present: title, background, problem statement, significance, ML objective, inputs, target and expected outcome. No factual errors. |
| M2 Data collection | **Corrected** (in M2–4 revised) | The data source was described wrongly: the data are a DWSIM simulation with added noise, not "industrial operation". The column count was given as 10; the file has 20. |
| M3 EDA | **Corrected** (rebuilt) | 5 of 96 numeric checks failed. Required visualizations were missing (boxplots, correlation heatmap), and so were the correlation analysis and the engineering questions. |
| M4 Preprocessing | **Corrected** (rebuilt) | The handling of missing values and duplicates described in Section 3.3 never took place: the data contain none. Equation cross-references were off by one. References [2]–[5] were missing. The promised sensitivity test had not been done. |
| M5 Feature engineering | **Verified** | All 17 feature formulas match the workbook. |
| M6 Feature selection | **Verified**, with a wording fix and a citation-order fix | Re-run from the data: all 45 checks pass (Pearson r and MI in Table 8; Table 9, 9 models × 3 metrics; r = 0.989; VIF = 420; R² = 0.575). Checked against the workbook rather than re-run: Table 8's RF importance, permutation importance, votes and decisions for all 17 features match `Selection_Scores` (0 mismatches). The vote logic (top-6 rule, LASSO ≠ 0, RFE, ≥ 4 votes, \|r\| > 0.95 pruning) is consistent. Table 9 said "default-parameter models", but the settings were not the defaults. |
| M7 Model selection | **Verified** | 7 suitable regression algorithms, with a rationale for each. |
| M8 Model training | **Verified** | `train_models.py`, with its paths fixed, reproduces every cell of Table 11 and the baseline. The split, the unseen test set and cross-validation are all explained. |
| M9 Evaluation | **Done, then audited** | 2 wording fixes. The M4 sensitivity result was added. |
| M10 Interpretation | **Done, then audited** | "Follows ε–NTU" was softened to "consistent in trend". A caveat about the simulator's inconsistencies was added. |
| M11 Tuning | **Done, then audited** | No changes needed. The discarded 1-SE rule run is disclosed in the report. |
| M12 Recommendations | **Done, then audited** | The pumping-power saving was corrected from "roughly 90 %" to "about 94 %" ((2/5)³ = 0.064). The simulator-based figures are now labelled as properties of the simulated dataset. |

## Findings and fixes in detail

| # | Milestone | Requirement / claim | Check performed | Result | Fix |
|---|---|---|---|---|---|
| 1 | M3 Table 2 | "Missing values 3 %" | `isna()` on all 20 columns | **0 missing** | Corrected to 0 (0 %) |
| 2 | M3 Table 2 | "Duplicate records 2 %" | `duplicated()` on all 20 columns and on the 10 recorded columns | **0 duplicates** | Corrected to 0 (0 %) |
| 3 | M4 §3.3 and Table 5 | Interpolation, median imputation, `drop_duplicates()`, rows dropped | Workbook README states 0 missing, 0 duplicates and 10,000 rows kept; confirmed against the CSV | **Described steps never took place** | Rewritten: checks reported, nothing removed or imputed; a policy for future plant data added |
| 4 | M3 Table 2 | "Number of columns in the file: 10" | `raw.shape` | **20** (10 nominal + 10 noisy) | Corrected |
| 5 | M2 §1.1 | "Based on industrial heat exchanger operation" | Dataset README | **DWSIM parametric simulation with Gaussian noise added** | Corrected. Simulated nature stated everywhere. |
| 6 | M3 §2.4 | High heat-load outliers at Th,in "507–640 K" | Recomputed | **507–617 K** (640 K is the maximum of the whole file) | Corrected. Mean of 557 K confirmed. |
| 7 | M3 | Required boxplots, correlation heatmap and correlation discussion | Original PDF | **Missing** | Added: Fig. 2b (boxplots), Fig. 3c (heatmap), §2.6 (correlations) |
| 8 | M3 | Required engineering questions (temperature, pressure, unusual conditions, correlated variables) | Original PDF | **Not answered explicitly** | Added §2.7 |
| 9 | M4 §3.2–3.5 | Text cites Eq. (4), (5), (6), (7), (8), (9), but the displayed equations are numbered (3)–(8) | Cross-reference check | **Off by one**; Eqs. (3) and (4) were merged into one display | Renumbered (3)–(9). This keeps M5's Eq. (10) and M7–8's Eqs. (11)–(12) valid. |
| 10 | M4 | References [2], [3] and [5] cited, [4] never cited, only [1] listed | Reference list | **[2]–[5] missing** | Added [2] Bergman et al., [3] Tukey, [4] Montgomery & Runger, [5] Kuhn & Johnson; all cited in order of first appearance |
| 11 | M4 §3.4 | "for four reasons" | Text | **Only three listed** | Changed to three reasons |
| 12 | M4 §3.4 | "Influence of flagged records will be tested … with and without them" | Not done in M8 | **Promise not kept** | Done in `flag_sensitivity.py`: validation RMSE 17.882 kW with all records, 17.888 kW without the 773 flagged records. Effect is negligible; reported in M4 (revised) and M9. |
| 13 | M4 §3.2 | Physical consistency of the nominal simulator columns | Checked all 10,000 rows | Nominal Tc,out is **constant at 2011.5 K**. Nominal Th,out **decreases** as Th,in increases (r = −0.985). Implied cp,h ranges from 0.67 to 6.42 kJ/kg·K. Q = ΔTlm exactly (UA = 1 kW/K). ṁh, Ph and Pc are constant. | Stated in M4 §3.2 (revised). Consequences carried into M10 and M12. |
| 14 | M4 §3.6 | "12 columns" | Workbook `Cleaned_Data` | **15 columns**: ID, residual and split label were not counted | Corrected |
| 15 | M6 Table 9 | "default-parameter models" | Workbook note: RF has 200 trees and min leaf 20; GB has 150 trees, depth 3, lr 0.05 | **Not defaults.** All values reproduce exactly with these settings. | Wording fixed in `Milestones_5_6_Report_Pages_revised.docx` |
| 16 | M8 | `train_models.py` runs | Ran it | **Failed**: paths were hard-coded to `/mnt/user-data/...` | Paths made relative. Outputs go to `milestone8_outputs/`. Reproduces Table 11 exactly. The original `best_model.joblib` was kept unchanged; the reproduced model is saved as `best_model_reproduced.joblib`, and its predictions are identical. |
| 17 | M9 | Paired-difference wording "less than … 0.2 %" | 0.239 / 107.7 = 0.22 % | Slightly overstated | Changed to "about 0.2 %" |
| 18 | M10 | "follows the ε–NTU description" | See finding 13 | The simulator is not self-consistent | Changed to "consistent in trend". Caveat added in §9.3. |
| 19 | M12 | "pumping power … roughly 90 %" | (2/5)³ = 0.064 | **About 94 %** | Corrected |
| 20 | M12 | Simulator-derived operating figures | See finding 13 | These describe the simulated exchanger only | Labelled as dataset properties, to be confirmed on the real unit |
| 21 | M5–6 §5.1 | Citation order: [9] cited before [8] and [7] | `audit_outputs/check_citations.py` | First-appearance numbering broken | Sentence reordered to cite [7], [8], [9] in order. Reference numbers unchanged, so M7–8 and M9–12 citations stay valid. |
| 22 | M9–12 §11 | Citation order: [18] cited before [17] | Same script | Order broken | [17] and [18] swapped in the text and the list. All four documents now pass the check. |
| 23 | Workbook `All_vs_Selected` | Note says "Default settings" | Workbook text | Same inaccuracy as finding 15 | **Workbook left unchanged**, because saving it with openpyxl would erase the cached formula values. Edit that cell by hand in Excel if wanted. |

## Leakage and protocol audit

| Item | Status |
|---|---|
| IQR fences and mass-balance σ computed on all 10,000 rows | Not a leak: the flags are not model inputs. |
| Engineered features use only fixed constants (Tref, Tmid, design pressures) | No data statistics, so no leak. |
| Standardization | Fitted inside each pipeline on training folds only. |
| M6 feature selection | Uses the training set; permutation importance uses the validation set. The test set was not used. |
| Model selection (M8) | Based on validation and cross-validation. The test set was not used. |
| Test set | Used once, in M9. In M11 the test score of the rejected 1-SE variant was also seen; this is disclosed, and it did not affect any choice. |
| Target-derived variable ΔTlm | Excluded. The nominal value equals the target exactly. |

## Combined final report (resolves the numbering clash and adds a table of contents)

`Final_Report_M1_M12.docx` merges Milestones 1–12 into one document. It is built by `build_final_report.py` and checked by `audit_outputs/verify_final_report.py`, with 0 failures.

**Structure:**
- Title page, then a table of contents (a real Word TOC field).
- Chapters 1–12, numbered to match the milestones.
- One reference list, [1]–[18].

**Numbering:**
- Milestone 1, which existed only as a PDF, was rebuilt as Chapter 1 with Table 1 and Eqs. (1)–(2). A word-level diff against the PDF shows only the new heading and numbering differ.
- Every later part was shifted by the same amount: sections +1, tables +1, equations +2. Figures and references are unchanged.
- Result: Tables 1–20, Eqs. (1)–(20) and Figures 1–12, each unique and in order.

**Cross-references:** all 84 were checked. Each one points to the same caption, equation or heading as in its source document, and no reference was split across text runs.

**Captions** are Word fields that already carry the final numbers, so letting Word update fields cannot renumber them.

**Remaining notes:**
- The table-of-contents page numbers shown in the file come from a LibreOffice render. Word refreshes them on opening (accept the prompt, or select the table and press F9).
- The standalone milestone files keep their own numbering; submit the combined report.
- The title page has no author line.
- Milestone 13–14 content (prototype, conclusions, presentation) is not included.
- The exact Kaggle URL for reference [1] still needs to be inserted.

## Revised or new files

**Revised reports (originals kept):**
- `Milestones_2_3_4_Data_Collection&Preprocessing_revised.docx`
- `Milestones_5_6_Report_Pages_revised.docx`

**New reports:**
- `Milestones_9_10_11_12_Report_Pages.docx`
- `Final_Report_M1_M12.docx` (combined Milestones 1–12)

**Scripts:**

| Script | Purpose |
|---|---|
| `audit_m2_m8.py` | Recomputes every M2–M8 number |
| `audit_outputs/check_citations.py` | Checks citation order across all reports |
| `audit_outputs/check_table8.py` | Compares report Table 8 with the workbook |
| `eda_milestone3.py` | M3 figures and statistics |
| `flag_sensitivity.py` | M4 sensitivity test |
| `evaluate_test.py` | M9 evaluation |
| `interpret_model.py` | M10 interpretation |
| `tune_model.py` | M11 tuning |
| `recommendations_analysis.py` | M12 recommendations |
| `hx_common.py` | Shared helpers |
| `report_docx.py` | Shared report-building helpers |
| `build_report_2_4.py` | Builds the revised M2–4 report |
| `build_report_9_12.py` | Builds the M9–12 report |
| `build_final_report.py` | Builds the combined report |
| `audit_outputs/verify_final_report.py` | Verifies the combined report |

**Fixed:** `train_models.py` (paths only).

**Models:** `tuned_model.joblib` (M11 result).

**Output folders:** `milestone3_outputs`, `milestone8_outputs`, `milestone9_outputs`, `milestone10_outputs`, `milestone11_outputs`, `milestone12_outputs`, `audit_outputs`.
