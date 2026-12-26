# FairAudit — Interactive ML Fairness, Geographic Shift & EEOC Compliance Platform

**Author:** Dinesh Sai Pappuru  
**Program:** Doctor of Education in Computer Science (EdD), Judson University — DCS 691 Capstone (Fall 2026)  
**Target Roles:** Data Scientist · Applied Machine Learning Engineer · Responsible AI Engineer  
**Live Interactive Dashboard (GitHub Pages):** [https://pappuru-dinesh.github.io/FairAudit-Interactive-ML-Fairness-Geographic-Shift-EEOC-Compliance-Platform/](https://pappuru-dinesh.github.io/FairAudit-Interactive-ML-Fairness-Geographic-Shift-EEOC-Compliance-Platform/)  
**Repository:** [https://github.com/Pappuru-Dinesh/FairAudit-Interactive-ML-Fairness-Geographic-Shift-EEOC-Compliance-Platform](https://github.com/Pappuru-Dinesh/FairAudit-Interactive-ML-Fairness-Geographic-Shift-EEOC-Compliance-Platform)  

> **FairAudit** is an end-to-end, open-source machine learning fairness auditing engine, CLI, and zero-backend interactive web platform evaluated on **170,037 real U.S. Census Bureau 2018 ACS PUMS workforce records** (Illinois in-distribution + New York out-of-distribution geographic shift).

---

## Why FairAudit?

Many organizations attempt to prevent algorithmic discrimination by dropping protected demographic columns (`SEX`, `RAC1P`) from training data—a practice known as **"fairness through unawareness."** FairAudit empirically proves why unawareness fails on real workforce data and demonstrates how to diagnose, mitigate, and continuously monitor compliance under:

- **U.S. EEOC Uniform Guidelines** (Four-Fifths / 80% Adverse Impact Rule, 29 CFR § 1607.4D)
- **New York City Local Law 144** (Title 6 RCNY § 5-302 — Sex, Race/Ethnicity, and Intersectional Sex × Race bias audits)

---

## Key Empirical Findings (100% Real U.S. Census Data)

All models were trained on a strict zero-leakage **70 / 15 / 15 stratified split** of Illinois (`IL`, $N = 67{,}016$) with `SEX` and `RAC1P` **excluded from all features**, then stress-tested on untouched Illinois test records ($N = 10{,}053$) and out-of-distribution New York workforce records (`NY`, $N = 103{,}021$).

| Model | IL ROC-AUC (95% Bootstrap CI) | IL F1 | IL ECE | IL Sex IR | IL Race IR | IL Intersec. IR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Majority-Class Baseline | 0.5000 [0.500, 0.500] | 0.0000 | 0.3935 | 1.000 | 1.000 | 1.000 |
| Logistic Regression (L2) | 0.8602 [0.853, 0.868] | 0.7153 | 0.0091 | 0.718 | 0.310 | 0.216 |
| Random Forest (Regularized) | 0.8725 [0.866, 0.880] | 0.7207 | 0.0289 | 0.693 | 0.325 | 0.246 |
| **HistGradientBoosting (Standard)** | **0.8801 [0.874, 0.887]** | **0.7403** | **0.0037** | **0.668** | **0.348** | **0.242** |
| Neural Network (MLP) | 0.8772 [0.871, 0.884] | 0.7346 | 0.0168 | 0.660 | 0.362 | 0.248 |
| HistGradientBoosting + Reweighing (Pre-Proc) | 0.8767 [0.870, 0.884] | 0.7320 | 0.0069 | 0.782 | 0.336 | 0.256 |
| **HistGradientBoosting + Fair Thresholds (Post-Proc)** | **0.8801 [0.874, 0.887]** | **0.7305** | **0.0037** | **0.901** | **0.952** | **0.794** |

### Core Takeaways
1. **Unawareness Fails Across Every Model Family:** Even with `SEX` and `RAC1P` removed, more expressive models reconstruct demographic variance via non-sensitive labor-market proxies (*Hours Worked/Week, Age, Educational Attainment, Occupation Major Group*), causing Sex Impact Ratio to drop from `0.718` (Logistic Regression) to `0.668` (HistGradientBoosting).
2. **Pre-Processing vs. Post-Processing Trade-Off:** Kamiran–Calders (2012) sample reweighing improved Sex Impact Ratio (`0.668 → 0.782`) with minimal ROC-AUC loss (`0.8767`), but could not resolve multi-group racial proxy disparities (`0.336`). Validation-fitted group threshold calibration (Hardt et al., 2016) achieved full EEOC compliance on **Sex (`0.901`)** and **Race (`0.952`)** and raised Intersectional IR more than 3× (`0.242 → 0.794`, 7/8 cohorts ≥ 0.80) for less than `0.01` F1 cost (`0.7403 → 0.7305`).
3. **Geographic Distribution Shift Breaks Static Audits:** Transferring the frozen Illinois post-processed thresholds directly to New York ($N = 103{,}021$) revealed labor-market base-rate inversions (Asian vs. White earnings rates) and shifted minimum Intersectional Impact Ratio to `0.651` (still far above unmitigated `0.352`, yet below `0.80`), underscoring the need for continuous jurisdiction-specific production monitoring.

![Model Performance vs. Fairness](results/figures/01_model_performance_vs_fairness.png)

![NYC Local Law 144 Intersectional Shift](results/figures/03_nycll144_intersectional_shift.png)

---

## Repository Structure

```text
Capstone/
├── README.md                              # Project documentation & empirical summary
├── requirements.txt                       # Frozen Python dependencies
├── src/fairaudit/
│   ├── __init__.py
│   ├── metrics.py                         # Classification, ECE calibration, EEOC 4/5ths, NYC LL144 & bootstrap CIs
│   ├── mitigation.py                      # Kamiran–Calders reweighing & quantile-interval post-processing thresholds
│   └── cli.py                             # Command-line CSV fairness auditor
├── scripts/
│   ├── 01_fetch_acs_data.py               # Downloads real U.S. Census 2018 ACS PUMS (IL & NY) via folktables
│   ├── 02_train_and_audit.py              # Zero-leakage ML training, 5-fold CV, mitigation, OOD shift & JSON export
│   ├── 03_generate_figures.py             # Publication-grade PNG charts
│   └── 04_build_submission_packet.py      # Generates Capstone submission packet (MD, DOCX, PDF) from verified JSON
├── tests/
│   └── test_fairaudit.py                  # Automated pytest suite
├── docs/                                  # GitHub Pages-ready interactive web dashboard (zero external CDNs)
│   ├── index.html
│   ├── styles.css
│   ├── app.js
│   └── data/
│       ├── audit_payload.json             # Verified empirical metrics & 41-point threshold sweeps
│       └── sample_audit_predictions.csv   # 2,500 real held-out IL test rows for the Live CSV Audit Lab
├── results/
│   ├── metrics/                           # dataset_audit.json & audit_results.json
│   └── figures/                           # 4 high-resolution empirical figures
└── submission/
    ├── Capstone_Submission_Packet.md      # Complete Option 2 Capstone submission (Markdown)
    ├── Capstone_Submission_Packet.docx    # Formatted Microsoft Word submission
    └── Capstone_Submission_Packet.pdf     # Print-ready PDF submission
```

---

## Quickstart

### 1. Launch the Interactive Web Dashboard Locally
No Node build step or backend server required:
```bash
python3 -m http.server -d docs 8080
```
Then open `http://localhost:8080` to explore:
- **Tab 1 — Threshold & EEOC Lab:** Scrub decision thresholds (`0.10–0.90`) live across 5 models, 2 states (IL & NY), and 3 NYC Local Law 144 axes.
- **Tab 2 — Model & Mitigation Benchmark:** Inspect 95% bootstrap CIs, calibration (Brier/ECE), latency, and validation-fitted group thresholds.
- **Tab 3 — Geographic Shift (IL → NY):** Compare in-distribution vs. out-of-distribution intersectional Impact Ratios.
- **Tab 4 — Proxy Drivers & Calibration:** Inspect permutation feature importance, proxy breakdowns, and subgroup reliability curves.
- **Tab 5 — Live Custom CSV Audit Lab:** Drag-and-drop any prediction CSV (100% private client-side execution) or load the real 2,500-row IL held-out sample, then export JSON/CSV compliance reports.

### 2. Enable Live GitHub Pages Hosting
1. Open **Settings → Pages → Build and deployment** in [this repository](https://github.com/Pappuru-Dinesh/FairAudit-Interactive-ML-Fairness-Geographic-Shift-EEOC-Compliance-Platform/settings/pages).
2. Select **Source: Deploy from a branch**, **Branch: `main`**, **Folder: `/docs`**, and click **Save**.
3. Your live interactive portfolio dashboard will be published at:
   `https://pappuru-dinesh.github.io/FairAudit-Interactive-ML-Fairness-Geographic-Shift-EEOC-Compliance-Platform/`

### 3. Run the Python CLI Auditor on Any Prediction CSV
```bash
PYTHONPATH=src .venv/bin/python -m fairaudit.cli \
  --input docs/data/sample_audit_predictions.csv \
  --label-col y_true \
  --prob-col y_prob \
  --group-col race_label \
  --threshold 0.50 \
  --out results/metrics/cli_sample_audit.json
```

### 4. Reproduce the Full Pipeline & Run Unit Tests
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pytest -v
.venv/bin/python scripts/01_fetch_acs_data.py
.venv/bin/python scripts/02_train_and_audit.py
.venv/bin/python scripts/03_generate_figures.py
.venv/bin/python scripts/04_build_submission_packet.py
```

---

## Data Provenance & Attribution
- **Dataset:** U.S. Census Bureau 2018 1-Year American Community Survey (ACS) Public Use Microdata Sample (PUMS), `ACSIncome` benchmark via [`folktables`](https://github.com/socialfoundations/folktables) (Ding, Hardt, Miller, & Schmidt, NeurIPS 2021).
- **Authenticity Statement:** Every number, chart, confidence interval, and subgroup audit in this repository is computed directly from real U.S. Census microdata with zero simulated or fabricated findings.
