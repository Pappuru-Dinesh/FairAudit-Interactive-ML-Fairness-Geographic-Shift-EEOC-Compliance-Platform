# FairAudit: Interactive ML Fairness, Distribution Shift & EEOC Compliance Auditing Platform

**Deliverable:** DCS 691 Capstone — Career-Focused Professional Project (Option 2)  
**Student:** Dinesh Sai Pappuru  
**Program:** Judson University — Doctor of Education in Computer Science (EdD)  
**Term:** Fall 2026  

---

## 1. Project Artifact, Portfolio Access & System Architecture

- **GitHub Repository:** [https://github.com/Pappuru-Dinesh/FairAudit-Interactive-ML-Fairness-Geographic-Shift-EEOC-Compliance-Platform](https://github.com/Pappuru-Dinesh/FairAudit-Interactive-ML-Fairness-Geographic-Shift-EEOC-Compliance-Platform)
- **Live Interactive Web Dashboard (GitHub Pages):** [https://pappuru-dinesh.github.io/FairAudit-Interactive-ML-Fairness-Geographic-Shift-EEOC-Compliance-Platform/](https://pappuru-dinesh.github.io/FairAudit-Interactive-ML-Fairness-Geographic-Shift-EEOC-Compliance-Platform/) *(source in `docs/index.html`; also runs locally via `python3 -m http.server -d docs 8080`)*
- **Reusable Python Package & CLI:** `src/fairaudit/` (`PYTHONPATH=src python -m fairaudit.cli --input <predictions.csv> --group-col <column>`)
- **Reproducible End-to-End ML Pipeline:** `scripts/01_fetch_acs_data.py` → `scripts/02_train_and_audit.py` → `scripts/03_generate_figures.py` → `scripts/04_build_submission_packet.py`
- **Automated Unit Test Suite:** `tests/test_fairaudit.py` (`pytest` — 6 unit tests covering metrics, EEOC 4/5ths detection, Kamiran–Calders reweighing, quantile threshold optimization, bootstrap CIs, and CLI execution)
- **Data Provenance:** 100% authentic open government data — U.S. Census Bureau 2018 1-Year ACS PUMS (Illinois N = 67,016; New York N = 103,021; Total N = 170,037) via Folktables (Ding et al., NeurIPS 2021). Zero fabricated research findings or simulated evidence.

### End-to-End Architecture Summary

```text
U.S. Census 2018 ACS PUMS (IL: 67,016 | NY: 103,021)
   │
   ▼  [01_fetch_acs_data.py]  Schema & zero-missingness audit; hold SEX & RAC1P aside
   ▼  [02_train_and_audit.py] Joint stratified 70/15/15 IL split BEFORE fitting preprocessors
   │    ├── 5-Fold CV + 5 Model Families (Baseline, LogReg, RF, HistGB, MLP)
   │    ├── Pre-Processing Mitigation: Kamiran–Calders (2012) Intersectional Reweighing (IL Train)
   │    ├── Post-Processing Mitigation: Quantile-Interval Fair Thresholds (IL Val only)
   │    ├── Statistical Diagnostics: 95% Bootstrap CIs, ECE Calibration, Permutation Proxies
   │    └── Geographic Shift Stress Test: Frozen IL models evaluated on NY OOD (N = 103,021)
   ▼  [03_generate_figures.py] Publication-grade empirical charts (results/figures/)
   ▼  [docs/ GitHub Pages App] 5-tab interactive explorer + client-side zero-upload CSV auditor
```

---

## 2. Project Overview

### 2.1 The Real-World Problem
Organizations increasingly deploy machine learning models across high-stakes workforce, compensation, credit, and talent-screening workflows. A persistent industry misconception is that simply omitting protected demographic attributes such as sex and race ('fairness through unawareness') eliminates algorithmic discrimination. In practice, expressive tabular models reconstruct protected class membership from correlated non-sensitive proxy variables—including weekly hours worked, occupational category, educational attainment, age, and household structure—producing systematic adverse impact under U.S. Equal Employment Opportunity Commission (EEOC) Uniform Guidelines (the Four-Fifths / 80% Rule, 29 CFR § 1607.4D), New York City Local Law 144 (Title 6 RCNY § 5-302), and risk-management expectations under the NIST AI Risk Management Framework (AI RMF 1.0). Compounding this challenge, static pre-deployment bias audits frequently fail in production when a model trained in one regional labor market is transferred to a demographically distinct jurisdiction without ongoing monitoring or threshold recalibration.

### 2.2 Dataset Provenance & Demographic Scope
To ensure complete empirical authenticity with zero simulated evidence, FairAudit is built exclusively on real U.S. Census Bureau 2018 1-Year American Community Survey (ACS) Public Use Microdata Sample (PUMS) records accessed through the Folktables benchmark suite (Ding et al., NeurIPS 2021). The binary classification task (ACSIncome) predicts whether an actively employed adult earns more than $50,000 annually—a canonical workforce benchmark replacing the dated 1994 UCI Adult dataset. Two state cohorts are analyzed: (1) Illinois (IL, N = 67,016, positive base rate = 39.35%, 0 missing values), serving as the in-distribution training, validation, and held-out test environment; and (2) New York (NY, N = 103,021, positive base rate = 41.47%, 0 missing values), serving as an untouched out-of-distribution (OOD) geographic shift stress test directly aligned with NYC Local Law 144 jurisdiction. Across Illinois, all eight intersectional (Sex × Race) subgroups exceed the statutory 2% representation threshold (ranging from 2.42% to 42.36%), enabling statistically stable intersectional compliance auditing without sparse-cell distortion.

### 2.3 Technical Approach & Zero-Leakage Methodology
FairAudit implements a modular, zero-leakage machine learning and fairness auditing architecture across 170,037 total records. Illinois records are partitioned via a joint stratified 70% Train (N = 46,911) / 15% Validation (N = 10,052) / 15% Test (N = 10,053) split stratified simultaneously on outcome × Sex × Race prior to fitting any imputers, scalers, or encoders. Both protected attributes (SEX and RAC1P) are strictly withheld from the 11 engineered modeling features (continuous age, weekly hours worked, ordinal educational attainment, full-time/overtime/degree indicators, class of worker, marital status, household relationship, official SOC major occupation group, and birthplace region) and retained solely for auditing and validation-fitted mitigation. Five distinct model families—Majority-Class Baseline, L2 Logistic Regression, Regularized Random Forest, HistGradientBoosting, and a Regularized Neural Network (MLP)—are benchmarked under identical 5-fold stratified cross-validation and evaluated with nonparametric bootstrap 95% confidence intervals, Expected Calibration Error (ECE), Brier scores, permutation feature importance, and inference latency (ms per 1,000 rows). Two peer-reviewed fairness mitigations are then applied to the highest-utility model (HistGradientBoosting): (a) Kamiran and Calders (2012) intersectional sample reweighing fitted strictly on IL Train, and (b) validation-fitted quantile-interval post-processing group threshold optimization (inspired by Hardt et al., 2016) calibrated exclusively on IL Validation with an 0.88 safety margin so compliance generalizes robustly to untouched test data. The entire workflow is packaged as an installable Python library and CLI (src/fairaudit/), verified by an automated pytest suite, and surfaced through a zero-backend GitHub Pages interactive web application with real-time threshold Pareto scrubbing and a private client-side CSV auditor.

#### Formal Fairness & Compliance Metrics Implemented
- **Selection Rate:** $\text{SR}(g) = P(\hat{Y} = 1 \mid G = g)$.
- **EEOC / NYC Local Law 144 Impact Ratio:** $\text{IR}(g) = \text{SR}(g) / \max_{j} \text{SR}(j)$ among subgroups comprising $\ge 2\%$ of the audited population; statutory Four-Fifths compliance requires $\text{IR}(g) \ge 0.80$.
- **Demographic Parity Difference:** $\Delta_{\text{DP}} = \max_g \text{SR}(g) - \min_g \text{SR}(g)$.
- **Equal Opportunity Difference (TPR Gap):** $\Delta_{\text{EO}} = \max_g \text{TPR}(g) - \min_g \text{TPR}(g)$.
- **Equalized Odds Difference:** $\Delta_{\text{EqOdds}} = \max(\Delta_{\text{TPR}}, \Delta_{\text{FPR}})$.
- **Expected Calibration Error (ECE):** Weighted average absolute gap between observed positive frequency and mean predicted probability across 10 uniform bins.
- **Kamiran–Calders Reweighing Weight:** $W(g, y) = \frac{P(G = g) \cdot P(Y = y)}{P(G = g, Y = y)}$ computed strictly on the training partition.

### 2.4 Intended Professional Audience
FairAudit serves three primary professional audiences: (1) Data Science, Applied Machine Learning, and Responsible AI hiring managers evaluating end-to-end engineering rigor—including leak-free pipelines, statistical uncertainty quantification, software modularity, and automated testing; (2) ML Engineers and Model Risk Management practitioners who need reproducible Python CLI tooling and visual threshold-Pareto diagnostics to balance business utility against disparate impact; and (3) HR, Legal, and AI Governance leaders who require transparent, jargon-free NYC Local Law 144 subgroup audit tables and cross-market drift evidence before authorizing Automated Employment Decision Tools (AEDTs) for production deployment.

### 2.5 Empirical Findings & Comparative Analysis
Empirical evaluation on the untouched Illinois held-out test set (N = 10,053) confirms a critical paradox of fairness through unawareness: as model expressiveness and predictive discrimination improve—from L2 Logistic Regression (ROC-AUC = 0.8602, F1 = 0.7153) to Random Forest (0.8725), MLP (0.8772), and HistGradientBoosting (ROC-AUC = 0.8801, F1 = 0.7403, ECE = 0.0037)—demographic disparities do not shrink. In fact, Sex Impact Ratio worsens from 0.718 (Logistic Regression) to 0.668 (HistGradientBoosting) and 0.660 (MLP), because nonlinear architectures more effectively exploit correlated non-sensitive proxy variables. Every standard unaware model severely failed the statutory 0.80 EEOC Four-Fifths threshold across Sex, Race, and Intersectional axes: standard HistGradientBoosting yielded a Race Impact Ratio of 0.348 and an Intersectional Impact Ratio of 0.242 (Female · Other / Multiracial selected at less than one-quarter the rate of Male · Asian). Permutation importance verified that four non-sensitive features—Hours Worked / Week (WKHP), Age (AGEP), Educational Attainment (SCHL), Occupation Major Group (SOC/OCCP)—accounted for the bulk of predictive signal while exhibiting sharp structural differences across sex and racial cohorts (e.g., mean weekly hours of 41.0 for Male vs. 35.4 for Female; Bachelor's+ attainment of 67.5% for Asian vs. 24.4% for Black and 21.7% for Other / Multiracial).

Comparing mitigation mechanisms reveals decisive practical trade-offs for production ML teams. Kamiran–Calders pre-processing reweighing substantially improved Illinois Sex Impact Ratio from 0.668 to 0.782 at minimal ROC-AUC cost (0.8767, Δ = −0.0034), but left Race Impact Ratio nearly flat (0.348 → 0.336), demonstrating that training-time reweighing alone cannot overcome multi-group proxy reconstruction when protected attributes remain excluded at inference. Conversely, validation-fitted quantile-interval post-processing thresholds preserved exact ranking power (ROC-AUC = 0.8801), incurred less than 0.01 F1 cost (0.7403 → 0.7305), achieved full EEOC compliance on Illinois for Sex (0.901) and Race (0.952), and increased Intersectional Impact Ratio more than threefold from 0.242 to 0.794 (7 of 8 intersectional strata ≥ 0.80, with Female · Asian at 0.794 due to finite-sample test variance). Most importantly, deploying the frozen Illinois models directly onto New York (N = 103,021) exposed major population and base-rate shifts: Asian workforce share nearly doubled (5.05% → 9.18%), Black share rose (8.47% → 11.31%), and the highest-earning racial group inverted from Asian in Illinois (46.2%) to White in New York (44.9%). Under this shift, frozen IL post-processed thresholds maintained Sex EEOC compliance (0.942) and nearly doubled minimum Intersectional IR compared to unmitigated HistGradientBoosting (0.352 → 0.651), yet drifted below 0.80 on Race (0.755) and Female · Asian (0.651)—proving empirically that static pre-deployment bias audits are insufficient and must be paired with continuous jurisdiction-level monitoring and scheduled threshold recalibration.

#### Table 1. Held-Out Illinois Test Benchmark (N = 10,053; Sensitive Attributes Excluded from Training)

| Model | ROC-AUC (95% Bootstrap CI) | PR-AUC | F1-Score | ECE | Sex IR | Race IR | Intersec. IR | Infer ms/1k |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Majority-Class Baseline | 0.5000 [0.500, 0.500] | 0.3935 | 0.0000 | 0.3935 | 1.000 | 1.000 | 1.000 | 0.94 |
| Logistic Regression (L2) | 0.8602 [0.853, 0.868] | 0.7865 | 0.7153 | 0.0091 | 0.718 | 0.310 | 0.216 | 0.91 |
| Random Forest (Regularized) | 0.8725 [0.866, 0.880] | 0.8112 | 0.7207 | 0.0289 | 0.693 | 0.325 | 0.246 | 5.99 |
| HistGradientBoosting | 0.8801 [0.874, 0.887] | 0.8220 | 0.7403 | 0.0037 | 0.668 | 0.348 | 0.242 | 3.97 |
| Neural Network (MLP) | 0.8772 [0.871, 0.884] | 0.8182 | 0.7346 | 0.0168 | 0.660 | 0.362 | 0.248 | 1.06 |
| HistGradientBoosting + Reweighing (Pre-Proc) | 0.8767 [0.870, 0.884] | 0.8174 | 0.7320 | 0.0069 | 0.782 | 0.336 | 0.256 | 2.99 |
| HistGradientBoosting + Fair Thresholds (Post-Proc) | 0.8801 [0.874, 0.887] | 0.8220 | 0.7305 | 0.0037 | 0.901 | 0.952 | 0.794 | 3.97 |

![Model Performance vs. Fairness](../results/figures/01_model_performance_vs_fairness.png)

![Threshold Sensitivity & Pareto Frontier](../results/figures/02_threshold_pareto_frontier.png)

#### Table 2. Geographic Distribution Shift Audit: Illinois (In-Distribution) vs. New York (OOD, N = 103,021)

| Intersectional Subgroup | IL Share | NY Share | IL Base Rate | NY Base Rate | Std HGB IL IR | Std HGB NY IR | Fair-Thresh IL IR | Fair-Thresh NY IR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Female · Asian | 2.4% | 4.4% | 38.6% | 38.5% | 0.771 | 0.672 | 0.794 | 0.651 |
| Female · Black / African American | 4.8% | 6.3% | 24.2% | 30.9% | 0.406 | 0.464 | 0.953 | 0.923 |
| Female · Other / Multiracial | 2.5% | 4.0% | 15.9% | 22.4% | 0.242 | 0.352 | 0.888 | 0.921 |
| Female · White | 38.7% | 34.6% | 31.6% | 37.7% | 0.571 | 0.732 | 0.830 | 0.936 |
| Male · Asian | 2.6% | 4.7% | 53.3% | 42.7% | 1.000 | 0.825 | 1.000 | 0.807 |
| Male · Black / African American | 3.7% | 5.0% | 29.1% | 34.1% | 0.435 | 0.477 | 0.840 | 0.895 |
| Male · Other / Multiracial | 2.9% | 4.0% | 25.3% | 27.9% | 0.369 | 0.363 | 0.835 | 0.887 |
| Male · White | 42.4% | 36.9% | 50.6% | 51.5% | 0.874 | 1.000 | 0.947 | 1.000 |

![NYC Local Law 144 Intersectional Shift](../results/figures/03_nycll144_intersectional_shift.png)

#### Table 3. Empirical Proxy Feature Disparities Across Demographics (Held-Out Illinois Test Set)

| Axis | Demographic Subgroup | Mean Hours / Wk | Bachelor's+ % | Mgmt / STEM % | Mean Age |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Sex | Female | 35.4 | 40.1% | 18.3% | 43.1 |
| Sex | Male | 41.0 | 36.0% | 25.7% | 43.9 |
| Race | Asian | 38.3 | 67.5% | 35.4% | 40.6 |
| Race | Black / African American | 35.6 | 24.4% | 14.7% | 42.3 |
| Race | Other / Multiracial | 37.4 | 21.7% | 11.9% | 38.1 |
| Race | White | 38.6 | 38.7% | 22.8% | 44.2 |

#### Validation-Fitted Intersectional Post-Processing Thresholds (Fitted Strictly on IL Validation, N = 10,052)

| Intersectional Subgroup | Validation-Fitted Threshold (t) |
| :--- | :---: |
| Female · Asian | 0.4049 |
| Female · Black / African American | 0.1458 |
| Female · Other / Multiracial | 0.0821 |
| Female · White | 0.2842 |
| Male · Asian | 0.4158 |
| Male · Black / African American | 0.1682 |
| Male · Other / Multiracial | 0.1492 |
| Male · White | 0.3898 |

![Proxy Importance & Subgroup Calibration](../results/figures/04_proxy_importance_and_calibration.png)

### 2.6 Interactive Web Platform Capabilities & Production Governance Recommendations

- **Tab 1 — Interactive Threshold & EEOC Lab:** Allows stakeholders to scrub the decision threshold (0.10–0.90) live across 5 trained models, 2 state cohorts (IL & NY), and all 3 NYC Local Law 144 axes, updating Pareto curves, confusion matrices, and statutory pass/fail badges instantaneously.
- **Tab 2 — Model & Mitigation Benchmark:** Presents side-by-side ROC-AUC (with 95% bootstrap CIs), PR-AUC, F1, Brier score, ECE calibration, training time, inference latency (ms/1k rows), EEOC Impact Ratios, and the exact validation-fitted per-group thresholds.
- **Tab 3 — Geographic Shift (IL → NY):** Contrasts in-distribution Illinois performance against out-of-distribution New York deployment across all 8 Sex × Race intersectional strata, surfacing base-rate inversions and compliance drift.
- **Tab 4 — Proxy Drivers & Subgroup Calibration:** Visualizes permutation feature importance (Δ ROC-AUC), empirical demographic feature disparities, and 10-bin reliability diagrams with subgroup Expected Calibration Error (ECE).
- **Tab 5 — Privacy-Preserving Client-Side CSV Audit Lab:** Enables employers, auditors, or interview panelists to drag-and-drop any binary classification prediction CSV (or load a real 2,500-row IL test sample) directly in the browser—computing exact Mann–Whitney ROC-AUC, fairness gaps, and downloadable JSON/CSV compliance tables with zero server upload.
- **Python Library, CLI & Automated Tests:** Ships a modular src/fairaudit/ package (metrics, mitigation, CLI) with 6 unit tests covering confusion matrices, EEOC 4/5ths detection, Kamiran–Calders reweighing balance, quantile threshold optimization, bootstrap CIs, and end-to-end CLI execution.

#### Actionable Engineering & Governance Recommendations

1. Reject 'fairness through unawareness' as a standalone compliance strategy; audit every candidate model across Sex, Race/Ethnicity, and Intersectional axes using proxy-importance and subgroup calibration diagnostics.
2. Evaluate fairness–utility Pareto frontiers rather than fixed 0.50 cutoffs, and apply validation-fitted post-processing with an explicit safety margin (e.g., ≥ 0.86–0.88 on validation) to buffer against finite-sample test variance near the statutory 0.80 boundary.
3. Treat geographic and temporal deployment as a distribution-shift problem: run automated NYC Local Law 144 drift checks whenever expanding a model into a new state, labor market, or applicant cohort, and recalibrate operating thresholds on local validation samples before cutover.
4. Maintain transparent human-in-the-loop (HITL) oversight, versioned audit JSON artifacts, and accessible interactive review dashboards so technical, legal, and HR teams share a single verifiable source of truth.

---

## 3. Alignment with EdD in Computer Science Program Outcomes

### Primary Outcome 1 — Deepen Understanding of a Specific Niche within Computer Science
FairAudit synthesizes my doctoral concentration across data pipelines (DCS 535), ethical AI governance and compliance (DCS 705), supervised machine learning and data warehousing (DCS 725), and empirical algorithmic bias evaluation (DCS 745) into a single production-grade software system. Rather than treating model optimization and regulatory compliance as isolated disciplines, the platform demonstrates deep technical fluency across zero-leakage preprocessing, probability calibration, proxy reconstruction analysis, fairness-constrained threshold optimization, and accessible modern web engineering.

### Primary Outcome 2 — Demonstrate Scholarly Proficiency in Conducting, Critiquing, Synthesizing, and Applying Research
This project translates peer-reviewed algorithmic fairness literature—including Folktables workforce benchmarking (Ding et al., 2021), pre-processing reweighing (Kamiran & Calders, 2012), and post-processing threshold optimization (Hardt et al., 2016)—into a rigorous, reproducible empirical study. Every methodological safeguard follows doctoral research standards: joint stratified 70/15/15 splits, 5-fold cross-validation, nonparametric bootstrap 95% confidence intervals, subgroup calibration diagnostics, and cross-state out-of-distribution stress testing on 170,037 authentic U.S. Census records.

### Secondary Outcome 3 — Foster Growth, Leadership, and Informed Decision-Making Among CS Practitioners
Effective doctoral leadership in computer science requires making complex technical risks actionable for broader teams. By releasing FairAudit as an open-source repository with a zero-setup live GitHub Pages dashboard, a reusable CLI, and a privacy-preserving client-side CSV auditor, this project equips both ML practitioners and non-technical decision-makers with practical tools to inspect disparate impact, weigh accuracy–fairness trade-offs, and implement accountable AI governance.

---

## 4. Career & Professional Reflection

Building FairAudit directly connects my doctoral preparation in Computer Science with the real-world responsibilities of Data Scientist, Applied Machine Learning, and Responsible AI engineering roles. Modern hiring teams expect candidates to go well beyond tuning an offline accuracy metric; they look for practitioners who can architect leak-free pipelines, uncover non-obvious failure modes such as proxy discrimination and geographic distribution shift, and translate quantitative trade-offs into clear, defensible guidance for product and compliance stakeholders. Through this project, I demonstrated end-to-end technical ownership across the machine learning lifecycle: ingesting 170,037 authentic U.S. Census records, authoring a modular, unit-tested Python auditing library and CLI, quantifying statistical uncertainty with bootstrap confidence intervals, benchmarking pre- and post-processing bias mitigations, and shipping a live, accessible web platform where reviewers can scrub thresholds or audit their own CSV prediction logs in the browser. In job applications and technical interviews, FairAudit serves as a live, verifiable portfolio artifact that lets me walk hiring panels directly through clean source code, empirical EEOC Four-Fifths compliance trade-offs, and production drift risks—positioning me as a rigorous, execution-focused engineer ready to build trustworthy AI systems at scale.

---

## 5. References

- Barocas, S., Hardt, M., & Narayanan, A. (2023). *Fairness and machine learning: Limitations and opportunities*. MIT Press.
- Ding, F., Hardt, M., Miller, J., & Schmidt, L. (2021). Retiring Adult: New datasets for fair machine learning. *Advances in Neural Information Processing Systems (NeurIPS)*, 34, 6478–6490.
- Hardt, M., Price, E., & Srebro, N. (2016). Equality of opportunity in supervised learning. *Advances in Neural Information Processing Systems (NeurIPS)*, 29, 3315–3323.
- Kamiran, F., & Calders, T. (2012). Data preprocessing techniques for classification without discrimination. *Knowledge and Information Systems*, 33(1), 1–33.
- National Institute of Standards and Technology (NIST). (2023). *Artificial Intelligence Risk Management Framework (AI RMF 1.0)* (NIST AI 100-1). U.S. Department of Commerce.
- New York City Department of Consumer and Worker Protection. (2023). *Local Law 144 of 2021: Automated Employment Decision Tools (Title 6 RCNY Chapter 5, Subchapter T, § 5-300–5-304)*.
- U.S. Equal Employment Opportunity Commission. (1978). *Uniform Guidelines on Employee Selection Procedures*, 29 CFR Part 1607.
