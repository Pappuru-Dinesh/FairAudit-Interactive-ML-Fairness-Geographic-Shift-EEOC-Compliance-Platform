# FairAudit: Interactive ML Fairness, Distribution Shift & EEOC Compliance Auditing Platform

**Deliverable:** DCS 691 Capstone — Career-Focused Professional Project (Option 2)  
**Student:** Dinesh Sai Pappuru  
**Program:** Judson University — Doctor of Education in Computer Science (EdD)  
**Date:** Fall 2026  

---

## 1. Project Artifact & Portfolio Access

- **GitHub Repository:** https://github.com/Pappuru-Dinesh/FairAudit-Interactive-ML-Fairness-Geographic-Shift-EEOC-Compliance-Platform
- **Live Interactive Web Dashboard (GitHub Pages):** https://pappuru-dinesh.github.io/FairAudit-Interactive-ML-Fairness-Geographic-Shift-EEOC-Compliance-Platform/ *(source in `docs/index.html`; also runs locally via `python3 -m http.server -d docs 8080`)*
- **Reusable Python Package & CLI:** `src/fairaudit/` (`python -m fairaudit.cli --input <predictions.csv> --group-col <column>`)
- **Reproducible End-to-End ML Pipeline:** `scripts/01_fetch_acs_data.py` → `scripts/02_train_and_audit.py` → `scripts/03_generate_figures.py`
- **Automated Unit Test Suite:** `tests/test_fairaudit.py` (`pytest`)
- **Data Provenance:** 100% authentic open government data — U.S. Census Bureau 2018 1-Year ACS PUMS (Illinois N = 67,016; New York N = 103,021; Total N = 170,037) accessed via Folktables (Ding et al., NeurIPS 2021). Zero fabricated findings or simulated evidence.

---

## 2. Project Overview

### The Real-World Problem
Organizations increasingly deploy machine learning models to automate high-stakes employment, compensation, and talent-screening decisions. A widespread industry misconception is that simply removing protected demographic fields such as sex and race ('fairness through unawareness') prevents algorithmic discrimination. In practice, modern tabular models reconstruct protected attributes from correlated non-sensitive proxy variables—such as occupation category, weekly hours worked, educational attainment, and marital status—triggering adverse impact under U.S. Equal Employment Opportunity Commission (EEOC) Uniform Guidelines (the Four-Fifths Rule, 29 CFR § 1607.4D) and New York City Local Law 144 (Title 6 RCNY § 5-302). Furthermore, models audited once before deployment often experience silent fairness degradation when transferred to new geographic labor markets.

### Technical Approach & Architecture
To address this real-world engineering and compliance gap, I designed and built FairAudit, an end-to-end open-source machine learning auditing platform evaluated on 170,037 real U.S. Census Bureau 2018 1-Year American Community Survey (ACS) Public Use Microdata Sample (PUMS) workforce records via Folktables (Ding et al., NeurIPS 2021). Using a strict zero-leakage 70/15/15 stratified split on Illinois (67,016 employed adults) with SEX and RAC1P excluded from all training features, I benchmarked five model families (Majority Baseline, L2 Logistic Regression, Random Forest, HistGradientBoosting, and a regularized Neural Network MLP) alongside two algorithmic mitigation strategies: Kamiran–Calders (2012) intersectional sample reweighing and validation-fitted post-processing group threshold optimization (Hardt et al., 2016). Every model was additionally stress-tested under real-world geographic distribution shift on 103,021 New York workforce records. Beyond reproducible Python pipelines, unit tests, and a command-line auditing tool, FairAudit ships as a zero-backend interactive web application featuring real-time threshold Pareto scrubbing, NYC Local Law 144 subgroup tables, calibration diagnostics, and a privacy-preserving client-side CSV auditor.

### Intended Professional Audience
FairAudit is designed for technical hiring managers, Data Science and Applied ML Engineering teams, Responsible AI and Model Risk Management practitioners, and HR/Legal compliance stakeholders responsible for evaluating Automated Employment Decision Tools (AEDTs). It provides engineers with reproducible, leak-free benchmarking code and CLI tooling while giving non-technical governance leaders an interactive interface to inspect EEOC Four-Fifths compliance, threshold trade-offs, and cross-market drift.

### Summary of Verified Empirical Findings
Empirical results on the untouched Illinois held-out test set (N = 10,053) demonstrate why fairness through unawareness fails: HistGradientBoosting achieved the strongest overall ranking (ROC-AUC = 0.8801, F1 = 0.7403), surpassing Logistic Regression (ROC-AUC = 0.8602), Random Forest (0.8725), and MLP (0.8772). However, every standard unaware model severely violated the EEOC Four-Fifths cutoff (0.80): standard HistGradientBoosting produced a Sex Impact Ratio of 0.668, a Race Impact Ratio of 0.348, and an Intersectional (Sex × Race) Impact Ratio of 0.242. Permutation importance confirmed that non-sensitive proxies—led by Hours Worked / Week (WKHP), Age (AGEP), Educational Attainment (SCHL), Occupation Major Group (SOC/OCCP)—drove indirect demographic disparities. Pre-processing reweighing substantially improved Illinois Sex Impact Ratio from 0.668 to 0.782 with minimal ROC-AUC cost (0.8767), but left Race Impact Ratio nearly unchanged (0.348 to 0.336), demonstrating that training-time reweighing alone cannot resolve multi-group proxy disparities when protected attributes are withheld at inference. By contrast, validation-fitted post-processing thresholds achieved full EEOC Four-Fifths compliance on Illinois across Sex (0.901) and Race (0.952), and lifted Intersectional (Sex × Race) Impact Ratio more than threefold from 0.242 to 0.794 (7 of 8 intersectional groups ≥ 0.80, with Female · Asian at 0.794 due to finite-sample test variance) while preserving strong predictive utility (F1 = 0.7305). Crucially, deploying the frozen Illinois models directly onto New York (N = 103,021) exposed base-rate inversions (Asian vs. White earnings rates) and shifted post-processed intersectional Impact Ratio to 0.651 (versus 0.352 unmitigated), proving that continuous jurisdiction-specific monitoring is indispensable in production.

#### Table 1. Held-Out Illinois Test Benchmark (N = 10,053; Unaware Features Only)

| Model | ROC-AUC (95% Bootstrap CI) | F1-Score | ECE | Sex IR | Race IR | Intersectional IR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Majority-Class Baseline | 0.5000 [0.500, 0.500] | 0.0000 | 0.3935 | 1.000 | 1.000 | 1.000 |
| Logistic Regression (L2) | 0.8602 [0.853, 0.868] | 0.7153 | 0.0091 | 0.718 | 0.310 | 0.216 |
| Random Forest (Regularized) | 0.8725 [0.866, 0.880] | 0.7207 | 0.0289 | 0.693 | 0.325 | 0.246 |
| HistGradientBoosting | 0.8801 [0.874, 0.887] | 0.7403 | 0.0037 | 0.668 | 0.348 | 0.242 |
| Neural Network (MLP) | 0.8772 [0.871, 0.884] | 0.7346 | 0.0168 | 0.660 | 0.362 | 0.248 |
| HistGradientBoosting + Reweighing (Pre-Proc) | 0.8767 [0.870, 0.884] | 0.7320 | 0.0069 | 0.782 | 0.336 | 0.256 |
| HistGradientBoosting + Fair Thresholds (Post-Proc) | 0.8801 [0.874, 0.887] | 0.7305 | 0.0037 | 0.901 | 0.952 | 0.794 |

#### Table 2. Geographic Distribution Shift Audit: Illinois (In-Distribution) vs. New York (OOD, N = 103,021)

| Intersectional Subgroup | IL Base Rate | NY Base Rate | Std HGB IL IR | Std HGB NY IR | Fair-Thresh IL IR | Fair-Thresh NY IR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Female · Asian | 38.6% | 38.5% | 0.771 | 0.672 | 0.794 | 0.651 |
| Female · Black / African American | 24.2% | 30.9% | 0.406 | 0.464 | 0.953 | 0.923 |
| Female · Other / Multiracial | 15.9% | 22.4% | 0.242 | 0.352 | 0.888 | 0.921 |
| Female · White | 31.6% | 37.7% | 0.571 | 0.732 | 0.830 | 0.936 |
| Male · Asian | 53.3% | 42.7% | 1.000 | 0.825 | 1.000 | 0.807 |
| Male · Black / African American | 29.1% | 34.1% | 0.435 | 0.477 | 0.840 | 0.895 |
| Male · Other / Multiracial | 25.3% | 27.9% | 0.369 | 0.363 | 0.835 | 0.887 |
| Male · White | 50.6% | 51.5% | 0.874 | 1.000 | 0.947 | 1.000 |

---

## 3. Alignment with EdD in Computer Science Program Outcomes

### Primary Outcome 1 — Deepen Understanding of a Specific Niche within Computer Science
FairAudit integrates my doctoral specialization across data engineering, applied machine learning, algorithmic fairness, and regulatory AI governance (synthesizing DCS 535, DCS 705, DCS 725, and DCS 745) into a cohesive production-grade software artifact. Rather than treating ML performance and compliance as separate domains, the project demonstrates deep technical mastery of leak-free preprocessing, probability calibration, proxy variable diagnostics, and fairness-constrained threshold optimization.

### Primary Outcome 2 — Demonstrate Scholarly Proficiency in Conducting, Critiquing, Synthesizing, and Applying Research
This project operationalizes peer-reviewed Responsible AI research—including Folktables/ACS PUMS benchmarking (Ding et al., 2021), Kamiran and Calders's (2012) pre-processing reweighing, and Hardt et al.'s (2016) post-processing threshold optimization—using rigorous empirical methodology (5-fold cross-validation, 70/15/15 zero-leakage splits, nonparametric bootstrap 95% confidence intervals, and cross-state out-of-distribution stress testing). All findings are verified directly against authentic U.S. Census data with full reproducibility.

### Secondary Outcome 3 — Foster Growth, Leadership, and Informed Decision-Making Among CS Practitioners
By packaging empirical fairness audits into an accessible, WCAG-aligned interactive web platform and a privacy-preserving client-side CSV auditing tool, FairAudit bridges the communication gap between ML engineers and organizational leaders, enabling teams to evaluate trade-offs transparently and adopt defensible AI governance practices.

---

## 4. Career & Professional Reflection (185 words)

Building FairAudit directly bridges my doctoral training in Computer Science with the practical expectations of Data Scientist, Applied Machine Learning, and Responsible AI engineering roles. Employers increasingly seek practitioners who can do more than optimize an offline accuracy score; they need engineers capable of shipping leak-free modeling pipelines, diagnosing hidden failure modes such as proxy discrimination and distribution shift, and translating statistical trade-offs into auditable decisions for product and legal stakeholders. Through this project, I demonstrated end-to-end ownership across the full ML lifecycle: ingesting 170,037 authentic U.S. Census records, engineering modular scikit-learn pipelines and unit-tested fairness software in Python, quantifying uncertainty with bootstrap confidence intervals, implementing pre- and post-processing bias mitigations, and building an accessible, zero-backend interactive web platform where reviewers can scrub decision thresholds or audit their own CSV prediction logs. In technical interviews and portfolio reviews, FairAudit provides a concrete, verifiable artifact I can demo live—enabling me to walk hiring panels through real code, empirical EEOC Four-Fifths compliance trade-offs, and cross-state deployment risks. Ultimately, this work positions me as a rigorous, production-minded machine learning practitioner prepared to build trustworthy AI systems at scale.

---

## 5. References

- Ding, F., Hardt, M., Miller, J., & Schmidt, L. (2021). Retiring Adult: New datasets for fair machine learning. *Advances in Neural Information Processing Systems (NeurIPS)*, 34, 6478–6490.
- Hardt, M., Price, E., & Srebro, N. (2016). Equality of opportunity in supervised learning. *Advances in Neural Information Processing Systems (NeurIPS)*, 29, 3315–3323.
- Kamiran, F., & Calders, T. (2012). Data preprocessing techniques for classification without discrimination. *Knowledge and Information Systems*, 33(1), 1–33.
- New York City Department of Consumer and Worker Protection. (2023). *Local Law 144 of 2021: Automated Employment Decision Tools (Title 6 RCNY Chapter 5, Subchapter T, § 5-300–5-304)*.
- U.S. Equal Employment Opportunity Commission. (1978). *Uniform Guidelines on Employee Selection Procedures*, 29 CFR Part 1607.