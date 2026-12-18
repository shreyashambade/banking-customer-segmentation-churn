# Banking & Brokerage Customer Segmentation & Churn Analysis

An end-to-end customer retention analytics project analyzing **10,000 retail banking accounts ($764.86M total AUM)** using **PostgreSQL** and **Python (`Pandas`, `SciPy`, `Scikit-learn`, `Matplotlib`, `Seaborn`)** to diagnose churn drivers, segment customers via **K-Means clustering**, and size targeted retention strategies.

**Author:** Shreyash Ambade (Data Analyst)

---

## 1. Executive Summary & Business Problem

Across the 10,000-customer portfolio, **2,037 accounts exited (20.37% churn rate)**, placing **$185,588,095 ($185.59M — 24.26% of total AUM)** at risk. Because churn is heavily concentrated among inactive, mid-career, and single-product funded accounts, generic retention offers waste budget on low-risk transactional users.

This project combines SQL feature extraction, statistical hypothesis testing, and unsupervised K-Means segmentation (`k = 4`) to isolate high-value churn risk and prioritize CRM outreach.

---

## 2. Visual Highlights

### Exploratory Analysis & Statistical Churn Drivers
![EDA Churn Drivers](reports/01_eda_churn_drivers.png)

### K-Means Customer Segmentation (`k = 4`)
![K-Means Segmentation](reports/02_kmeans_segmentation.png)

### Targeted Retention Sizing & High-Risk Sub-Segments
![Retention Strategy & ROI](reports/03_retention_strategy_roi.png)

---

## 3. Portfolio KPIs & Statistical Findings

| Metric / Dimension | Observed Result | Statistical / Business Takeaway |
| :--- | :--- | :--- |
| **Total Customers & Churn** | `10,000` accounts (`2,037` exited) | **`20.37%`** churn rate \| **`51.51%`** active members |
| **AUM Exposure** | `$764.86M` total \| **`$185.59M`** churned | Churned accounts represent **`24.26%`** of total portfolio balance |
| **Activity Status** | Inactive: **`26.85%`** (`$118.47M`) vs. Active: `14.27%` (`$67.12M`) | Chi-square `χ² = 242.99`, `p = 8.79e-55` |
| **Geography & Zero-Balance Split** | Germany: **`32.44%`** (`$97.97M`, `0%` zero-bal) vs. France `16.15%`, Spain `16.67%` (~`48%` zero-bal) | Germany drives **`52.8%`** of all churned AUM (`χ² = 301.26`, `p = 3.83e-66`) |
| **Product Holding Depth** | 1 prod: `27.71%` \| **2 prod: `7.58%`** \| 3 prod: `82.71%` \| 4 prod: `100.00%` | 2 products is the retention sweet spot; 3–4 products (`n = 326`) signal severe friction |
| **Age Curve** | `40–49`: `30.79%` \| **`50–59`: `56.04%`** (`<30`: `7.56%`) | Ages `40–59` drive **`$116.44M` (62.7%)** of lost AUM (`Welch t = 30.42`, `p = 4.71e-179`) |
| **Balance Effect** | Funded (`> $0`): `24.08%` vs. Zero-bal (`$0`): `13.82%` | `Welch t = 12.47`, `p = 6.32e-35` (`3,617` accounts hold `$0.00`) |

---

## 4. K-Means Customer Segments (`k = 4`)

Features scaled with `StandardScaler`: `age`, `balance`, `products_number`, `active_member`, and `tenure` (`Silhouette = 0.2444` on `3,000`-row sample, `Inertia = 29,735.4`).

| Cluster | Persona | Customers | Avg Balance | Active % | Avg Products | Churn Rate | Churned AUM ($M) | Share of Churned AUM |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **High-Bal Dormant (Risk)** | `2,526` | `$98,376` | `0.0%` | `1.00` | **`36.74%`** | **`$85.77M`** | **`46.2%`** |
| **0** | **Active High-Bal Core** | `3,037` | `$121,952` | `100.0%` | `1.30` | `15.51%` | `$58.10M` | `31.3%` |
| **3** | **Dormant Multi-Product** | `2,364` | `$55,418` | `1.7%` | `2.12` | `17.34%` | `$37.47M` | `20.2%` |
| **2** | **Active Low-Bal / Txn** | `2,073` | `$7,228` | `100.0%` | `1.84` | `11.00%` | `$4.25M` | `2.3%` |

**Priority Sub-Segments:**
* **Cluster 1 — Germany & Ages 40–59:** German dormant single-product accounts churn at **`52.01%` (`$45.22M`)**, and `50–59` accounts in Cluster 1 reach **`86.90%` (`$19.88M`)**. *(Note: `60+` country sub-cells have small counts of `n = 12–39` and should be treated as directional.)*
* **Cluster 3 — Over-Sold Accounts (3–4 Products):** `225` of the `326` customers holding 3–4 products sit inside Cluster 3 with an **`89.78%`** churn rate (`$19.53M`).

---

## 5. Actionable Retention Strategy & Illustrative Sizing

To prioritize CRM spend, the table below models **illustrative planning scenarios** (assumed churn reduction rates and an illustrative `2.0%` annual Net Interest Margin, rather than realized historical conversion rates). Full summary table: [`reports/retention_roi_summary.csv`](reports/retention_roi_summary.csv).

| Segment | Churned AUM | Target Reduction (Base Case) | Est. Customers Retained | Est. Recoverable AUM | Est. Annual NIM @ 2.0% | Recommended Intervention |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **High-Bal Dormant (Risk)** | `$85.77M` | `20%` | `186` | **`$17.15M`** | `$343.1K` | Dedicated RM outreach + incentivize 2nd sticky product (Germany & ages `40–59` first) |
| **Active High-Bal Core** | `$58.10M` | `10%` | `47` | **`$5.81M`** | `$116.2K` | Loyalty yield tier & proactive wealth check-in |
| **Dormant Multi-Product** | `$37.47M` | `15%` | `62` | **`$5.62M`** | `$112.4K` | Fee audit & product simplification review for 3–4 product holders |
| **Active Low-Bal / Txn** | `$4.25M` | `0%` *(low-cost)* | `0` | `$0.00M` | `$0.0K` | Automated digital/email nudges (avoid high-touch RM cost) |
| **Total (Base Case)** | **`$185.59M`** | **Blended (`15.4%`)** | **`295`** | **`$28.58M`** | **`$571.7K`** | **Focus RM budget on funded segments (`C1`, `C3`, `C0`)** |

* **Scenario Sensitivity Band (`C1 / C3 / C0`):** Conservative (`10%` flat) = **`$18.13M`** AUM (`~$362.7K` NIM) | Base (`20% / 15% / 10%`) = **`$28.58M`** (`~$571.7K` NIM) | Optimistic (`30% / 20% / 15%`) = **`$41.94M`** (`~$838.8K` NIM).

---

## 6. Data Notes & Scope Limitations

* **Dataset:** `10,000` records, `12` features, `0` nulls, `0` duplicate `customer_id`s.
* **Silhouette Interpretation:** `0.2444` indicates moderate, overlapping behavioral clusters—standard for mixed binary (`active_member`) and skewed financial balance data—making persona profiling and sub-segment slicing essential alongside cluster labels.
* **Scope:** This v1 analysis focuses on explainable driver validation and segmentation rather than deploying a black-box supervised churn classifier.
* **Currency Convention:** The raw Kaggle dataset provides numeric `balance` and `estimated_salary` columns without an explicit currency symbol across France, Germany, and Spain. Values are reported in **USD (`$`)** following standard benchmark convention for this dataset; all churn rates, statistical tests, and cluster assignments are currency-independent.

---

## 7. Tech Stack & Repository Structure

* **SQL:** PostgreSQL (constrained master schema, quality audit, CTEs, analytical view `vw_customer_churn_features`)
* **Python:** `Pandas`, `NumPy`, `SciPy` (`Welch's t-test`, `Chi-square`), `Scikit-learn` (`StandardScaler`, `KMeans`, `Silhouette`), `Matplotlib`, `Seaborn`

```text
banking-customer-segmentation-churn/
├── docs/
│   └── PRD.md                                  # Business charter, KPI definitions & backlog
├── data/                                       # Local raw & clustered CSVs (ignored in Git)
├── sql/
│   └── 01_customer_churn_sql.sql               # Schema, audit, driver queries & feature view
├── notebooks/
│   ├── 01_eda_churn_drivers.py                 # Hypothesis tests & 4-panel EDA visual
│   ├── 02_kmeans_segmentation.py               # Elbow/Silhouette evaluation & k=4 personas
│   └── 03_retention_roi_sizing.py              # Heatmap & illustrative AUM recovery scenarios
├── reports/
│   ├── 01_eda_churn_drivers.png
│   ├── 02_kmeans_segmentation.png
│   ├── 03_retention_strategy_roi.png
│   └── retention_roi_summary.csv               # Aggregated 4-segment summary table
└── README.md