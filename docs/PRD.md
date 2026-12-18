# Product Requirements Document (PRD): Banking & Brokerage Customer Segmentation & Churn Analysis

| Field | Details |
| :--- | :--- |
| **Project Title** | Banking & Brokerage Customer Segmentation & Churn Analysis |
| **Domain** | FinTech / Retail Banking & Wealth Management |
| **Author** | Shreyash Ambade (Data Analyst) |
| **Status** | Phase 1 — Approved for Data Ingestion |
| **Date** | December 10, 2026 |
| **Primary Stakeholders** | Head of Customer Retention, Retail Banking Product Lead, CRM Marketing Manager |
| **Tech Stack** | Python (`Pandas`, `NumPy`, `Scikit-learn`, `Matplotlib`, `Seaborn`), PostgreSQL, Git/GitHub |

---

## 1. Executive Summary & Business Problem

Acquiring a new banking or brokerage account holder costs significantly more than retaining an existing one. When high-balance or multi-product customers become inactive and close their accounts (`churn = 1`), the institution loses recurring fee income, net interest margin, and Assets Under Management (AUM).

Currently, retention campaigns rely on generic, one-size-fits-all offers rather than targeting specific behavioral segments. This project analyzes **10,000 customer accounts** to uncover the primary demographic, balance, and engagement drivers of churn, segment users via **K-Means clustering**, and design targeted retention interventions prioritized by revenue at risk.

---

## 2. Project Objectives

1. **Quantify Churn & Balance at Risk:** Establish baseline churn rates and total account balance (`AUM`) lost across exited accounts.
2. **Isolate Key Churn Drivers:** Identify how `active_member` status, `products_number`, `age`, `country`, `credit_score`, and `balance` correlate with customer exit rates.
3. **Build Behavioral Customer Segments:** Apply **RFM-inspired / Value-Engagement K-Means Clustering** (`StandardScaler` + Elbow/Silhouette validation) to group customers into distinct personas (e.g., *High-Balance Dormant*, *Engaged Core Users*, *Low-Balance At-Risk*).
4. **Recommend Targeted Retention Actions:** Map each customer segment to a concrete CRM intervention and estimate recoverable AUM.

---

## 3. Core KPIs & Metric Definitions

| KPI | Definition / Formula | Business Purpose |
| :--- | :--- | :--- |
| **Total Customers** | `COUNT(customer_id)` | Total active + exited account base analyzed. |
| **Overall Churn Rate (%)** | `(Exited Customers / Total Customers) * 100` | Primary customer retention defect metric. |
| **Total Balance / AUM ($)** | `SUM(balance)` | Total deposits/assets held across the portfolio. |
| **Churned Balance at Risk ($)** | `SUM(balance) WHERE churn = 1` | Direct deposit/asset outflow caused by churn. |
| **Active Member Rate (%)** | `(Active Members / Total Customers) * 100` | Measures baseline platform engagement health. |
| **Avg Products per Customer** | `AVG(products_number)` | Tracks cross-sell depth and product stickiness. |

---

## 4. Analytics Backlog (Key Business Questions)

### A. Exploratory Data Analysis & Churn Drivers
1. What is the overall **churn rate** and **total balance at risk** across the 10,000-customer portfolio?
2. How strongly does **inactive status (`active_member = 0`)** increase churn compared to active members?
3. What is the relationship between **number of products held (`1, 2, 3, 4`)** and churn rate (does holding 3+ products signal over-selling or friction)?
4. Which **age brackets** and **geographic regions** exhibit the highest churn concentration and highest balance at risk?
5. Do **zero-balance accounts** behave differently in churn rate than high-balance accounts?

### B. Customer Segmentation & Retention Strategy
6. Can customers be cleanly separated into **3–4 distinct behavioral/value clusters** using `balance`, `age`, `tenure`, `products_number`, and `active_member`?
7. Which cluster represents the highest **"High-Balance Dormant" churn risk**, and what targeted intervention (e.g., RM outreach, fee waiver, yield boost) should be deployed?

---

## 5. Project Execution Roadmap

- [x] **Phase 1:** PRD & Business Problem Definition (`docs/PRD.md`)
- [ ] **Phase 2:** Dataset Audit & SQL Cohort/Feature Extraction (`sql/01_customer_churn_sql.sql`)
- [ ] **Phase 3:** Exploratory Data Analysis & Statistical Driver Validation (`notebooks/01_eda_churn_drivers.ipynb`)
- [ ] **Phase 4:** K-Means Customer Segmentation & Persona Profiling (`notebooks/02_kmeans_segmentation.ipynb`)
- [ ] **Phase 5:** Retention Strategy & Recoverable AUM Sizing (`reports/`)
- [ ] **Phase 6:** GitHub Portfolio Packaging (`README.md`) & Resume Bullets

---

## 6. Out of Scope (v1)

* Supervised black-box churn prediction deployment (focus is on explainable driver analysis and actionable behavioral segmentation).