-- ============================================================================
-- PHASE 2: CUSTOMER CHURN SCHEMA, AUDIT & SQL FEATURE EXTRACTION
-- Project: Banking & Brokerage Customer Segmentation & Churn Analysis
-- ============================================================================

-- 1. Create Database (Run separately if needed)
-- CREATE DATABASE banking_churn_analytics;

DROP TABLE IF EXISTS customer_churn CASCADE;

-- 2. Create Production Customer Master Table
CREATE TABLE customer_churn (
    customer_id       BIGINT PRIMARY KEY,
    credit_score      INT NOT NULL CHECK (credit_score BETWEEN 300 AND 900),
    country           VARCHAR(30) NOT NULL,
    gender            VARCHAR(15) NOT NULL,
    age               INT NOT NULL CHECK (age BETWEEN 18 AND 110),
    tenure            INT NOT NULL CHECK (tenure BETWEEN 0 AND 20),
    balance           NUMERIC(14, 2) NOT NULL CHECK (balance >= 0),
    products_number   INT NOT NULL CHECK (products_number BETWEEN 1 AND 10),
    credit_card       SMALLINT NOT NULL CHECK (credit_card IN (0, 1)),
    active_member     SMALLINT NOT NULL CHECK (active_member IN (0, 1)),
    estimated_salary  NUMERIC(14, 2) NOT NULL CHECK (estimated_salary >= 0),
    churn             SMALLINT NOT NULL CHECK (churn IN (0, 1))
);

-- 3. Load CSV via pgAdmin Import/Export OR psql:
-- \copy customer_churn FROM 'C:/path/to/banking-customer-segmentation-churn/data/Bank Customer Churn Prediction.csv' WITH (FORMAT csv, HEADER true, DELIMITER ',');

-- ----------------------------------------------------------------------------
-- PART A: DATA QUALITY AUDIT & BASELINE PORTFOLIO METRICS
-- ----------------------------------------------------------------------------

-- 4. Verify Row Count, Nulls & Portfolio Churn / AUM Exposure
SELECT
    COUNT(*) AS total_customers,
    COUNT(*) FILTER (WHERE churn = 1) AS churned_customers,
    ROUND(AVG(churn) * 100, 2) AS churn_rate_pct,
    ROUND(SUM(balance), 2) AS total_balance_usd,
    ROUND(SUM(balance) FILTER (WHERE churn = 1), 2) AS churned_balance_usd,
    ROUND((SUM(balance) FILTER (WHERE churn = 1) * 100.0 / SUM(balance))::NUMERIC, 2) AS pct_balance_at_risk,
    ROUND(AVG(active_member) * 100, 2) AS active_member_pct
FROM customer_churn;

-- ----------------------------------------------------------------------------
-- PART B: SQL CHURN DRIVER QUERIES (ANSWERING PRD QUESTIONS 1–5)
-- ----------------------------------------------------------------------------

-- 5. Churn & AUM Risk by Country and Active Status
SELECT
    country,
    CASE WHEN active_member = 1 THEN 'Active' ELSE 'Inactive' END AS member_status,
    COUNT(*) AS customers,
    COUNT(*) FILTER (WHERE churn = 1) AS churned,
    ROUND(AVG(churn) * 100, 2) AS churn_rate_pct,
    ROUND(AVG(balance), 2) AS avg_balance_usd,
    ROUND(SUM(balance) FILTER (WHERE churn = 1), 2) AS churned_balance_usd
FROM customer_churn
GROUP BY country, active_member
ORDER BY churn_rate_pct DESC;

-- 6. Product Holding Depth vs. Churn Rate (1, 2, 3, 4 Products)
SELECT
    products_number,
    COUNT(*) AS customers,
    ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 2) AS pct_of_base,
    ROUND(AVG(churn) * 100, 2) AS churn_rate_pct,
    ROUND(AVG(balance), 2) AS avg_balance_usd,
    ROUND(SUM(balance) FILTER (WHERE churn = 1), 2) AS churned_balance_usd
FROM customer_churn
GROUP BY products_number
ORDER BY products_number;

-- 7. Age Bracket & Balance Tier Churn Matrix
WITH enriched_customers AS (
    SELECT
        customer_id,
        CASE
            WHEN age < 30 THEN '1. Under 30'
            WHEN age BETWEEN 30 AND 39 THEN '2. 30-39'
            WHEN age BETWEEN 40 AND 49 THEN '3. 40-49'
            WHEN age BETWEEN 50 AND 59 THEN '4. 50-59'
            ELSE '5. 60+'
        END AS age_bracket,
        CASE
            WHEN balance = 0 THEN '1. Zero Balance ($0)'
            WHEN balance < 100000 THEN '2. Mid Balance (< $100K)'
            WHEN balance < 150000 THEN '3. High Balance ($100K-$149K)'
            ELSE '4. Affluent ($150K+)'
        END AS balance_tier,
        balance,
        active_member,
        churn
    FROM customer_churn
)
SELECT
    age_bracket,
    balance_tier,
    COUNT(*) AS customers,
    ROUND(AVG(active_member) * 100, 1) AS active_pct,
    ROUND(AVG(churn) * 100, 2) AS churn_rate_pct,
    ROUND(SUM(balance) FILTER (WHERE churn = 1), 2) AS churned_balance_usd
FROM enriched_customers
GROUP BY age_bracket, balance_tier
ORDER BY age_bracket, balance_tier;

-- ----------------------------------------------------------------------------
-- PART C: ANALYTICAL VIEW FOR PYTHON & BI CONSUMPTION
-- ----------------------------------------------------------------------------

CREATE OR REPLACE VIEW vw_customer_churn_features AS
SELECT
    customer_id,
    credit_score,
    CASE
        WHEN credit_score < 580 THEN 'Poor (<580)'
        WHEN credit_score < 670 THEN 'Fair (580-669)'
        WHEN credit_score < 740 THEN 'Good (670-739)'
        ELSE 'Excellent (740+)'
    END AS credit_tier,
    country,
    gender,
    age,
    CASE
        WHEN age < 30 THEN '1. Under 30'
        WHEN age BETWEEN 30 AND 39 THEN '2. 30-39'
        WHEN age BETWEEN 40 AND 49 THEN '3. 40-49'
        WHEN age BETWEEN 50 AND 59 THEN '4. 50-59'
        ELSE '5. 60+'
    END AS age_bracket,
    tenure,
    balance,
    CASE WHEN balance = 0 THEN 1 ELSE 0 END AS is_zero_balance,
    ROUND((balance / NULLIF(estimated_salary, 0))::NUMERIC, 4) AS balance_to_salary_ratio,
    products_number,
    credit_card,
    active_member,
    estimated_salary,
    churn
FROM customer_churn;