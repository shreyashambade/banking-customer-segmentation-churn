import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# Ensure output folder exists
os.makedirs("reports", exist_ok=True)

# 1. Load dataset (adjust path if running in Google Colab root)
data_path = "data/Bank Customer Churn Prediction.csv" if os.path.exists("data/Bank Customer Churn Prediction.csv") else "Bank Customer Churn Prediction.csv"
df = pd.read_csv(data_path)

# 2. Feature Engineering (aligned with SQL view vw_customer_churn_features)
df["age_bracket"] = pd.cut(
    df["age"],
    bins=[17, 29, 39, 49, 59, 100],
    labels=["<30", "30-39", "40-49", "50-59", "60+"]
)
df["balance_status"] = np.where(df["balance"] == 0, "Zero Balance ($0)", "Funded (> $0)")
df["member_status"] = np.where(df["active_member"] == 1, "Active", "Inactive")

# 3. Statistical Significance Tests
t_age, p_age = stats.ttest_ind(df[df["churn"] == 1]["age"], df[df["churn"] == 0]["age"], equal_var=False)
t_bal, p_bal = stats.ttest_ind(df[df["churn"] == 1]["balance"], df[df["churn"] == 0]["balance"], equal_var=False)
chi2_act, p_act, _, _ = stats.chi2_contingency(pd.crosstab(df["active_member"], df["churn"]))
chi2_cnt, p_cnt, _, _ = stats.chi2_contingency(pd.crosstab(df["country"], df["churn"]))

print("=== STATISTICAL HYPOTHESIS VALIDATION ===")
print(f"Age (Churned vs Retained)      -> Welch t = {t_age:.2f}, p = {p_age:.2e}")
print(f"Balance (Churned vs Retained)  -> Welch t = {t_bal:.2f}, p = {p_bal:.2e}")
print(f"Active Status vs Churn         -> Chi2    = {chi2_act:.2f}, p = {p_act:.2e}")
print(f"Country vs Churn               -> Chi2    = {chi2_cnt:.2f}, p = {p_cnt:.2e}")

# 4. Generate 4-Panel Executive EDA Visual
sns.set_theme(style="whitegrid", font_scale=1.0)
fig, axes = plt.subplots(2, 2, figsize=(15, 10))
fig.suptitle("Banking & Brokerage Churn Drivers — Exploratory Analysis (N = 10,000)", fontsize=15, fontweight="bold", y=0.98)

# Panel A: Churn Rate by Country & Activity Status
ax1 = axes[0, 0]
cnt_act = df.groupby(["country", "member_status"])["churn"].mean().mul(100).reset_index()
sns.barplot(data=cnt_act, x="country", y="churn", hue="member_status", palette=["#4F46E5", "#E11D48"], ax=ax1)
ax1.set_title("Churn Rate (%) by Country & Activity Status", fontweight="bold")
ax1.set_ylabel("Churn Rate (%)")
ax1.set_xlabel("")
ax1.set_ylim(0, 48)
for container in ax1.containers:
    ax1.bar_label(container, fmt="%.1f%%", fontsize=9, padding=2)

# Panel B: Product Depth U-Curve
ax2 = axes[0, 1]
prod_df = df.groupby("products_number").agg(churn_rate=("churn", lambda s: s.mean() * 100), count=("customer_id", "count")).reset_index()
bars2 = ax2.bar(prod_df["products_number"].astype(str), prod_df["churn_rate"], color=["#6366F1", "#10B981", "#F59E0B", "#E11D48"], width=0.55)
ax2.set_title("Churn Rate (%) by Number of Products Held", fontweight="bold")
ax2.set_ylabel("Churn Rate (%)")
ax2.set_xlabel("Number of Products")
ax2.set_ylim(0, 112)
for bar, (_, row) in zip(bars2, prod_df.iterrows()):
    ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2, f"{row['churn_rate']:.1f}%\n(n={row['count']})", ha="center", fontsize=9)

# Panel C: Churn Rate & Churned AUM by Age Bracket
ax3 = axes[1, 0]
age_df = df.groupby("age_bracket", observed=False).agg(
    churn_rate=("churn", lambda s: s.mean() * 100),
    churned_aum_m=("balance", lambda s: s[df.loc[s.index, "churn"] == 1].sum() / 1e6)
).reset_index()
bars3 = ax3.bar(age_df["age_bracket"], age_df["churned_aum_m"], color="#94A3B8", alpha=0.75, label="Churned AUM ($M)")
ax3.set_ylabel("Churned Balance / AUM ($ Millions)", color="#475569")
ax3.set_title("Age Bracket: Churned AUM ($M) vs. Churn Rate (%)", fontweight="bold")
ax3_twin = ax3.twinx()
ax3_twin.plot(age_df["age_bracket"], age_df["churn_rate"], color="#E11D48", marker="o", linewidth=2.5, label="Churn Rate (%)")
ax3_twin.set_ylabel("Churn Rate (%)", color="#E11D48")
ax3_twin.set_ylim(0, 68)
ax3_twin.grid(False)
for i, r in age_df.iterrows():
    ax3_twin.annotate(f"{r['churn_rate']:.1f}%", (i, r["churn_rate"] + 2.5), ha="center", color="#E11D48", fontweight="bold", fontsize=9)

# Panel D: Balance Distribution (Retained vs Churned — Funded Accounts)
ax4 = axes[1, 1]
funded = df[df["balance"] > 0]
sns.kdeplot(data=funded, x="balance", hue="churn", fill=True, common_norm=False, palette=["#10B981", "#E11D48"], alpha=0.45, ax=ax4)
ax4.set_title("Funded Account Balance Distribution (Retained vs. Churned)", fontweight="bold")
ax4.set_xlabel("Account Balance ($)")
ax4.legend(title="Status", labels=["Churned (1)", "Retained (0)"])

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig("reports/01_eda_churn_drivers.png", dpi=300)
plt.show()
print("Saved EDA chart to reports/01_eda_churn_drivers.png")