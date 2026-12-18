import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# 1. Load clustered customer output from Phase 4
df = pd.read_csv("data/clustered_customers.csv")
total_churned_aum = df.loc[df["churn"] == 1, "balance"].sum()

# 2. Retention planning assumptions (illustrative scenarios)
strategy_config = {
    "High-Bal Dormant (Risk)": {"reduction": 0.20, "action": "RM Outreach + Cross-Sell 2nd Product"},
    "Dormant Multi-Product":   {"reduction": 0.15, "action": "Fee Audit + Exit-Friction Review (3-4 Prods)"},
    "Active High-Bal Core":    {"reduction": 0.10, "action": "Loyalty Yield Tier + Wealth Advisory"},
    "Active Low-Bal / Txn":    {"reduction": 0.00, "action": "Automated Digital Nudge (Low Cost)"}
}
NIM_RATE = 0.02  # Illustrative 2.0% annual Net Interest Margin

rows = []
for seg, cfg in strategy_config.items():
    sub = df[df["segment_name"] == seg]
    churned_sub = sub[sub["churn"] == 1]
    churned_aum = churned_sub["balance"].sum()
    saved_aum = churned_aum * cfg["reduction"]
    rows.append({
        "Segment": seg,
        "Customers": len(sub),
        "Churned_Count": len(churned_sub),
        "Churned_AUM_M": churned_aum / 1e6,
        "Target_Reduction_Pct": cfg["reduction"] * 100,
        "Est_Saved_Customers": round(len(churned_sub) * cfg["reduction"]),
        "Recoverable_AUM_M": saved_aum / 1e6,
        "Est_Annual_NIM_K": (saved_aum * NIM_RATE) / 1e3,
        "Action": cfg["action"]
    })

roi_df = pd.DataFrame(rows).sort_values("Churned_AUM_M", ascending=False).reset_index(drop=True)
print("=== RETENTION STRATEGY & RECOVERABLE AUM SUMMARY (BASE CASE) ===")
print(roi_df[["Segment", "Customers", "Churned_Count", "Churned_AUM_M", "Target_Reduction_Pct", "Est_Saved_Customers", "Recoverable_AUM_M", "Est_Annual_NIM_K"]].round(2).to_string(index=False))

print(f"\nTotal Churned AUM: ${total_churned_aum/1e6:.2f}M")
print(f"Total Blended Recoverable AUM: ${roi_df['Recoverable_AUM_M'].sum():.2f}M ({roi_df['Recoverable_AUM_M'].sum()/(total_churned_aum/1e6)*100:.1f}% of churned AUM)")
print(f"Est. Saved Customers: {roi_df['Est_Saved_Customers'].sum()}")
print(f"Est. Annual NIM Preserved (2.0% NIM): ${roi_df['Est_Annual_NIM_K'].sum():.1f}K")

# Scenario sensitivity band across funded segments (C1, C3, C0)
c1_aum = roi_df.loc[roi_df["Segment"] == "High-Bal Dormant (Risk)", "Churned_AUM_M"].values[0]
c3_aum = roi_df.loc[roi_df["Segment"] == "Dormant Multi-Product", "Churned_AUM_M"].values[0]
c0_aum = roi_df.loc[roi_df["Segment"] == "Active High-Bal Core", "Churned_AUM_M"].values[0]

cons = (c1_aum + c3_aum + c0_aum) * 0.10
base = c1_aum * 0.20 + c3_aum * 0.15 + c0_aum * 0.10
opt  = c1_aum * 0.30 + c3_aum * 0.20 + c0_aum * 0.15

print("\n=== SCENARIO BAND (FUNDED SEGMENTS C1 / C3 / C0) ===")
print(f"Conservative (10% flat):          ${cons:.2f}M AUM saved | ${cons*1e6*NIM_RATE/1e3:.1f}K est. annual NIM")
print(f"Base Case (20% / 15% / 10%):      ${base:.2f}M AUM saved | ${base*1e6*NIM_RATE/1e3:.1f}K est. annual NIM")
print(f"Optimistic (30% / 20% / 15%):     ${opt:.2f}M AUM saved | ${opt*1e6*NIM_RATE/1e3:.1f}K est. annual NIM")

# 3. Export summary CSV for reporting/portfolio
roi_df.round(2).to_csv("reports/retention_roi_summary.csv", index=False)

# 4. Generate 2-Panel Executive Chart
sns.set_theme(style="whitegrid", font_scale=0.95)
fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
fig.suptitle("Targeted Retention Sizing & High-Risk Sub-Segments (Illustrative Scenarios)", fontsize=14, fontweight="bold", y=1.02)

# Panel A: Cluster 1 Country x Age Churn Heatmap
c1 = df[df["segment_name"] == "High-Bal Dormant (Risk)"].copy()
c1["age_bracket"] = pd.cut(c1["age"], bins=[17, 29, 39, 49, 59, 100], labels=["<30", "30-39", "40-49", "50-59", "60+"])
heat_data = c1.pivot_table(index="country", columns="age_bracket", values="churn", aggfunc="mean", observed=False) * 100
sns.heatmap(heat_data, annot=True, fmt=".1f", cmap="YlOrRd", vmin=10, vmax=95, cbar_kws={"label": "Churn Rate (%)"}, ax=axes[0])
axes[0].set_title("Cluster 1 (High-Bal Dormant): Churn % Heatmap", fontweight="bold")
axes[0].set_xlabel("Age Bracket")
axes[0].set_ylabel("")

# Panel B: Churned AUM vs. Recoverable Target
y_pos = np.arange(len(roi_df))
axes[1].barh(y_pos - 0.18, roi_df["Churned_AUM_M"], height=0.35, color="#CBD5E1", label="Current Churned AUM ($M)")
axes[1].barh(y_pos + 0.18, roi_df["Recoverable_AUM_M"], height=0.35, color="#10B981", label="Est. Recoverable AUM ($M, Base Case)")
axes[1].set_yticks(y_pos)
axes[1].set_yticklabels(roi_df["Segment"])
axes[1].invert_yaxis()
axes[1].set_xlim(0, 108)
axes[1].set_xlabel("Balance / AUM ($ Millions)")
axes[1].set_title("Churned AUM vs. Recoverable Target (Base Case)", fontweight="bold")
axes[1].legend(loc="lower right", fontsize=8.5)
for i, row in roi_df.iterrows():
    axes[1].text(row["Churned_AUM_M"] + 1.2, i - 0.18, f"${row['Churned_AUM_M']:.1f}M", va="center", fontsize=8.5, color="#475569")
    axes[1].text(row["Recoverable_AUM_M"] + 1.2, i + 0.18, f"${row['Recoverable_AUM_M']:.1f}M ({int(row['Target_Reduction_Pct'])}%)", va="center", fontsize=8.5, fontweight="bold", color="#047857")

plt.tight_layout()
plt.savefig("reports/03_retention_strategy_roi.png", dpi=300, bbox_inches="tight")
plt.show()
print("Saved reports/retention_roi_summary.csv and reports/03_retention_strategy_roi.png")