import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score



# 1. Load dataset
data_path = "data/Bank Customer Churn Prediction.csv" if os.path.exists("data/Bank Customer Churn Prediction.csv") else "Bank Customer Churn Prediction.csv"
df = pd.read_csv(data_path)

# 2. Select & scale behavioral features
features = ["age", "balance", "products_number", "active_member", "tenure"]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df[features])

# 3. Elbow Method & Silhouette Score (k = 2 to 6)
k_range = range(2, 7)
inertias, sil_scores = [], []
print("=== ELBOW & SILHOUETTE EVALUATION ===")
for k in k_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)
    sil = silhouette_score(X_scaled, labels, sample_size=3000, random_state=42)
    inertias.append(km.inertia_)
    sil_scores.append(sil)
    print(f"k={k} | Inertia={km.inertia_:.1f} | Silhouette={sil:.4f}")

# 4. Fit Final K-Means Model (k = 4)
km_final = KMeans(n_clusters=4, random_state=42, n_init=10)
df["cluster"] = km_final.fit_predict(X_scaled)

# Map business persona labels
persona_map = {
    0: "Active High-Bal Core",
    1: "High-Bal Dormant (Risk)",
    2: "Active Low-Bal / Txn",
    3: "Dormant Multi-Product"
}
df["segment_name"] = df["cluster"].map(persona_map)

# 5. Summary Profile Table
profile = df.groupby(["cluster", "segment_name"]).agg(
    customers=("customer_id", "count"),
    avg_age=("age", "mean"),
    avg_balance=("balance", "mean"),
    active_pct=("active_member", lambda s: s.mean() * 100),
    avg_products=("products_number", "mean"),
    churn_rate_pct=("churn", lambda s: s.mean() * 100),
    churned_aum_m=("balance", lambda s: s[df.loc[s.index, "churn"] == 1].sum() / 1e6),
    total_aum_m=("balance", lambda s: s.sum() / 1e6)
).round(2).reset_index()

print("\n=== CUSTOMER SEGMENT PROFILES (k=4) ===")
print(profile.to_string(index=False))

# Export clustered dataset for downstream reporting / BI
df.to_csv("data/clustered_customers.csv", index=False)
print("\nSaved clustered dataset to data/clustered_customers.csv")

# 6. Generate 3-Panel Segmentation Visual
sns.set_theme(style="whitegrid", font_scale=0.95)
fig, axes = plt.subplots(1, 3, figsize=(17, 5.5))
fig.suptitle("K-Means Customer Segmentation & Churn Exposure (k = 4)", fontsize=14, fontweight="bold", y=1.02)

# Panel A: Elbow Curve
axes[0].plot(list(k_range), inertias, marker="o", color="#4F46E5", linewidth=2.5)
axes[0].axvline(4, color="#E11D48", linestyle="--", label="Selected k=4")
axes[0].set_title("Elbow Method (Inertia)", fontweight="bold")
axes[0].set_xlabel("Number of Clusters (k)")
axes[0].set_ylabel("Inertia")
axes[0].legend()

# Panel B: Churn Rate % by Segment
order = profile.sort_values("churn_rate_pct", ascending=False)
bars_b = axes[1].barh(order["segment_name"], order["churn_rate_pct"], color=["#E11D48", "#F59E0B", "#4F46E5", "#10B981"])
axes[1].set_title("Churn Rate (%) by Persona", fontweight="bold")
axes[1].set_xlabel("Churn Rate (%)")
axes[1].set_xlim(0, 45)
axes[1].invert_yaxis()
for bar in bars_b:
    axes[1].text(bar.get_width() + 0.8, bar.get_y() + bar.get_height() / 2, f"{bar.get_width():.1f}%", va="center", fontweight="bold")

# Panel C: Churned AUM ($M) by Segment
bars_c = axes[2].barh(order["segment_name"], order["churned_aum_m"], color=["#E11D48", "#F59E0B", "#4F46E5", "#10B981"])
axes[2].set_title("Churned AUM ($ Millions) by Persona", fontweight="bold")
axes[2].set_xlabel("Churned Balance ($M)")
axes[2].set_xlim(0, 105)
axes[2].invert_yaxis()
for bar in bars_c:
    axes[2].text(bar.get_width() + 1.5, bar.get_y() + bar.get_height() / 2, f"${bar.get_width():.1f}M", va="center", fontweight="bold")

plt.tight_layout()
plt.savefig("reports/02_kmeans_segmentation.png", dpi=300, bbox_inches="tight")
plt.show()
print("Saved segmentation chart to reports/02_kmeans_segmentation.png")