# Section D - Step 2: Corrected and tested version
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

rng = np.random.default_rng(42)
df = pd.DataFrame({
    "monthly_orders": rng.integers(1, 40, 160),
    "avg_spend": rng.uniform(100, 1000, 160),
    "avg_rating": rng.uniform(1, 5, 160)
})

features = df[["monthly_orders", "avg_spend", "avg_rating"]]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(features)

# Elbow Method: use a fixed random_state for repeatable results.
k_values = range(2, 10)
inertias = []
for k in k_values:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    inertias.append(km.inertia_)

plt.figure(figsize=(7, 5))
plt.plot(list(k_values), inertias, marker="o")
plt.xlabel("Number of clusters (k)")
plt.ylabel("Inertia")
plt.title("Elbow Method - Standardised Customer Data")
plt.xticks(list(k_values))
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("sectionD_elbow.png", dpi=150)
plt.close()

# For this example, use k=3 and fit on scaled features.
final_kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df["cluster"] = final_kmeans.fit_predict(X_scaled)

counts = df["cluster"].value_counts().sort_index()
print("Customers in each cluster:")
print(counts)

# Convert centres back to original units for easier interpretation.
centres_original = scaler.inverse_transform(final_kmeans.cluster_centers_)
centres_df = pd.DataFrame(
    centres_original,
    columns=["monthly_orders", "avg_spend", "avg_rating"]
)
print("\nCluster centroids (original units):")
print(centres_df.round(2))

pca = PCA(n_components=2)
points = pca.fit_transform(X_scaled)

plt.figure(figsize=(7, 5))
for cluster_id in sorted(df["cluster"].unique()):
    mask = df["cluster"] == cluster_id
    plt.scatter(points[mask, 0], points[mask, 1], label=f"Cluster {cluster_id}", alpha=0.75)
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("Customer Clusters - PCA Visualisation")
plt.legend()
plt.tight_layout()
plt.savefig("sectionD_pca.png", dpi=150)
plt.close()
