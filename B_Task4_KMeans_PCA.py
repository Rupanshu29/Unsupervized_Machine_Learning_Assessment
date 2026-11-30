# Section B - Task 4: Customer Segmentation with K-Means and PCA
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

rng = np.random.default_rng(42)

# Three customer patterns are used to make the sample interpretable.
group_sizes = [60, 55, 55]
centres = [
    (5, 220, 4.6),       # occasional, lower-spend customers
    (18, 480, 4.2),      # regular customers
    (35, 850, 4.7)       # frequent, higher-spend customers
]
rows = []
for size, centre in zip(group_sizes, centres):
    monthly = rng.normal(centre[0], 3.0, size).clip(1, 60).round().astype(int)
    spend = rng.normal(centre[1], 65, size).clip(80, 1500)
    rating = rng.normal(centre[2], 0.25, size).clip(1.0, 5.0)
    rows.extend(zip(monthly, spend, rating))

df = pd.DataFrame(rows, columns=[
    "monthly_orders", "avg_order_value", "avg_delivery_rating"
])

features = df[["monthly_orders", "avg_order_value", "avg_delivery_rating"]]
scaler = StandardScaler()
scaled_data = scaler.fit_transform(features)

# Elbow method: k starts at 2 as required.
k_values = range(2, 10)
inertias = []
for k in k_values:
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    model.fit(scaled_data)
    inertias.append(model.inertia_)

plt.figure(figsize=(7, 5))
plt.plot(list(k_values), inertias, marker="o")
plt.xlabel("Number of clusters (k)")
plt.ylabel("Inertia")
plt.title("Elbow Method for Customer Segmentation")
plt.xticks(list(k_values))
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("task4_elbow.png", dpi=150)
plt.close()

# The sample data was generated around three customer groups.
optimal_k = 3
final_model = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
df["cluster"] = final_model.fit_predict(scaled_data)

pca = PCA(n_components=2)
coordinates = pca.fit_transform(scaled_data)
df["PC1"] = coordinates[:, 0]
df["PC2"] = coordinates[:, 1]

plt.figure(figsize=(7, 5))
for cluster_id in sorted(df["cluster"].unique()):
    subset = df[df["cluster"] == cluster_id]
    plt.scatter(subset["PC1"], subset["PC2"], label=f"Cluster {cluster_id}", alpha=0.75)
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("Food Delivery Customer Segments (PCA)")
plt.legend()
plt.tight_layout()
plt.savefig("task4_pca_clusters.png", dpi=150)
plt.close()

print("Inertia values:")
for k, inertia in zip(k_values, inertias):
    print(f"k={k}: {inertia:.2f}")

print(f"\nSelected k = {optimal_k}")
print("\nCustomer count in each cluster:")
print(df["cluster"].value_counts().sort_index())

centroids_scaled = final_model.cluster_centers_
centroids_original = scaler.inverse_transform(centroids_scaled)
centroid_df = pd.DataFrame(
    centroids_original,
    columns=["monthly_orders", "avg_order_value", "avg_delivery_rating"]
)
print("\nCluster centroids in original units:")
print(centroid_df.round(2).to_string(index=True))
print("\nSaved plots: task4_elbow.png and task4_pca_clusters.png")
