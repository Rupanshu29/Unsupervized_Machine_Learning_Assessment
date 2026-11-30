# Section D - Step 1: AI's initial draft (before testing)
# Prompt used: "Write a Python program for food delivery customer segmentation
# using K-Means. Include the Elbow Method, print cluster counts and centroids,
# and visualise the clusters in 2D using PCA."

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

rng = np.random.default_rng(42)
df = pd.DataFrame({
    "monthly_orders": rng.integers(1, 40, 160),
    "avg_spend": rng.uniform(100, 1000, 160),
    "avg_rating": rng.uniform(1, 5, 160)
})

X = df[["monthly_orders", "avg_spend", "avg_rating"]]

# Initial draft: raw features are used, which can let avg_spend dominate.
inertias = []
for k in range(2, 10):
    km = KMeans(n_clusters=k, n_init=10)
    km.fit(X)
    inertias.append(km.inertia_)

plt.plot(range(2, 10), inertias, marker="o")
plt.xlabel("k")
plt.ylabel("Inertia")
plt.title("Elbow Method")
plt.show()

final_kmeans = KMeans(n_clusters=3, n_init=10)
df["cluster"] = final_kmeans.fit_predict(X)
print(df["cluster"].value_counts())
print(final_kmeans.cluster_centers_)

pca = PCA(n_components=2)
points = pca.fit_transform(X)
plt.scatter(points[:, 0], points[:, 1], c=df["cluster"])
plt.title("Customer Clusters")
plt.show()
