"""K-Means on synthetic blobs: elbow method, silhouette score and ARI."""
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.preprocessing import StandardScaler

X, real_labels = make_blobs(n_samples=300, centers=4, cluster_std=0.75, random_state=42)
X_scaled = StandardScaler().fit_transform(X)

inertias, results = [], []
for k in range(1, 9):
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = model.fit_predict(X_scaled)
    inertias.append(model.inertia_)
    if k > 1:
        results.append({"K": k,
                        "Silhouette": round(silhouette_score(X_scaled, labels), 3),
                        "ARI": round(adjusted_rand_score(real_labels, labels), 3)})
print(pd.DataFrame(results))

plt.plot(range(1, 9), inertias, marker="o")
plt.xlabel("K")
plt.ylabel("Inertia")
plt.title("Elbow method")
plt.show()

model = KMeans(n_clusters=4, random_state=42, n_init=10)
labels = model.fit_predict(X_scaled)
plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=labels, s=22)
plt.scatter(*model.cluster_centers_.T, marker="X", s=150, c="red")
plt.title("K-Means, K=4")
plt.show()
