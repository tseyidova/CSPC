import pandas as pd
from sklearn.datasets import load_wine

wine = load_wine(as_frame=True)
X = wine.data
cultivar = wine.target

print(wine.DESCR)
print(X.shape)
print(X.describe().T)

from sklearn.decomposition import PCA

pca_raw = PCA()
pca_raw.fit(X)

print(pca_raw.explained_variance_ratio_)

loadings = pd.Series(pca_raw.components_[0], index=X.columns)
print(loadings.sort_values())

import numpy as np
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
Z = scaler.fit_transform(X)

print(Z.mean(axis=0).round(6))
print(Z.std(axis=0).round(6))

pca = PCA()
pca.fit(Z)

ratios = pca.explained_variance_ratio_
cumulative = np.cumsum(ratios)

result = pd.DataFrame({"ratio": ratios, "cumulative": cumulative},
                      index=[f"PC{i+1}" for i in range(len(ratios))])
print(result)

import os
import matplotlib.pyplot as plt

os.makedirs("results", exist_ok=True)

components = np.arange(1, len(ratios) + 1)

fig, ax = plt.subplots(figsize=(8, 5))
ax.bar(components, ratios, label="Individual")
ax.plot(components, cumulative, marker="o", color="red", label="Cumulative")
ax.axhline(0.9, linestyle="--", color="gray", label="90%")
ax.set_xlabel("Principal component")
ax.set_ylabel("Explained variance ratio")
ax.set_xticks(components)
ax.legend()
fig.tight_layout()
fig.savefig("results/scree_plot.png", dpi=150)

loadings = pd.DataFrame(pca.components_[:2].T,
                        index=X.columns,
                        columns=["PC1", "PC2"])

print(loadings.sort_values("PC1"))
print(loadings.sort_values("PC2"))

scores = pca.transform(Z)

fig, ax = plt.subplots(figsize=(7, 6))
ax.scatter(scores[:, 0], scores[:, 1], color="steelblue", alpha=0.7)
ax.set_xlabel("PC1")
ax.set_ylabel("PC2")
ax.set_title("Wines on the PC1-PC2 plane")
fig.tight_layout()
fig.savefig("results/pca_scatter.png", dpi=150)
from sklearn.cluster import KMeans

inertias = []
for seed in range(8):
    km_single = KMeans(n_clusters=3, init="k-means++", n_init=1, random_state=seed)
    km_single.fit(Z)
    inertias.append(km_single.inertia_)

print(np.round(inertias, 3))
ks = list(range(1, 11))
inertia_k = []
for k in ks:
    km_k = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=0)
    km_k.fit(Z)
    inertia_k.append(km_k.inertia_)

print(np.round(inertia_k, 1))

fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(ks, inertia_k, marker="o")
ax.set_xlabel("k")
ax.set_ylabel("Inertia")
ax.set_xticks(ks)
fig.tight_layout()
fig.savefig("results/elbow.png", dpi=150)

km = KMeans(n_clusters=3, init="k-means++", n_init=10, random_state=0)
km.fit(Z)

print(np.bincount(km.labels_))

centers = pd.DataFrame(scaler.inverse_transform(km.cluster_centers_),
                       columns=X.columns)
print(centers.round(2).T)

fig, ax = plt.subplots(figsize=(7, 6))
scatter = ax.scatter(scores[:, 0], scores[:, 1], c=km.labels_, cmap="viridis", alpha=0.8)
ax.set_xlabel("PC1")
ax.set_ylabel("PC2")
ax.set_title("K-Means clusters (k=3) on the PC1-PC2 plane")
ax.legend(*scatter.legend_elements(), title="Cluster")
fig.tight_layout()
fig.savefig("results/pca_clusters.png", dpi=150)

table_scaled = pd.crosstab(cultivar, km.labels_)
print(table_scaled)

agreement_scaled = table_scaled.max(axis=0).sum() / len(cultivar)
print(round(agreement_scaled, 3))

km_raw = KMeans(n_clusters=3, init="k-means++", n_init=10, random_state=0)
km_raw.fit(X)

table_raw = pd.crosstab(cultivar, km_raw.labels_)
print(table_raw)

agreement_raw = table_raw.max(axis=0).sum() / len(cultivar)
print(round(agreement_raw, 3))
km_pca = KMeans(n_clusters=3, init="k-means++", n_init=10, random_state=0)
km_pca.fit(scores[:, :2])

table_pca = pd.crosstab(cultivar, km_pca.labels_)
print(table_pca)

agreement_pca = table_pca.max(axis=0).sum() / len(cultivar)
print(round(agreement_pca, 3))
agreement_df = pd.DataFrame({
    "version": ["scaled data", "raw data", "first 2 PCs of scaled data"],
    "agreement": [round(agreement_scaled, 3),
                  round(agreement_raw, 3),
                  round(agreement_pca, 3)],
})

print(agreement_df)
agreement_df.to_csv("results/B_agreement.csv", index=False)

from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier

X_train, X_test, y_train, y_test = train_test_split(
    X, cultivar, test_size=0.25, random_state=42, stratify=cultivar)

knn_plain = make_pipeline(StandardScaler(), KNeighborsClassifier(5))
knn_plain.fit(X_train, y_train)
print("KNN on 13 scaled features:", round(knn_plain.score(X_test, y_test), 3))

knn_pca = make_pipeline(StandardScaler(), PCA(n_components=2), KNeighborsClassifier(5))
knn_pca.fit(X_train, y_train)
print("KNN on 2 PCs:", round(knn_pca.score(X_test, y_test), 3))