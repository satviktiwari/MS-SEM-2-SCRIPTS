import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import numpy as np

# 1. Load dataset
df = pd.read_csv('k_means.csv')

# 2. Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df)

# 3. KMeans clustering for K in {2, 3, 4, 5, 6}
Ks = [2, 3, 4, 5, 6]
inertias = []
silhouette_scores = []
cluster_counts = []

for k in Ks:
    kmeans = KMeans(
        n_clusters=k,
        init='random',
        random_state=9001,
        n_init=20
    )
    labels = kmeans.fit_predict(X_scaled)
    inertia = kmeans.inertia_
    inertias.append(inertia)
    # Silhouette score is only defined for K > 1
    sil_score = silhouette_score(X_scaled, labels)
    silhouette_scores.append(sil_score)
    # Cluster counts
    counts = np.bincount(labels)
    cluster_counts.append(counts)
    print(f"K={k}: Inertia={inertia:.2f}, Silhouette Score={sil_score:.4f}, Cluster Counts={counts}")

# 4. Elbow method: compute drop in inertia
drops = np.diff(inertias)
largest_drop_idx = np.argmin(drops)  # most negative drop
optimal_K = Ks[largest_drop_idx]

print("\nInertia values:", inertias)
print("Drops in inertia:", drops)
print(f"Optimal K by elbow method: {optimal_K}")

# 5. (Already printed cluster counts above)

# Find K with highest silhouette score
best_silhouette_idx = np.argmax(silhouette_scores)
best_K = Ks[best_silhouette_idx]
best_score = silhouette_scores[best_silhouette_idx]
print(f"\nK with highest average silhouette score: {best_K} (score={best_score:.4f})")

# Print drop in inertia for each K transition
for i in range(len(drops)):
    print(f"Drop from K={Ks[i]} to K={Ks[i+1]}: {drops[i]:.2f}")

# Identify all K values where the largest drop occurs
max_drop = np.min(drops)
elbow_Ks = [Ks[i] for i, d in enumerate(drops) if d == max_drop]
print(f"\nMost prominent elbow(s) at K =", elbow_Ks)
