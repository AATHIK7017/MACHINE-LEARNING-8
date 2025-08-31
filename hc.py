import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import AgglomerativeClustering

# Sample DataFrame (your dataset)
data = {
    'X': [1, 1.5, 3, 5, 3.5, 4.5, 3.5],
    'Y': [1, 2, 4, 7, 5, 5, 4.5]
}
df = pd.DataFrame(data)

# Apply Hierarchical Clustering (Agglomerative)
cluster = AgglomerativeClustering(n_clusters=3, metric='euclidean', linkage='ward')
df['Cluster'] = cluster.fit_predict(df)

# Plot the clusters
plt.figure(figsize=(8, 5))
plt.scatter(df['X'], df['Y'], c=df['Cluster'], cmap='rainbow', s=80, edgecolors='black')
plt.title("Hierarchical Clustering (Agglomerative)")
plt.xlabel("X")
plt.ylabel("Y")
plt.show()

# Show clustered DataFrame
print(df)
