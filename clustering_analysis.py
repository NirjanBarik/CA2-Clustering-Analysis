# ==========================================
# Advanced Clustering Analysis
# Subject: Data Warehousing & Data Mining
# Student: Nirjan Barik
# Roll: 10200123032
# ==========================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import dendrogram, linkage

# ------------------------------------------
# 1. Load Dataset
# ------------------------------------------


df = pd.read_csv("dataset/Mall_Customers.csv")

print("Dataset Preview:")
print(df.head())

# ------------------------------------------
# 2. Data Preprocessing
# ------------------------------------------

# Drop CustomerID
df = df.drop("CustomerID", axis=1)

# Encode Gender
df["Gender"] = df["Gender"].map({"Male": 0, "Female": 1})

# Select important features
X = df[["Annual Income (k$)", "Spending Score (1-100)"]]

# Feature Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ------------------------------------------
# 3. K-Means Clustering
# ------------------------------------------

wcss = []
for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

# Elbow Plot
plt.figure()
plt.plot(range(1, 11), wcss)
plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.show()

# Final KMeans with optimal k=5
kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
kmeans_labels = kmeans.fit_predict(X_scaled)

print("KMeans Silhouette Score:",
      silhouette_score(X_scaled, kmeans_labels))

# ------------------------------------------
# 4. Hierarchical Clustering
# ------------------------------------------

hc = AgglomerativeClustering(n_clusters=5, linkage='ward')
hc_labels = hc.fit_predict(X_scaled)

print("Hierarchical Silhouette Score:",
      silhouette_score(X_scaled, hc_labels))

# Dendrogram
plt.figure()
linked = linkage(X_scaled, method='ward')
dendrogram(linked)
plt.title("Dendrogram")
plt.show()

# ------------------------------------------
# 5. DBSCAN Clustering
# ------------------------------------------

dbscan = DBSCAN(eps=0.5, min_samples=5)
dbscan_labels = dbscan.fit_predict(X_scaled)

# Remove noise for silhouette calculation
if len(set(dbscan_labels)) > 1:
    print("DBSCAN Silhouette Score:",
          silhouette_score(X_scaled, dbscan_labels))
else:
    print("DBSCAN did not form proper clusters.")

# ------------------------------------------
# 6. Visualization
# ------------------------------------------

plt.figure()
plt.scatter(X_scaled[:, 0], X_scaled[:, 1],
            c=kmeans_labels)
plt.title("KMeans Clustering Result")
plt.xlabel("Annual Income (Scaled)")
plt.ylabel("Spending Score (Scaled)")
plt.show()

print("Clustering Analysis Completed Successfully.")