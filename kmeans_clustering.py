# kmeans_clustering.py
"""
K-Means Clustering Module
Demonstrates unsupervised customer segmentation using KMeans and cluster visualization with Matplotlib.
"""

import os
import pandas as pd
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

# Path resolution
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "customer_segmentation_100.csv")

df = pd.read_csv(DATASET_PATH)

# Select Clustering Features
X = df[['Age', 'Annual_Income_k$', 'Spending_Score']]

# Model Initialization & Fitting
k_model = KMeans(n_clusters=3, random_state=42)
k_model.fit(X)

print("Cluster Center Coordinates (Age | Annual_Income_k$ | Spending_Score):")
print(k_model.cluster_centers_)

# Predict Cluster for Sample Customer
test_customer = [[24, 25, 85]]
prediction = k_model.predict(test_customer)
print(f"\nSample Customer {test_customer[0]} assigned to Cluster: {prediction[0]}")

# Attach Cluster Labels to DataFrame
df['Cluster'] = k_model.labels_

# Visualization (Scatter Plot)
plt.figure(figsize=(8, 6))
plt.scatter(df['Annual_Income_k$'], df['Spending_Score'], c=df['Cluster'], s=70, cmap='viridis', label='Customers')
plt.scatter(
    k_model.cluster_centers_[:, 1],
    k_model.cluster_centers_[:, 2],
    marker='X',
    s=250,
    color='black',
    label='Centroids'
)
plt.title('Customer Segmentation via K-Means')
plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score')
plt.legend()
plt.tight_layout()

# Save plot output
plot_path = os.path.join(BASE_DIR, "outputs", "customer_clusters.png")
os.makedirs(os.path.dirname(plot_path), exist_ok=True)
plt.savefig(plot_path)
print(f"Cluster visualization saved to: {plot_path}")
