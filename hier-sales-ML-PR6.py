# clustering_sales.py
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt

def read_csv_with_fallback(path, encodings=('utf-8','cp1252','latin-1')):
    last_exc = None
    for enc in encodings:
        try:
            return pd.read_csv(path, encoding=enc)
        except Exception as e:
            last_exc = e
    # final attempt with python engine and replace errors
    try:
        return pd.read_csv(path, engine='python', encoding='utf-8', errors='replace')
    except Exception:
        raise last_exc if last_exc is not None else RuntimeError('Failed to read CSV')


df = read_csv_with_fallback("sales_data_sample.csv")

# Choose numeric columns (preferred list or fall back to first numeric cols)
preferred = ['QUANTITYORDERED','PRICEEACH','SALES']  # adjust based on dataset
cols = [c for c in preferred if c in df.columns]
if not cols:
    numeric = df.select_dtypes(include=[np.number]).columns.tolist()
    if len(numeric) >= 3:
        cols = numeric[:3]
    else:
        raise RuntimeError(f"Couldn't find preferred columns {preferred} and not enough numeric columns found: {numeric}")

X = df[cols].dropna()

# Scale
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Elbow method
inertias = []
K = range(1,11)
for k in K:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    inertias.append(km.inertia_)

plt.plot(K, inertias, 'o-')
plt.xlabel('k'); plt.ylabel('Inertia'); plt.title('Elbow method')
plt.show()

# Choose k (say k=3 after elbow)
k = 3
kmeans = KMeans(n_clusters=k, random_state=42)
labels_km = kmeans.fit_predict(X_scaled)
print("Silhouette score (KMeans):", silhouette_score(X_scaled, labels_km))

# Hierarchical (agglomerative)
agg = AgglomerativeClustering(n_clusters=k, linkage='ward')
labels_agg = agg.fit_predict(X_scaled)
print("Silhouette score (Agglomerative):", silhouette_score(X_scaled, labels_agg))
