import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
from statsmodels.tsa.seasonal import STL

# =========================
# 1. LOAD REAL DATA
# =========================
def load_oschadbank(path="Oschadbank (USD).xls"):
    df = pd.read_excel(path)
    df = df.select_dtypes(include=[np.number]).dropna()

    return {
        "USD Buy": df.iloc[:, 0].values,
        "USD Sell": df.iloc[:, 1].values,
        "USD NBU": df.iloc[:, 2].values
    }

# =========================
# 2. BASIC STATISTICS
# =========================
def stats(y):
    return {
        "mean": np.mean(y),
        "std": np.std(y),
        "var": np.var(y)
    }

# =========================
# 3. SYNTHETIC SERIES
# =========================
def generate_synthetic(y):
    mu = np.mean(y)
    sigma = np.std(y)
    noise = np.random.normal(0, sigma, len(y))
    return mu + noise

# =========================
# 4. METRICS
# =========================
def rmse(y, y_hat):
    return np.sqrt(mean_squared_error(y, y_hat))

def mean_error(y, y_hat):
    return np.mean(y - y_hat)

# =========================
# 5. PROCESS ONE SERIES
# =========================
def analyze_series(name, y):
    t = np.arange(len(y))

    print(f"\n==== {name} ====")
    print(stats(y))

    # --- Decomposition ---
    stl = STL(y, period=max(5, len(y)//10))
    res = stl.fit()

    plt.figure(figsize=(10, 6))
    res.plot()
    plt.suptitle(f"{name} — STL decomposition")
    plt.show()

    # --- Synthetic ---
    y_syn = generate_synthetic(y)

    r = rmse(y, y_syn)
    me = mean_error(y, y_syn)

    print(f"RMSE(real vs synth): {r:.4f}")
    print(f"Mean Error: {me:.4f}")

    plt.figure(figsize=(10, 4))
    plt.plot(y, label="Real")
    plt.plot(y_syn, label="Synthetic", alpha=0.7)
    plt.legend()
    plt.title(f"{name} — Real vs Synthetic")
    plt.grid(True)
    plt.show()

    return {
        "mean": np.mean(y),
        "std": np.std(y),
        "rmse": r,
        "me": me
    }

# =========================
# 6. CORRELATION + CLUSTERING
# =========================
def correlation_and_clustering(data):
    df = pd.DataFrame(data)

    # --- Correlation ---
    corr = df.corr()

    plt.figure(figsize=(6, 5))
    plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    plt.colorbar()
    plt.xticks(range(len(corr)), corr.columns, rotation=45)
    plt.yticks(range(len(corr)), corr.columns)
    plt.title("Correlation matrix")
    plt.show()

    # --- Clustering ---
    features = df.apply(lambda x: [x.mean(), x.std()], axis=0).T
    X = StandardScaler().fit_transform(features)

    labels = KMeans(n_clusters=2, random_state=42).fit_predict(X)

    print("\nClustering result:")
    for name, lab in zip(features.index, labels):
        print(f"{name}: cluster {lab}")

    # --- Visualization of clustering ---
    plt.figure(figsize=(7, 5))

    for i, name in enumerate(features.index):
        plt.scatter(
            features.iloc[i, 0],  # mean
            features.iloc[i, 1],  # std
            c=f"C{labels[i]}",
            s=120
        )
        plt.text(
            features.iloc[i, 0],
            features.iloc[i, 1],
            name,
            fontsize=10,
            ha='right'
        )

    plt.xlabel("Mean value")
    plt.ylabel("Standard deviation")
    plt.title("Кластеризація часових рядів")
    plt.grid(True)
    plt.show()

# =========================
# MAIN
# =========================
def main():
    np.random.seed(42)

    data = load_oschadbank()

    results = {}
    for name, y in data.items():
        results[name] = analyze_series(name, y)

    correlation_and_clustering(data)

    print("\nVERIFICATION:")
    for k, v in results.items():
        print(f"{k}: Mean Error ≈ {v['me']:.4f}")

if __name__ == "__main__":
    main()
