import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import mean_squared_error, r2_score
from statsmodels.tsa.holtwinters import SimpleExpSmoothing, Holt

plt.style.use("ggplot")
np.random.seed(42)

# =====================================================
# 1. SYNTHETIC DATA (VARIANT CONDITIONS)
# =====================================================
def generate_synthetic_series(trend_type, noise_type, n=200):
    t = np.arange(n)

    # --- Trend ---
    if trend_type == "constant":
        trend = np.ones(n) * 30
    elif trend_type == "quadratic":
        trend = 0.001 * t**2 + 20
    else:
        raise ValueError("Unknown trend")

    # --- Noise ---
    if noise_type == "uniform":
        noise = np.random.uniform(-2, 2, n)
    elif noise_type == "normal":
        noise = np.random.normal(0, 1.5, n)
    else:
        raise ValueError("Unknown noise")

    return trend + noise


# =====================================================
# 2. EXPONENTIAL SMOOTHING (SYNTHETIC)
# =====================================================
def smooth_and_plot_synthetic(y, title):
    ses = SimpleExpSmoothing(y).fit()
    holt = Holt(y).fit()

    plt.figure(figsize=(10, 4))
    plt.plot(y, label="Synthetic data")
    plt.plot(ses.fittedvalues, label="SES")
    plt.plot(holt.fittedvalues, label="Holt")
    plt.title(title)
    plt.legend()
    plt.show()


# =====================================================
# 3. LOAD REAL DATA (LR1–2)
# =====================================================
def load_oschadbank(path="Oschadbank (USD).xls"):
    df = pd.read_excel(path)
    df = df.select_dtypes(include=[np.number]).dropna()

    return {
        "USD Buy": df.iloc[:, 0].values,
        "USD Sell": df.iloc[:, 1].values,
        "USD NBU": df.iloc[:, 2].values,
    }


# =====================================================
# 4. KPI METRICS
# =====================================================
def metrics(y, y_hat):
    mse = mean_squared_error(y, y_hat)
    rmse = np.sqrt(mse)
    me = np.mean(y - y_hat)
    r2 = r2_score(y, y_hat)
    return mse, rmse, me, r2


# =====================================================
# 5. REAL DATA PROCESSING
# =====================================================
def process_real_series(name, y, forecast_ratio=0.2):
    print(f"\n===== {name} =====")
    print(
        f"mean={np.mean(y):.2f}, std={np.std(y):.2f}, var={np.var(y):.2f}"
    )

    ses = SimpleExpSmoothing(y).fit()
    holt = Holt(y).fit()

    for model_name, model in {
        "SES": ses,
        "HOLT": holt,
    }.items():
        fitted = model.fittedvalues
        mse, rmse, me, r2 = metrics(y[-len(fitted):], fitted)

        print(
            f"{model_name:6s} | "
            f"MSE={mse:.4f}, RMSE={rmse:.4f}, "
            f"ME={me:.4f}, R2={r2:.4f}"
        )

        plt.figure(figsize=(10, 4))
        plt.plot(y, label="Real data")
        plt.plot(fitted, label="Smoothed")
        plt.title(f"{name} — {model_name}")
        plt.legend()
        plt.show()

    # --- Forecast (Holt as optimal) ---
    steps = int(len(y) * forecast_ratio)
    forecast = holt.forecast(steps)

    plt.figure(figsize=(10, 4))
    plt.plot(y, label="Real data")
    plt.plot(
        np.arange(len(y), len(y) + steps),
        forecast,
        label="Forecast",
        linestyle="--",
    )
    plt.title(f"{name} — Forecast (Holt)")
    plt.legend()
    plt.show()


# =====================================================
# MAIN
# =====================================================
def main():
    # ===============================
    # PART 1 — SYNTHETIC DATA
    # ===============================
    scenarios = [
        ("constant", "uniform"),
        ("constant", "normal"),
        ("quadratic", "uniform"),
        ("quadratic", "normal"),
    ]

    for trend, noise in scenarios:
        y = generate_synthetic_series(trend, noise)
        title = f"Synthetic: {trend} trend + {noise} noise"
        smooth_and_plot_synthetic(y, title)

    # ===============================
    # PART 2 — REAL DATA
    # ===============================
    data = load_oschadbank()

    for name, y in data.items():
        process_real_series(name, y)


if __name__ == "__main__":
    main()
