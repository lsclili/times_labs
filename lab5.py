import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import mean_squared_error
from statsmodels.tsa.arima.model import ARIMA

plt.style.use("ggplot")
np.random.seed(42)

# ======================================================
# 1. SYNTHETIC DATA — VARIANT CONDITIONS
# ======================================================
def generate_synthetic(trend_type, noise_type, n=200):
    t = np.arange(n)

    # --- Trend ---
    if trend_type == "constant":
        trend = np.ones(n) * 30
    elif trend_type == "quadratic":
        trend = 0.002 * t**2 + 20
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


# ======================================================
# 2. MOVING AVERAGE
# ======================================================
def moving_average(y, window=10):
    return np.convolve(y, np.ones(window) / window, mode="valid")


# ======================================================
# 3. ARIMA + FORECAST
# ======================================================
def arima_forecast(y, steps):
    model = ARIMA(y, order=(2, 1, 2))
    fitted = model.fit()
    forecast = fitted.forecast(steps)
    return fitted.fittedvalues, forecast


# ======================================================
# 4. KPI METRICS
# ======================================================
def kpi(y, y_hat):
    mse = mean_squared_error(y, y_hat)
    rmse = np.sqrt(mse)
    me = np.mean(y - y_hat)
    return mse, rmse, me


# ======================================================
# 5. SYNTHETIC ANALYSIS (VARIANT DEMO)
# ======================================================
def synthetic_analysis(trend, noise):
    y = generate_synthetic(trend, noise)

    ma = moving_average(y)
    fitted, forecast = arima_forecast(y, int(0.5 * len(y)))

    plt.figure(figsize=(10, 4))
    plt.plot(y, label="Synthetic")
    plt.plot(
        np.arange(len(ma)) + 9, ma, label="MA"
    )
    plt.plot(fitted, label="ARIMA")
    plt.title(f"Synthetic: {trend} trend + {noise} noise")
    plt.legend()
    plt.show()

    mse, rmse, me = kpi(y[-len(fitted):], fitted)
    print(
        f"{trend} + {noise} | MSE={mse:.3f}, RMSE={rmse:.3f}, ME={me:.3f}"
    )


# ======================================================
# 6. REAL DATA
# ======================================================
def load_oschadbank(path="Oschadbank (USD).xls"):
    df = pd.read_excel(path)
    df = df.select_dtypes(include=[np.number]).dropna()

    return {
        "USD Buy": df.iloc[:, 0].values,
        "USD Sell": df.iloc[:, 1].values,
        "USD NBU": df.iloc[:, 2].values,
    }


# ======================================================
# 7. REAL DATA ANALYSIS
# ======================================================
def real_data_analysis(name, y):
    print(f"\n===== {name} =====")
    print(
        f"mean={np.mean(y):.2f}, std={np.std(y):.2f}, var={np.var(y):.2f}"
    )

    ma = moving_average(y)
    fitted, _ = arima_forecast(y, int(0.5 * len(y)))

    plt.figure(figsize=(10, 4))
    plt.plot(y, label="Real data")
    plt.plot(
        np.arange(len(ma)) + 9, ma, label="MA"
    )
    plt.plot(fitted, label="ARIMA")
    plt.title(f"{name} — MA & ARIMA")
    plt.legend()
    plt.show()

    # Extrapolation
    for ratio in [0.5, 1.0, 1.5, 2.0]:
        steps = int(len(y) * ratio)
        _, forecast = arima_forecast(y, steps)

        plt.figure(figsize=(10, 4))
        plt.plot(y, label="Real data")
        plt.plot(
            np.arange(len(y), len(y) + steps),
            forecast,
            label=f"Forecast {ratio}T",
            linestyle="--",
        )
        plt.title(f"{name} — Extrapolation {ratio}T")
        plt.legend()
        plt.show()


# ======================================================
# MAIN
# ======================================================
def main():
    # -------------------------------
    # PART 1 — SYNTHETIC (VARIANT)
    # -------------------------------
    scenarios = [
        ("constant", "uniform"),
        ("constant", "normal"),
        ("quadratic", "uniform"),
        ("quadratic", "normal"),
    ]

    print("\n=== SYNTHETIC DATA (VARIANT CONDITIONS) ===")
    for trend, noise in scenarios:
        synthetic_analysis(trend, noise)

    # -------------------------------
    # PART 2 — REAL DATA
    # -------------------------------
    print("\n=== REAL DATA (OSCHADBANK) ===")
    data = load_oschadbank()

    for name, y in data.items():
        real_data_analysis(name, y)


if __name__ == "__main__":
    main()
