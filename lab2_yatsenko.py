import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error


# =====================================================
# 1. ГЕНЕРАЦІЯ ДАНИХ (Тренди та Шуми)
# =====================================================

def noise_uniform(a, b, n):
    return np.random.uniform(a, b, n)


def noise_normal(mu, sigma, n):
    return np.random.normal(mu, sigma, n)


def trend_constant(c, n):
    return np.ones(n) * c


def trend_quadratic(a0, a1, a2, n):
    t = np.arange(n)
    return a0 + a1 * t + a2 * t ** 2


def additive_model(trend, noise):
    return trend + noise


# =====================================================
# 2. РОБОТА З АНОМАЛІЯМИ (Група вимог 2)
# =====================================================

def add_anomalies(y, percent=0.05, intensity=50):
    """Додає випадкові викиди до даних."""
    y_anom = y.copy()
    n = len(y)
    k = int(n * percent)

    indices = np.random.choice(n, k, replace=False)

    for i in indices:
        sign = np.random.choice([-1, 1])
        # Додаємо велике значення
        val = np.random.uniform(intensity * 0.8, intensity * 1.2)
        y_anom[i] += sign * val

    return y_anom


def clean_data_zscore(t, y, threshold=3):
    """
    Очищує дані методом Z-score.
    Повертає відфільтровані масиви t та y.
    """
    mean = np.mean(y)
    std = np.std(y)

    z_scores = (y - mean) / std

    mask = np.abs(z_scores) < threshold
    return t[mask], y[mask]


# =====================================================
# 3. НАВЧАННЯ ТА ПРОГНОЗУВАННЯ
# =====================================================

def poly_regression(t, y, degree=2):
    t = t.reshape(-1, 1)
    poly = PolynomialFeatures(degree)
    X = poly.fit_transform(t)

    model = LinearRegression()
    model.fit(X, y)
    y_pred = model.predict(X)

    r2 = r2_score(y, y_pred)
    mse = mean_squared_error(y, y_pred)

    return model, poly, y_pred, r2, mse


def forecast(model, poly, last_t, future_steps):
    # Генеруємо нові часові мітки відразу після останньої точки
    t_future = np.arange(last_t + 1, last_t + 1 + future_steps).reshape(-1, 1)
    X_future = poly.transform(t_future)
    y_future = model.predict(X_future)
    return t_future, y_future


# =====================================================
# 4. ЗАВАНТАЖЕННЯ РЕАЛЬНИХ ДАНИХ
# =====================================================

def load_real_data(path="Oschadbank (USD).xls"):
    try:
        df = pd.read_excel(path)
        df = df.select_dtypes(include=[np.number]).dropna()
        if df.shape[1] < 3: return {}
        return {
            "USD Buy": df.iloc[:, 0].values,
            "USD Sell": df.iloc[:, 1].values,
            "USD NBU": df.iloc[:, 2].values
        }
    except:
        return {}


# =====================================================
# MAIN
# =====================================================

if __name__ == "__main__":
    np.random.seed(42)
    n = 1000
    t = np.arange(n)

    # --- 1. Створення базових наборів (Варіант 1) ---
    uniform = noise_uniform(-5, 5, n)
    normal = noise_normal(0, 2, n)

    const_trend = trend_constant(20, n)
    quad_trend = trend_quadratic(5, 0.02, 0.0001, n)

    base_datasets = {
        "Constant + Uniform": additive_model(const_trend, uniform),
        "Constant + Normal": additive_model(const_trend, normal),
        "Quadratic + Uniform": additive_model(quad_trend, uniform),
        "Quadratic + Normal": additive_model(quad_trend, normal),
    }

    # Словник для збереження всіх стадій для графіків
    # Формат: "Назва": (t_array, y_array)
    all_plots_data = {}

    print("--- ГЕНЕРАЦІЯ ТА ОБРОБКА ДАНИХ ---")

    for name, y in base_datasets.items():
        # 1. Оригінал
        key_orig = f"{name} (ORIG)"
        all_plots_data[key_orig] = (t, y)

        # 2. Додавання аномалій (Група 2)
        # Інтенсивність залежить від розмаху даних, тут беремо фіксовану для наочності
        intensity = 150 if "Quadratic" in name else 50
        y_anom = add_anomalies(y, percent=0.03, intensity=intensity)
        key_anom = f"{name} (ANOM)"
        all_plots_data[key_anom] = (t, y_anom)

        # 3. Очищення (Група 2)
        # Увага: t змінюється (стає коротшим)
        t_clean, y_clean = clean_data_zscore(t, y_anom)
        key_clean = f"{name} (CLEAN)"
        all_plots_data[key_clean] = (t_clean, y_clean)

    # --- Додавання реальних даних ---
    real_data = load_real_data()
    for name, y in real_data.items():
        t_real = np.arange(len(y))
        all_plots_data[name] = (t_real, y)

    # --- ЦИКЛ ПОБУДОВИ ГРАФІКІВ ---
    for title, (curr_t, curr_y) in all_plots_data.items():
        if len(curr_y) == 0: continue

        # Навчання
        model, poly, y_pred, r2, mse = poly_regression(curr_t, curr_y)

        # Прогноз (50% від довжини)
        last_time_point = np.max(curr_t)
        future_steps = int(len(curr_t) * 0.5)
        t_fut, y_fut = forecast(model, poly, last_time_point, future_steps)

        # Візуалізація
        plt.figure(figsize=(10, 5))
        plt.plot(curr_t, curr_y, label="Дані", alpha=0.8)
        plt.plot(curr_t, y_pred, label=f"Поліном 2 (R²={r2:.3f})", linewidth=2)
        plt.plot(t_fut, y_fut, "--", label="Прогноз", linewidth=2)

        plt.title(title)
        plt.xlabel("Час (t)")
        plt.ylabel("Значення (Y)")
        plt.legend()
        plt.grid(True)
        plt.show()

        print(f"\ndataset: {title}")
        print(f"R2: {r2:.4f}")
        print(f"MSE: {mse:.4f}")