import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression

# Налаштування розміру графіків
plt.rcParams["figure.figsize"] = (10, 5)


# =====================================================
# 1. СИНТЕТИЧНІ ДАНІ (ВАРІАНТ 1)
# =====================================================

def trend_constant(t, c=20):
    return np.ones_like(t) * c


def trend_quadratic(t, a=0.0001, b=0.02, c=5):
    return a * t ** 2 + b * t + c


def noise_uniform(n, low=-5, high=5, seed=None):
    rng = np.random.default_rng(seed)
    return rng.uniform(low, high, n)


def noise_normal(n, mu=0, sigma=2, seed=None):
    rng = np.random.default_rng(seed)
    return rng.normal(mu, sigma, n)


def generate_synthetic(n=300, seed=42):
    t = np.arange(n)
    data = {}

    # Генеруємо різні типи трендів + шум
    data["const_uniform"] = trend_constant(t) + noise_uniform(n, seed=seed)
    data["const_normal"] = trend_constant(t) + noise_normal(n, seed=seed + 1)
    data["quad_uniform"] = trend_quadratic(t) + noise_uniform(n, seed=seed + 2)
    data["quad_normal"] = trend_quadratic(t) + noise_normal(n, seed=seed + 3)

    return t, data


# =====================================================
# 2. АНОМАЛІЇ (як у Пасіченко)
# =====================================================

def add_anomalies(y, percent=3, magnitude=30, seed=None):
    rng = np.random.default_rng(seed)
    y2 = y.copy()
    n = len(y2)
    k = max(1, int(n * percent / 100))
    idx = rng.choice(n, k, replace=False)
    y2[idx] += rng.choice([-1, 1], k) * magnitude
    return y2


def detect_zscore(y, thresh=3):
    z = (y - np.mean(y)) / np.std(y)
    return np.abs(z) > thresh


def hampel_filter(y, window=11, n_sigmas=3):
    n = len(y)
    k = window // 2
    out = np.zeros(n, dtype=bool)

    for i in range(n):
        start = max(0, i - k)
        end = min(n, i + k + 1)
        window_data = y[start:end]
        med = np.median(window_data)
        mad = np.median(np.abs(window_data - med))
        if mad == 0:
            continue
        if abs(y[i] - med) > n_sigmas * 1.4826 * mad:
            out[i] = True
    return out


# =====================================================
# 3. ФІЛЬТРИ КАЛМАНА (I рівень)
# =====================================================

def alpha_beta_filter(z, alpha=0.85, beta=0.005):
    n = len(z)
    x = np.zeros(n)
    v = np.zeros(n)
    x[0] = z[0]

    for k in range(1, n):
        x_pred = x[k - 1] + v[k - 1]
        r = z[k] - x_pred
        x[k] = x_pred + alpha * r
        v[k] = v[k - 1] + beta * r
    return x


def alpha_beta_gamma_filter(z, alpha=0.2, beta=0.05, gamma=0.005):
    n = len(z)
    x = np.zeros(n)
    v = np.zeros(n)
    a = np.zeros(n)
    x[0] = z[0]

    # Ініціалізація швидкості v[0] та прискорення a[0] нулями
    # x[0] = z[0] вже встановлено

    for k in range(1, n):
        # Прогноз
        x_pred = x[k - 1] + v[k - 1] + 0.5 * a[k - 1]

        # Нев'язка (помилка прогнозу)
        r = z[k] - x_pred

        # Корекція
        x[k] = x_pred + alpha * r
        v[k] = v[k - 1] + beta * r
        a[k] = a[k - 1] + gamma * r
    return x


# =====================================================
# 4. ТРЕНД + ПРОГНОЗ (LSM)
# =====================================================

def poly_trend_forecast(t, y, degree=2, ratio=0.5):
    poly = PolynomialFeatures(degree)
    X = poly.fit_transform(t.reshape(-1, 1))
    model = LinearRegression().fit(X, y)

    n = len(t)
    t_ext = np.arange(int(n * (1 + ratio)))
    y_ext = model.predict(poly.transform(t_ext.reshape(-1, 1)))

    return t_ext, y_ext


# =====================================================
# 5. РЕАЛЬНІ ДАНІ
# =====================================================

def load_real_data(path="Oschadbank (USD).xls"):
    df = pd.read_excel(path)
    # Вибираємо тільки числові стовпчики
    df = df.select_dtypes(include=[np.number]).dropna()
    return {
        "USD Buy": df.iloc[:, 0].values,
        "USD Sell": df.iloc[:, 1].values,
        "USD NBU": df.iloc[:, 2].values
    }


# =====================================================
# 6. ОБРОБКА РЯДУ (МОДИФІКОВАНА ФУНКЦІЯ)
# =====================================================

def process_series(name, y, synthetic=True):
    # 1. Підготовка даних
    t = np.arange(len(y))
    # Додаємо аномалії тільки якщо це синтетика
    y_anom = add_anomalies(y, seed=1) if synthetic else y.copy()

    # 2. Очищення (Z-score + Hampel)
    mask = detect_zscore(y_anom) | hampel_filter(y_anom)
    y_clean = y_anom.copy()
    y_clean[mask] = np.nan

    # Інтерполяція + заповнення країв (щоб не було NaN на початку/кінці)
    y_clean = pd.Series(y_clean).interpolate().fillna(method='bfill').fillna(method='ffill').values

    # 3. Фільтрація
    # Передаємо однакові параметри alpha/beta для чесного порівняння,
    # або можна використовувати дефолтні значення функцій.
    # Тут використовуємо збалансовані параметри:
    ab = alpha_beta_filter(y_clean, alpha=0.5, beta=0.05)
    abg = alpha_beta_gamma_filter(y_clean, alpha=0.5, beta=0.05, gamma=0.01)

    # [cite_start]4. Розрахунок метрик (Вимоги 4 і 5) [cite: 8, 74, 75]

    # R2 (Коефіцієнт детермінації)
    r2_ab = r2_score(y_clean, ab)
    r2_abg = r2_score(y_clean, abg)

    # RMSE (Root Mean Squared Error) - для обґрунтування точності
    rmse_ab = np.sqrt(mean_squared_error(y_clean, ab))
    rmse_abg = np.sqrt(mean_squared_error(y_clean, abg))

    # Mean Error (Середня помилка) - для доведення незміщеності
    # Якщо ME -> 0, то оцінка незміщена
    me_ab = np.mean(y_clean - ab)
    me_abg = np.mean(y_clean - abg)

    # 5. Вивід результатів в консоль
    print(f"\n{'=' * 10} {name} {'=' * 10}")
    print(f"Alpha-Beta:       R2={r2_ab:.4f}, RMSE={rmse_ab:.4f}, Mean Error={me_ab:.4f}")
    print(f"Alpha-Beta-Gamma: R2={r2_abg:.4f}, RMSE={rmse_abg:.4f}, Mean Error={me_abg:.4f}")

    # Логічний висновок для звіту
    if rmse_abg < rmse_ab:
        print(">> Висновок: a-b-g ефективніший (менша похибка RMSE).")
    else:
        print(">> Висновок: a-b ефективніший (менша похибка RMSE).")

    if abs(me_ab) < 0.1 and abs(me_abg) < 0.1:
        print(">> Оцінки є практично незміщеними (Mean Error близька до 0).")

    # 6. Візуалізація
    plt.plot(y_clean, label="Clean Data", color='gray', alpha=0.5, linewidth=2)
    plt.plot(ab, label=f"a-b (ME={me_ab:.2f})", linestyle='--', linewidth=1.5)
    plt.plot(abg, label=f"a-b-g (ME={me_abg:.2f})", linestyle='-.', linewidth=1.5)

    plt.legend()
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    plt.title(f"{name} | RMSE: ab={rmse_ab:.2f}, abg={rmse_abg:.2f}")
    plt.xlabel("Час (t)")
    plt.ylabel("Значення")
    plt.show()


# =====================================================
# MAIN
# =====================================================

def main():
    print("Запуск обробки СИНТЕТИЧНИХ даних...")
    t, synth = generate_synthetic()

    for name, y in synth.items():
        process_series(name, y, synthetic=True)

    print("\nЗапуск обробки РЕАЛЬНИХ даних...")
    try:
        real = load_real_data("Oschadbank (USD).xls")
        for name, y in real.items():
            process_series(name, y, synthetic=False)
    except FileNotFoundError:
        print("!!! УВАГА: Файл 'Oschadbank (USD).xls' не знайдено.")
        print("Переконайтеся, що файл знаходиться в тій же папці, що і скрипт.")
    except Exception as e:
        print(f"Помилка при завантаженні реальних даних: {e}")


if __name__ == "__main__":
    main()