import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# 1. ПОХИБКИ


def noise_uniform(a, b, n):
    return np.random.uniform(a, b, n)


def noise_normal(mu, sigma, n):
    return np.random.normal(mu, sigma, n)


# 2. ТРЕНДИ


def trend_constant(c, n):
    return np.ones(n) * c


def trend_quadratic(a0, a1, a2, n):
    t = np.arange(n)
    return a0 + a1 * t + a2 * t**2


# 3. АДИТИВНА МОДЕЛЬ


def additive_model(trend, noise):
    return trend + noise


# 4. СТАТИСТИКА


def statistics(x, title):
    print(f"\n=== {title} ===")
    print("Math expectation:", np.mean(x))
    print("Variance:", np.var(x))
    print("Std deviation:", np.std(x))

    plt.figure(figsize=(6, 4))
    plt.hist(x, bins=30, alpha=0.7)
    plt.title(f"Histogram — {title}")
    plt.grid(True)
    plt.show()


# 5. ВІЗУАЛІЗАЦІЯ


def plot_signal(trend, signal, title):
    plt.figure(figsize=(10, 5))
    plt.plot(signal, label="Signal (trend + noise)", alpha=0.7)
    plt.plot(trend, label="Ideal trend", linewidth=2)
    plt.title(title)
    plt.grid(True)
    plt.legend()
    plt.show()


# 6. РЕАЛЬНІ ДАНІ


def load_real_data(filename, column):
    df = pd.read_excel(filename)
    return df[column].dropna().values



# MAIN


if __name__ == "__main__":

    n = 1000

    # -------- ПОХИБКИ --------
    uniform_noise = noise_uniform(-5, 5, n)
    normal_noise = noise_normal(0, 2, n)

    statistics(uniform_noise, "Рівномірна похибка")
    statistics(normal_noise, "Нормальна похибка")

    # -------- ТРЕНДИ --------
    constant_trend = trend_constant(c=20, n=n)
    quadratic_trend = trend_quadratic(a0=5, a1=0.02, a2=0.0001, n=n)

    # -------- КОМБІНАЦІЇ --------
    model_1 = additive_model(constant_trend, uniform_noise)
    model_2 = additive_model(constant_trend, normal_noise)
    model_3 = additive_model(quadratic_trend, uniform_noise)
    model_4 = additive_model(quadratic_trend, normal_noise)

    plot_signal(constant_trend, model_1, "Постійний тренд + рівномірна похибка")
    plot_signal(constant_trend, model_2, "Постійний тренд + нормальна похибка")
    plot_signal(quadratic_trend, model_3, "Квадратичний тренд + рівномірна похибка")
    plot_signal(quadratic_trend, model_4, "Квадратичний тренд + нормальна похибка")

    statistics(model_1, "Постійний + рівномірна")
    statistics(model_2, "Постійний + нормальна")
    statistics(model_3, "Квадратичний + рівномірна")
    statistics(model_4, "Квадратичний + нормальна")

    # -------- РЕАЛЬНІ ДАНІ --------
    print("\n=== РЕАЛЬНІ ДАНІ ОСЧАДБАНК ===")

    buy = load_real_data("Oschadbank (USD).xls", "Купівля")
    sell = load_real_data("Oschadbank (USD).xls", "Продаж")
    nbu = load_real_data("Oschadbank (USD).xls", "КурсНбу")

    plt.plot(buy)
    plt.title("USD — Купівля")
    plt.grid(True)
    plt.show()

    plt.plot(sell)
    plt.title("USD — Продаж")
    plt.grid(True)
    plt.show()

    plt.plot(nbu)
    plt.title("USD — Курс НБУ")
    plt.grid(True)
    plt.show()

    statistics(buy, "Купівля USD")
    statistics(sell, "Продаж USD")
    statistics(nbu, "Курс НБУ USD")
