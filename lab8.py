import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import warnings

# Прибираємо зайві попередження, щоб не засмічувати консоль
warnings.filterwarnings("ignore", category=UserWarning)

# =============================================================================
# 1. ПАРСІНГ ФАЙЛУ ПАРАМЕТРІВ
# =============================================================================
file_path = "Pr_1.xls"

print("--- 1. Зчитування та обробка даних ---")
try:
    # Зчитуємо основні дані про продажі (Стовпці A:F)
    sales_df = pd.read_excel(file_path, usecols="A:F")

    sales_df.columns = [
        "ShopID", "Date", "MonthName", "Quantity", "Cost", "Price"
    ]
    sales_df["Date"] = pd.to_datetime(sales_df["Date"])

    # Зчитуємо довідник регіонів
    regions_df = pd.read_excel(file_path)

    # Шукаємо потрібні колонки (зазвичай це останні дві)
    target_cols = [col for col in regions_df.columns if "Регіон" in str(col) or "Код" in str(col)]

    if len(target_cols) >= 2:
        # Беремо останні дві колонки як ShopID та Region
        regions_df = regions_df[[target_cols[-2], target_cols[-1]]]
        regions_df.columns = ["ShopID", "Region"]
    else:
        # Запасний варіант
        regions_df = regions_df.iloc[:, -2:]
        regions_df.columns = ["ShopID", "Region"]

    regions_df = regions_df.dropna()
    try:
        regions_df["ShopID"] = regions_df["ShopID"].astype(int)
    except:
        pass  # Якщо там сміття, пропускаємо

    # Об'єднання таблиць
    df = sales_df.merge(regions_df, on="ShopID", how="left")

    print("Дані успішно завантажено.")

except FileNotFoundError:
    print(f"ПОМИЛКА: Файл '{file_path}' не знайдено.")
    exit()
except Exception as e:
    print(f"Виникла помилка: {e}")
    exit()

# =============================================================================
# 2. ПОПЕРЕДНІЙ АНАЛІЗ
# =============================================================================
if df["Region"].isnull().sum() > 0:
    df = df.dropna(subset=["Region"])

# =============================================================================
# 3. ПОКАЗНИКИ ЕФЕКТИВНОСТІ
# =============================================================================
# Sales = Кількість * Ціна
df["Sales"] = df["Quantity"] * df["Price"]
# Profit = Кількість * (Ціна - Собівартість)
df["Profit"] = df["Quantity"] * (df["Price"] - df["Cost"])

# Агрегація по днях
daily_data = (
    df.groupby(["Region", "Date"])
    .agg({"Sales": "sum", "Profit": "sum"})
    .reset_index()
    .sort_values(["Region", "Date"])
)

# Додаємо часовий індекс t
daily_data["t"] = daily_data.groupby("Region").cumcount()

# =============================================================================
# 4. & 5. МАТЕМАТИЧНА МОДЕЛЬ ТА ДИНАМІКА
# =============================================================================
print("\n--- Побудова моделі МНК та визначення динаміки ---")

unique_regions = daily_data["Region"].unique()
results_table = []
forecast_horizon = 30

for region in unique_regions:
    region_data = daily_data[daily_data["Region"] == region]

    if len(region_data) < 2:
        continue

    # Формуємо DataFrame для навчання, щоб зберегти імена фіч
    X = region_data[["t"]]
    y = region_data["Sales"]

    # Навчання
    model = LinearRegression()
    model.fit(X, y)

    a = model.coef_[0]
    b = model.intercept_
    r_sq = model.score(X, y)

    results_table.append({
        "Регіон": region,
        "Тренд (a)": round(a, 4),
        "Вільний член (b)": round(b, 2),
        "R^2": round(r_sq, 4)
    })

    # --- Прогнозування ---
    last_t = region_data["t"].max()
    # Створюємо DataFrame для прогнозу з тією ж назвою колонки "t"
    future_range = np.arange(last_t + 1, last_t + 1 + forecast_horizon)
    future_X = pd.DataFrame(future_range, columns=["t"])

    forecast_values = model.predict(future_X)

    # --- Графік ---
    plt.figure(figsize=(10, 5))
    plt.plot(region_data["Date"], y, label="Фактичні продажі")

    # Тренд
    plt.plot(region_data["Date"], model.predict(X), label="Тренд", linestyle="-", alpha=0.7)

    # Прогноз
    last_date = region_data["Date"].max()
    future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=forecast_horizon)
    plt.plot(future_dates, forecast_values, "--", label="Прогноз (30 днів)")

    plt.title(f"Динаміка продажів: {region}")
    plt.xlabel("Дата")
    plt.ylabel("Продажі (грн)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

print("\nТаблиця параметрів моделей за регіонами:")
res_df = pd.DataFrame(results_table)
# Налаштування відображення, щоб все влізло
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)
print(res_df)

print("\nРобота скрипта завершена успішно.")