import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as pd_tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Input
from tensorflow.keras.optimizers import Adam
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, r2_score
import math
import os

# Налаштування для відтворюваності результатів
np.random.seed(42)
pd_tf.random.set_seed(42)



def generate_synthetic_data(n=1000):
    t = np.arange(n)

    # --- Тренди ---
    # Постійний (Constant)
    trend_const = np.full(n, 20.0)
    # Квадратичний (Quadratic)
    trend_quad = 5 + 0.02 * t + 0.0001 * t ** 2

    # --- Шуми ---
    # Рівномірний (Uniform) [-5, 5]
    noise_uniform = np.random.uniform(-5, 5, n)
    # Нормальний (Normal) mean=0, std=2
    noise_normal = np.random.normal(0, 2, n)

    data = {
        "SYN_Const_Uniform": trend_const + noise_uniform,
        "SYN_Const_Normal": trend_const + noise_normal,
        "SYN_Quad_Uniform": trend_quad + noise_uniform,
        "SYN_Quad_Normal": trend_quad + noise_normal
    }
    return data


def load_real_data(filename="Oschadbank (USD).xls"):
    """Завантаження реальних даних з файлу."""
    data = {}
    try:
        if not os.path.exists(filename):
            print(f"[WARNING] Файл '{filename}' не знайдено. Реальні дані пропущені.")
            return data

        df = pd.read_excel(filename)
        # Очищення від NaN та вибір числових колонок
        df = df.select_dtypes(include=[np.number]).dropna()

        if df.shape[1] >= 3:
            data["REAL_USD_Buy"] = df.iloc[:, 0].values  # Купівля
            data["REAL_USD_Sell"] = df.iloc[:, 1].values  # Продаж
            data["REAL_USD_NBU"] = df.iloc[:, 2].values  # НБУ
    except Exception as e:
        print(f"[ERROR] Помилка при завантаженні файлу: {e}")

    return data


# =====================================================
# 2. ПРЕПРОЦЕСІНГ (DATA PREPARATION)
# =====================================================

def create_sequences(data, seq_length):
    """Створення вікон (sequences) для LSTM."""
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i:i + seq_length])
        y.append(data[i + seq_length])
    return np.array(X), np.array(y)


def preprocess_data(series, seq_length=10, split_ratio=0.8):
    """Нормалізація та розбиття на train/test."""
    scaler = MinMaxScaler(feature_range=(0, 1))
    series_reshaped = series.reshape(-1, 1)
    data_scaled = scaler.fit_transform(series_reshaped)

    # Формування вікон
    X, y = create_sequences(data_scaled, seq_length)

    # Розбиття на навчальну та тестову вибірки
    train_size = int(len(X) * split_ratio)
    X_train, X_test = X[:train_size], X[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]

    return X_train, y_train, X_test, y_test, scaler


# =====================================================
# 3. ПОБУДОВА МОДЕЛІ (NEURAL NETWORK ARCHITECTURE)
# =====================================================

def build_lstm_model(input_shape):
    """
    Побудова моделі LSTM.
    Вхідний шар -> LSTM (50 нейронів) -> Dense (1 нейрон)
    """
    model = Sequential([
        Input(shape=input_shape),
        LSTM(50, activation='relu', return_sequences=False),
        Dense(1)
    ])

    model.compile(optimizer=Adam(learning_rate=0.01), loss='mse')
    return model


# =====================================================
# 4. ПРОГНОЗУВАННЯ ТА ЕКСТРАПОЛЯЦІЯ
# =====================================================

def forecast_future(model, last_sequence, n_steps):
    """Екстраполяція (прогноз поза межами вибірки)."""
    forecast = []
    current_sequence = last_sequence.copy()

    for _ in range(n_steps):
        # reshape для моделі: (1, seq_length, 1)
        input_seq = current_sequence.reshape(1, current_sequence.shape[0], 1)
        predicted_value = model.predict(input_seq, verbose=0)[0, 0]

        forecast.append(predicted_value)

        # Оновлення вікна: зсув та додавання прогнозу
        current_sequence = np.roll(current_sequence, -1)
        current_sequence[-1] = predicted_value

    return np.array(forecast)


# =====================================================
# 5. МЕТРИКИ ТА ВІЗУАЛІЗАЦІЯ
# =====================================================

def calculate_metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    rmse = math.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    return mse, rmse, r2


def plot_results(original_data, train_pred, test_pred, future_pred, title, seq_length):
    plt.figure(figsize=(12, 6))

    # Оригінальні дані
    plt.plot(original_data, label='Вхідні дані (Original)', color='blue', alpha=0.5)

    # Відновлення на навчальній вибірці
    train_range = np.arange(seq_length, seq_length + len(train_pred))
    plt.plot(train_range, train_pred, label='Навчання (Train)', color='green', alpha=0.7)

    # Тестова вибірка
    test_range = np.arange(seq_length + len(train_pred), seq_length + len(train_pred) + len(test_pred))
    plt.plot(test_range, test_pred, label='Тест (Test)', color='orange')

    # Екстраполяція (майбутнє)
    last_idx = test_range[-1]
    future_range = np.arange(last_idx + 1, last_idx + 1 + len(future_pred))
    plt.plot(future_range, future_pred, label='Прогноз (Extrapolation)', color='red', linestyle='--', linewidth=2)

    plt.title(title)
    plt.xlabel('Час (t)')
    plt.ylabel('Значення Y(t)')
    plt.legend()
    plt.grid(True)
    plt.show()


# =====================================================
# ГОЛОВНИЙ ЦИКЛ (MAIN)
# =====================================================

def main():
    # Параметри
    SEQ_LENGTH = 10  # Розмір вікна (lag)
    FORECAST_STEPS = 50  # Кількість кроків екстраполяції
    EPOCHS = 20  # Кількість епох навчання
    BATCH_SIZE = 32

    # 1. Генерація та завантаження даних
    datasets = generate_synthetic_data()
    real_datasets = load_real_data()
    datasets.update(real_datasets)

    results_table = []

    print(f"--- ПОЧАТОК РОБОТИ ---")

    for name, data in datasets.items():
        if len(data) == 0: continue

        print(f"\nОбробка: {name}...")

        # 2. Препроцесінг
        X_train, y_train, X_test, y_test, scaler = preprocess_data(data, SEQ_LENGTH)

        # 3. Створення моделі
        input_shape = (X_train.shape[1], X_train.shape[2])
        model = build_lstm_model(input_shape)

        # Вивід структури в консоль (замість збереження картинки)
        if name == "SYN_Const_Uniform":  # Виведемо структуру лише раз для прикладу
            print(f"\nАрхітектура моделі для {name}:")
            model.summary()

        # 4. Навчання
        model.fit(X_train, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE, verbose=0)

        # 5. Прогнозування (In-sample)
        train_predict = model.predict(X_train, verbose=0)
        test_predict = model.predict(X_test, verbose=0)

        # Зворотна нормалізація
        train_predict_inv = scaler.inverse_transform(train_predict)
        y_train_inv = scaler.inverse_transform(y_train.reshape(-1, 1))
        test_predict_inv = scaler.inverse_transform(test_predict)
        y_test_inv = scaler.inverse_transform(y_test.reshape(-1, 1))

        # 6. Метрики
        mse, rmse, r2 = calculate_metrics(y_test_inv, test_predict_inv)
        print(f"Metrics -> MSE: {mse:.4f}, RMSE: {rmse:.4f}, R2: {r2:.4f}")
        results_table.append([name, mse, rmse, r2])

        # 7. Екстраполяція (Out-of-sample)
        last_window = X_test[-1]
        future_scaled = forecast_future(model, last_window, FORECAST_STEPS)
        future_inv = scaler.inverse_transform(future_scaled.reshape(-1, 1))

        # 8. Візуалізація
        plot_title = f"{name} - LSTM Processing & Extrapolation"
        plot_results(data, train_predict_inv, test_predict_inv, future_inv, plot_title, SEQ_LENGTH)

    # Вивід зведеної таблиці
    print("\n=== ПІДСУМКОВА ТАБЛИЦЯ МЕТРИК ===")
    df_res = pd.DataFrame(results_table, columns=["Dataset", "MSE", "RMSE", "R2"])
    print(df_res)


if __name__ == "__main__":
    main()