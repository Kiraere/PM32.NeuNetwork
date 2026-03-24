import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM 

# --- 1. ПІДГОТОВКА ДАНИХ ---
raw_data = [
    41, 39, 50, 40, 43, 38, 44, 35, 39, 35, 29, 49, 50, 59, 63, 32, 39, 47, 53, 60, 
    57, 52, 70, 90, 74, 62, 55, 84, 94, 70, 108, 139, 120, 97, 126, 149, 158, 124, 
    140, 109, 114, 77, 120, 133, 110, 92, 97, 78, 99, 107, 112, 90, 98, 125, 155, 
    190, 236, 189, 174, 178, 136, 161, 171, 149, 184, 155, 276, 224, 213, 279, 268, 
    287, 238, 213, 257, 293, 212, 246, 353, 339, 308, 247, 257, 322, 298, 273, 312, 
    249, 286, 279, 309, 401, 309, 328, 353, 354, 327, 324, 285, 243, 241, 287, 355, 
    460, 364, 487, 452, 391, 500, 451, 375, 372, 302, 316, 398, 394, 431, 431
]

df = pd.DataFrame(raw_data, columns=['Robberies'])
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(df)

def create_dataset(dataset, look_back=1):
    X, Y = [], []
    for i in range(len(dataset) - look_back):
        X.append(dataset[i:(i + look_back), 0])
        Y.append(dataset[i + look_back, 0])
    return np.array(X), np.array(Y)

look_back = 6
X, y = create_dataset(scaled_data, look_back)

X = np.reshape(X, (X.shape[0], X.shape[1], 1))

n_total = len(X)
train_end = int(n_total * 0.8)
test_end = train_end + int(n_total * 0.1)

X_train, y_train = X[:train_end], y[:train_end]
X_test, y_test = X[train_end:test_end], y[train_end:test_end]
X_val, y_val = X[test_end:], y[test_end:]

# --- 2. ПОБУДОВА ТА НАВЧАННЯ МОДЕЛІ ---
model = Sequential([
    
    LSTM(16, input_shape=(look_back, 1), activation='relu'),
    Dense(8, activation='relu'),
    Dense(1)
])

model.compile(loss='mse', optimizer='adam')
print("Триває навчання LSTM мережі...")
model.fit(X_train, y_train, epochs=150, batch_size=4, verbose=0)
print("Навчання завершено.\n")

# --- 3. ПРОГНОЗУВАННЯ НА ОДИН КРОК ВПЕРЕД ---
test_predict = model.predict(X_test, verbose=0)

test_predict_inv = scaler.inverse_transform(test_predict)
y_test_inv = scaler.inverse_transform(y_test.reshape(-1, 1))

# --- 4. ПРОГНОЗУВАННЯ НА ДЕКІЛЬКА КРОКІВ ВПЕРЕД (РЕКУРСИВНЕ) ---
current_window = scaled_data[-look_back:].reshape(1, look_back, 1)
future_steps = 3
future_predictions = []

for _ in range(future_steps):
    pred = model.predict(current_window, verbose=0)
    future_predictions.append(pred[0, 0])
    
    # Витягуємо поточні 6 значень, відкидаємо найстаріше і додаємо новий прогноз
    new_window = np.append(current_window[0, 1:, 0], pred[0, 0])
    # Знову запаковуємо у 3D формат
    current_window = new_window.reshape(1, look_back, 1)

future_predictions_inv = scaler.inverse_transform(np.array(future_predictions).reshape(-1, 1))

# --- 5. ОБЧИСЛЕННЯ МЕТРИК ТОЧНОСТІ ---
def calculate_mape(y_true, y_pred):
    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100

rmse = np.sqrt(mean_squared_error(y_test_inv, test_predict_inv))
mae = mean_absolute_error(y_test_inv, test_predict_inv)
mape = calculate_mape(y_test_inv, test_predict_inv)

# --- ВИВІД РЕЗУЛЬТАТІВ ---
print("--- Результати прогнозування на один крок вперед (Test Set) ---")
for i in range(len(y_test_inv)):
    print(f"Факт: {y_test_inv[i][0]:.0f} | Прогноз: {test_predict_inv[i][0]:.1f}")

print(f"\n--- Прогноз на майбутні {future_steps} кроки (після всіх даних) ---")
for i, p in enumerate(future_predictions_inv):
    print(f"Крок {i+1}: {p[0]:.1f}")

print(f"\n--- Метрики точності ---")
print(f"RMSE (Середньоквадратична помилка): {rmse:.2f}")
print(f"AME / MAE (Абсолютна помилка): {mae:.2f}")
print(f"MAPE (Помилка у відсотках): {mape:.2f}%")