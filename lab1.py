import numpy as np

def run_task_variant_5():
    # --- 1. Параметри варіанту 5 ---
    n_inputs = 2
    n_neurons = 3
    input_range = (-6, 6)

    print(f"--- Параметри Варіанту 5 ---")
    print(f"Входів: {n_inputs}, Нейронів у шарі: {n_neurons}")
    print(f"Діапазон значень: {input_range}\n")

    # --- 2. Ініціалізація ваг та зміщень (Пункт 1 та 4) ---
    # Випадкові ваги в діапазоні [-1, 1]
    W = np.random.uniform(-1, 1, (n_neurons, n_inputs))
    b = np.random.uniform(-1, 1, (n_neurons, 1))

    print("Початкові параметри мережі (W та b):")
    print(f"Матриця ваг W:\n{W}")
    print(f"Вектор зміщень b:\n{b}\n")

    # --- 3. Функція моделювання персептрона (Пункт 2 та 3) ---
    def hardlim(x):
        """Функція активації: 1 якщо x >= 0, інакше 0"""
        return (x >= 0).astype(int)

    def predict(X, weights, bias):
        # Forward pass: Y = f(W*X + b)
        net_input = np.dot(weights, X) + bias
        return hardlim(net_input)

    # --- 4. Перевірка на послідовності з 5 вхідних векторів (Пункт 4) ---
    print("--- Перевірка роботи мережі (5 тестів) ---")
    test_vectors = [
        np.array([[2.5], [-1.0]]),
        np.array([[-5.2], [4.1]]),
        np.array([[0.0], [0.0]]),
        np.array([[5.8], [-5.8]]),
        np.array([[-3.0], [-2.5]])
    ]

    for i, vec in enumerate(test_vectors):
        output = predict(vec, W, b)
        print(f"Тест {i+1}: Вхід {vec.flatten()} -> Вихідні сигнали нейронів: {output.flatten()}")

    # --- 5. Перевстановлення значень (Пункт 6) ---
    print("\n--- Перевстановлення значень (Ініціалізація за методом Нгуєна-Відроу) ---")
    
    # Спрощений метод Nguyen-Widrow для покращення розподілу активності нейронів
    beta = 0.7 * n_neurons**(1/n_inputs)
    W_new = np.random.uniform(-1, 1, (n_neurons, n_inputs))
    
    # Нормалізація ваг
    for i in range(n_neurons):
        W_new[i] = beta * W_new[i] / np.linalg.norm(W_new[i])
    
    # Зміщення ініціалізуємо випадково в межах норми
    b_new = np.random.uniform(-beta, beta, (n_neurons, 1))

    print(f"Нова матриця ваг W_new:\n{W_new}")
    print(f"Нові зміщення b_new:\n{b_new}")

    # Перевірка з новими параметрами (приклад для одного вектора)
    sample_vec = np.array([[1.0], [1.0]])
    new_output = predict(sample_vec, W_new, b_new)
    print(f"\nПеревірка після переініціалізації (Вхід [1, 1]): {new_output.flatten()}")

if __name__ == "__main__":
    run_task_variant_5()