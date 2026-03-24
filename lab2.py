import numpy as np

# --- 1. ПІДГОТОВКА ЕТАЛОНІВ (Варіант 5: P та F) ---
# Чорний піксель = 1, Білий = -1. Матриці 4x4 розгорнуті у вектори (16 елементів).
P_pattern = np.array([
    [ 1,  1,  1,  1],
    [ 1, -1, -1,  1],
    [ 1,  1,  1,  1],
    [ 1, -1, -1, -1]
]).flatten()

F_pattern = np.array([
    [ 1,  1,  1,  1],
    [ 1, -1, -1, -1],
    [ 1,  1,  1,  1],
    [ 1, -1, -1, -1]
]).flatten()

patterns = np.array([P_pattern, F_pattern])
labels = ["P", "F"]
n = 16 # кількість входів
m = 2  # кількість еталонів

# --- 2. ПАРАМЕТРИ МЕРЕЖІ ---
# Ваги першого шару (класифікація)
W1 = patterns / 2
b1 = n / 2

# Ваги другого шару (MAXNET - латеральне гальмування)
epsilon = 0.35 # коефіцієнт гальмування (має бути < 1/m)
W2 = np.full((m, m), -epsilon)
np.fill_diagonal(W2, 1)

# --- 3. ДОПОМІЖНІ ФУНКЦІЇ ---
def print_matrix(vec, title="Образ"):
    """Виводить вектор 1x16 як матрицю 4x4"""
    print(f"\n{title}:")
    matrix = vec.reshape(4, 4)
    for row in matrix:
        row_str = "".join([" ■ " if p == 1 else " . " for p in row])
        print(row_str)

def run_hamming_net(input_vector):
    print("="*50)
    print(" ЗАПУСК НЕЙРОННОЇ МЕРЕЖІ ХЕМІНГA ")
    print("="*50)
    
    print_matrix(input_vector, "ВХІДНИЙ ОБРАЗ")
    
    # КРОК 1: Обчислення початкових активацій (Шар Хемінга)
    # a = W1 * X + b
    a = np.dot(W1, input_vector) + b1
    
    print(f"\n[Крок 1] Початкові активації (схожість):")
    for i in range(m):
        print(f" -> Нейрон {labels[i]}: {a[i]} (збіг пікселів: {int(a[i])}/{n})")
    
    # КРОК 2: Ітераційне гальмування (MAXNET)
    print(f"\n[Крок 2] Робота MAXNET (гальмування):")
    
    iteration = 0
    while np.sum(a > 0) > 1 and iteration < 15:
        iteration += 1
        # Формула: a(t+1) = f(W2 * a(t)), де f - hardlim
        a_new = np.dot(W2, a)
        a = np.maximum(0, a_new)
        print(f" Ітерація {iteration:2}: [ P: {a[0]:.2f} | F: {a[1]:.2f} ]")
    
    # Визначення переможця
    winner_idx = np.argmax(a)
    print("\n" + "*"*50)
    print(f" РЕЗУЛЬТАТ: Образ розпізнано як '{labels[winner_idx]}'")
    print("*"*50)

# --- 4. ТЕСТУВАННЯ ---
if __name__ == "__main__":
    # Створимо зашумлений образ P (наприклад, пошкодимо нижню частину)
    test_input = P_pattern.copy()
    test_input[13] = 1  # зафарбуємо білий піксель
    test_input[14] = 1  # ще один шум
    
    run_hamming_net(test_input)