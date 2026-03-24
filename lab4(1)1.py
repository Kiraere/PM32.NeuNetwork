import numpy as np
import requests
import matplotlib.pyplot as plt

# --- 1. Словник посилань на ВСІ ТРИ датасети ---
datasets = {
    'a2': {
        'url': 'https://web.archive.org/web/20220807160013/http://cs.joensuu.fi/sipu/datasets/a2.txt',
        'M': 35 # Кількість кластерів для a2
    },
    'a3': {
        'url': 'https://web.archive.org/web/20220807160027/http://cs.joensuu.fi/sipu/datasets/a3.txt',
        'M': 50 # Кількість кластерів для a3
    },
    'D31': {
        'url': 'https://web.archive.org/web/20250503093335/https://cs.joensuu.fi/sipu/datasets/D31.txt',
        'M': 31 # Кількість кластерів для D31
    }
}

# --- 2. Функція завантаження даних ---
def load_data(url):
    response = requests.get(url)
    data = []
    for line in response.text.strip().split('\n'):
        parts = line.strip().split()
        if len(parts) >= 2:
            data.append([float(parts[0]), float(parts[1])])
    return np.array(data)

# --- 3. Алгоритм CentNN (Centroid Neural Network) ---
def cent_nn_clustering(X, M, epsilon=0.01):
    N = X.shape[0] 
    c = np.mean(X, axis=0) 
    
    W = [c + epsilon, c - epsilon] 
    k = 2 
    assignments = np.zeros(N, dtype=int)
    
    while k <= M: 
        epoch = 0 
        while True:
            loser_count = 0 
            counts = np.zeros(k)
            
            for n in range(N): 
                x = X[n] 
                
                # Знаходимо найближчий центроїд
                distances = [np.linalg.norm(x - w) for w in W]
                j = np.argmin(distances)
                i = assignments[n] 
                
                # Віддаляємо центроїд, що "програв"
                if epoch != 0 and i != j: 
                    loser_count += 1 
                    if counts[i] > 1:
                        W[i] = W[i] - (1.0 / (counts[i] - 1)) * (x - W[i])
                
                # Наближаємо центроїд-переможець
                if epoch == 0 or i != j: 
                    counts[j] += 1
                    W[j] = W[j] + (1.0 / (counts[j] + 1)) * (x - W[j])
                
                assignments[n] = j
            
            epoch += 1 
            # Зупиняємо епохи, якщо немає змін (loser == 0) або для прискорення після 30 ітерацій
            if loser_count == 0 or epoch > 30: 
                break
                
        if k < M: 
            # Знаходимо кластер з найбільшою помилкою для розділення
            errors = np.zeros(k)
            for n in range(N):
                j = assignments[n]
                errors[j] += np.linalg.norm(X[n] - W[j])**2
            
            worst_cluster = np.argmax(errors)
            W.append(W[worst_cluster] + epsilon)
            k += 1 
            print(f"  -> Знайдено {k} кластерів з {M}...")
        else:
            break
            
    return np.array(W), assignments

# --- 4. Виконання та візуалізація ---
# Створюємо графік з 3 секціями (1 рядок, 3 стовпці)
fig, axes = plt.subplots(1, 3, figsize=(20, 6))

for idx, (name, params) in enumerate(datasets.items()):
    print(f"\n[{idx+1}/3] Обробка набору даних '{name}'...")
    X = load_data(params['url'])
    M = params['M']
    
    print(f"Завантажено точок: {len(X)}. Пошук {M} кластерів (це може зайняти пару хвилин)...")
    centroids, labels = cent_nn_clustering(X, M=M)
    
    # Малюємо на відповідному підграфіку
    ax = axes[idx]
    ax.scatter(X[:, 0], X[:, 1], c=labels, cmap='tab20', s=10, alpha=0.6)
    ax.scatter(centroids[:, 0], centroids[:, 1], c='red', marker='X', s=80, edgecolors='black')
    ax.set_title(f"Набір: {name} | Кластерів: {M}")

plt.tight_layout()
plt.show()
print("\nВсі три набори успішно кластеризовані!")