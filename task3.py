import pandas as pd
import numpy as np
from sklearn.preprocessing import scale
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import cross_val_score, KFold

data_url = "http://lib.stat.cmu.edu/datasets/boston"
raw_df = pd.read_csv(data_url, sep="\s+", skiprows=22, header=None)
data = np.hstack([raw_df.values[::2, :], raw_df.values[1::2, :2]])
target = raw_df.values[1::2, 2]

X = data
y = target

print(f"Данные загружены. Размер: {X.shape}")
print(f"Количество признаков: {X.shape[1]}")
print(f"Количество объектов: {X.shape[0]}")
print(f"Целевая переменная (цена жилья): мин={y.min():.1f}, макс={y.max():.1f}, среднее={y.mean():.1f}")

#2

X_scaled = scale(X)
print("Признаки масштабированы")
print(f"Среднее после масштабирования: {X_scaled.mean():.6f}")
print(f"Стандартное отклонение: {X_scaled.std():.6f}")

#3
kf = KFold(n_splits=5, shuffle=True, random_state=42)
p_values = np.linspace(1, 10, 200)

best_p = 1
best_score = -np.inf

print("Начинаем поиск оптимального p...")
for i, p in enumerate(p_values):
    knn = KNeighborsRegressor(
        n_neighbors=5,
        weights='distance',
        p=p
    )

    scores = cross_val_score(knn, X_scaled, y,
                             cv=kf,
                             scoring='neg_mean_squared_error')
    mean_score = np.mean(scores)

    if mean_score > best_score:
        best_score = mean_score
        best_p = p

    if i % 40 == 0:  # Выводим прогресс каждые 40 значений
        print(f"Обработано {i + 1}/200: p={p:.2f}, MSE={-mean_score:.4f}")

print("Поиск завершен")

#4
print(f"\nОптимальное значение p: {best_p:.6f}")
print(f"Лучшая оценка (negative MSE): {best_score:.6f}")
print(f"Соответствующее MSE: {-best_score:.6f}")
print(f"Соответствующее RMSE: {np.sqrt(-best_score):.6f}")

# Проверка: выводим значения для p=1 и p=2 для сравнения
print("\nДля сравнения:")
for test_p in [1.0, 2.0]:
    knn = KNeighborsRegressor(n_neighbors=5, weights='distance', p=test_p)
    scores = cross_val_score(knn, X_scaled, y, cv=kf,
                           scoring='neg_mean_squared_error')
    mean_score = np.mean(scores)
    print(f"p = {test_p}: MSE = {-mean_score:.6f}")
