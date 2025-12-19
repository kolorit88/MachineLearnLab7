import pandas as pd
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import KFold, cross_val_score
from sklearn.preprocessing import scale

# 1-2. Загружаем данные и обрабатываем пропуски
data = pd.read_csv('wine.csv')

# Проверяем пропуски
print("Пропуски в данных:")
print(data.isnull().sum())

# Заполняем пропуски медианными значениями по столбцам
data = data.fillna(data.median(numeric_only=True))

# Разделяем на признаки и целевую переменную (quality)
X = data.drop(['type', 'quality'], axis=1)
y = data['quality']

print(f"\nРазмерность данных: {X.shape}")
print(f"Уникальные значения качества: {sorted(y.unique())}")

# 3-4. Настройка кросс-валидации и поиск оптимального k
kf = KFold(n_splits=5, shuffle=True, random_state=42)

best_k1 = 0
best_score1 = 0

for k in range(1, 51):
    knn = KNeighborsClassifier(n_neighbors=k)
    cv_scores = cross_val_score(knn, X, y, cv=kf, scoring='accuracy')
    mean_score = np.mean(cv_scores)

    if mean_score > best_score1:
        best_score1 = mean_score
        best_k1 = k

print(f"Без масштабирования:")
print(f"Оптимальное k: {best_k1}")
print(f"Лучшая точность: {best_score1:.4f}")

# 5
X_scaled = scale(X)

best_k2 = 0
best_score2 = 0

for k in range(1, 51):
    knn = KNeighborsClassifier(n_neighbors=k)
    cv_scores = cross_val_score(knn, X_scaled, y, cv=kf, scoring='accuracy')
    mean_score = np.mean(cv_scores)

    if mean_score > best_score2:
        best_score2 = mean_score
        best_k2 = k

print(f"\nС масштабированием:")
print(f"Оптимальное k: {best_k2}")
print(f"Лучшая точность: {best_score2:.4f}")

#6
print("\n" + "="*50)
print("ОТВЕТЫ НА ВОПРОСЫ:")
print("="*50)
print(f"1. Без масштабирования - оптимальное k: {best_k1}")
print(f"2. Точность при этом k: {best_score1:.4f}")
print(f"3. С масштабированием - оптимальное k: {best_k2}")
print(f"4. Точность при этом k: {best_score2:.4f}")
print(f"5. Изменение точности: {best_score2 - best_score1:.4f}")

# Проверка обработки пропусков
print(f"\nПроверка: пропусков в данных: {X.isnull().sum().sum()}")