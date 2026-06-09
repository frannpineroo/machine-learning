import numpy as np
from sklearn.preprocessing import StandardScaler
datos = np.array([[25, 80000], [35, 120000], [45, 95000], [55, 150000]])
print("Datos originales:")
print(datos)
print(f"\nMedia por columna: {datos.mean(axis=0)}")
print(f"Desv. estándar por columna: {datos.std(axis=0)}")

scaler = StandardScaler()
datos_normalizados = scaler.fit_transform(datos)
print(f"\nDatos normalizados:{datos_normalizados}")
print(f"\nMedia por columna: {datos_normalizados.mean(axis=0)}")
print(f"Desv. estándar por columna: {datos_normalizados.std(axis=0)}")