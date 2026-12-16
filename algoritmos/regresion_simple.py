import os as _o2
from pathlib import Path as _P2
_RZ=_o2.path.dirname(_o2.path.dirname(_o2.path.abspath(__file__)))
_DATOS=_o2.path.join(_RZ,"bases_de_datos"); _RES=_o2.path.join(_RZ,"resultados")
_DATOS_P=_P2(_DATOS); _RES_P=_P2(_RES)
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression



BASE = Path(__file__).resolve().parent


# 1. CARGAR DATOS
df = pd.read_csv(_DATOS_P / "merged_daily.csv")
print("Datos cargados:")
print(df[["date", "total_min", "hr_mean"]])
print()


# 2. PREPARAR X (entrada) e y (salida)
X = df[["total_min"]].values     # Uso del móvil al día (min)
y = df["hr_mean"].values         # Frecuencia cardiaca media del día (bpm)


# 3. ENTRENAR EL MODELO
modelo = LinearRegression()
modelo.fit(X, y)


# 4. EXTRAER RESULTADOS
b0 = modelo.intercept_
b1 = modelo.coef_[0]
r2 = modelo.score(X, y)

print(f"Ecuación de la recta:   HR_mean = {b0:.2f} + ({b1:.4f}) * phone_min")
print(f"Intercepto (b0):        {b0:.2f}  bpm")
print(f"Pendiente  (b1):        {b1:+.4f} bpm por minuto de móvil")
print(f"R²:                     {r2:.3f}")
print()

if b1 > 0:
    print(f"Interpretación: por cada minuto más de móvil al día,")
    print(f"  la frecuencia cardiaca media sube {b1:.4f} bpm.")
else:
    print(f"Interpretación: por cada minuto más de móvil al día,")
    print(f"  la frecuencia cardiaca media baja {abs(b1):.4f} bpm.")


# 5. GRÁFICO
x_line = np.linspace(X.min(), X.max(), 100).reshape(-1, 1)
y_line = modelo.predict(x_line)

plt.figure(figsize=(8, 5))
plt.scatter(X, y, s=80, color="#1f77b4", edgecolor="black", label="Días observados")
plt.plot(x_line, y_line, color="#d62728", linewidth=2, label="Regresión lineal")
plt.xlabel("Tiempo de móvil al día (min)")
plt.ylabel("Frecuencia cardiaca media (bpm)")
plt.title("Regresión lineal simple — Móvil vs. HR media")
plt.text(0.05, 0.95,
         f"y = {b0:.2f} + ({b1:+.4f})·x\nR² = {r2:.3f}",
         transform=plt.gca().transAxes,
         fontsize=11, va="top",
         bbox=dict(boxstyle="round", facecolor="white", alpha=0.9))
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(_RES_P / "regresion_simple.png", dpi=120)
plt.close()

print("\nGráfico guardado: regresion_simple.png")
