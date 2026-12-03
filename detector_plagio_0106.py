
# Samuel Nicola NC 0106

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.semi_supervised import SelfTrainingClassifier

# Creamos la carpeta de datos
os.makedirs("datos", exist_ok=True)
np.random.seed(42)

# Ejercicio No. 44: Detección de plagio en entregas de código

datos_plagio_codigo = {
    "Entrega_ID": [f"COD-{i:03d}" for i in range(1, 13)],
    "Similitud_AST_Pct": [12, 15, 94, 98, 14, 10, 18, 13, 95, 99, 91, 96],
    "Tiempo_Edicion_Min": [85, 95, 4, 3, 90, 80, 100, 88, 5, 2, 6, 4],
    "Etiqueta": [0, 0, 1, 1, -1, -1, -1, -1, -1, -1, -1, -1]
}

# Unimos todos los datos en un DataFrame
df = pd.DataFrame(datos_plagio_codigo)

# Guardamos los datos en CSV
df.to_csv("datos/entregas_plagio.csv", index=False)

print("--- RESUMEN DE ETIQUETAS INICIALES ---")

print(
    df["Etiqueta"].value_counts().rename({
        -1: "Sin Etiquetar (-1)",
        0: "Original (0)",
        1: "Copia (1)"
    })
)

# Preparamos los datos
X = df[["Similitud_AST_Pct", "Tiempo_Edicion_Min"]]
y_semi = df["Etiqueta"]

scaler = StandardScaler()
X_escalado = scaler.fit_transform(X)

# 1. Definimos el algoritmo base
modelo_base = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# 2. Lo convertimos en semisupervisado
# Threshold = 0.85 exige 85% de seguridad para auto-etiquetar
modelo_semisupervisado = SelfTrainingClassifier(
    estimator=modelo_base,
    threshold=0.85,
    verbose=True
)

# 3. Entrenamos combinando los 4 datos etiquetados
# y los 8 datos sin etiquetar
modelo_semisupervisado.fit(X_escalado, y_semi)

# Obtenemos las etiquetas finales aprendidas
df["Prediccion_Final"] = modelo_semisupervisado.predict(X_escalado)

df["Estado_Final"] = df["Prediccion_Final"].map({
    0: "Original",
    1: "PLAGIO DETECTADO"
})

print("\n--- RESULTADOS TRAS EL AUTO-ENTRENAMIENTO ---")
print(df["Estado_Final"].value_counts())

print("\nEjemplos de posibles plagios descubiertos automáticamente:")

print(
    df[
        (df["Etiqueta"] == -1) &
        (df["Prediccion_Final"] == 1)
    ].head(5)
)

# 4. Crear gráficas
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Gráfica 1: Lo que se sabía inicialmente
sns.scatterplot(
    data=df,
    x="Similitud_AST_Pct",
    y="Tiempo_Edicion_Min",
    hue="Etiqueta",
    palette={
        -1: "lightgray",
        0: "dodgerblue",
        1: "crimson"
    },
    s=90,
    ax=axes[0]
)

axes[0].set_title("1. Datos Iniciales (Sin Etiquetar en Gris)")
axes[0].set_xlabel("Similitud del Código AST (%)")
axes[0].set_ylabel("Tiempo de Edición (Minutos)")

# Gráfica 2: Lo que descubrió el modelo semisupervisado
sns.scatterplot(
    data=df,
    x="Similitud_AST_Pct",
    y="Tiempo_Edicion_Min",
    hue="Estado_Final",
    palette={
        "Original": "dodgerblue",
        "PLAGIO DETECTADO": "crimson"
    },
    s=90,
    ax=axes[1]
)

axes[1].set_title("2. Resultado Semisupervisado (Etiquetas Propagadas)")
axes[1].set_xlabel("Similitud del Código AST (%)")
axes[1].set_ylabel("Tiempo de Edición (Minutos)")

plt.tight_layout()
plt.show()

print("\nSamuel Xavier Nicola NC 0106")
