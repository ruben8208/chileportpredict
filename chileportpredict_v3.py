import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import random
import tkinter as tk
from tkinter import ttk, messagebox
import plotly.graph_objects as go

# ---------------------------------------------------
# 1. COORDENADAS DE PUERTOS (sin tildes para evitar errores)
# ---------------------------------------------------
puertos_coord = {
    'Santos': (-24.00, -46.33),
    'Buenos Aires': (-34.63, -58.38),
    'Panama': (9.00, -79.52),
    'Houston': (29.76, -95.37),
    'Guayaquil': (-2.20, -80.00),
    'Callao': (-12.05, -77.13),
    'Paita': (-5.08, -81.10),
    'Puerto Montt': (-41.47, -72.94),
    'Valparaiso': (-33.05, -71.62),
    'San Antonio': (-33.60, -71.55),
    'Iquique': (-20.22, -70.13),
    'Arica': (-18.48, -70.31)
}

# ---------------------------------------------------
# 2. RUTAS MARÍTIMAS COMPLETAS (origen, destino, distancia_km, velocidad_nudos)
# ---------------------------------------------------
rutas_distancias = [
    ("Santos", "San Antonio", 3200, 18),
    ("Santos", "Valparaiso", 3500, 18),
    ("Buenos Aires", "Valparaiso", 1400, 16),
    ("Buenos Aires", "San Antonio", 1600, 16),
    ("Panama", "Iquique", 4500, 19),
    ("Panama", "San Antonio", 7200, 19),
    ("Panama", "Valparaiso", 6800, 19),
    ("Panama", "Arica", 5000, 19),
    ("Houston", "San Antonio", 7800, 20),
    ("Houston", "Valparaiso", 7500, 20),
    ("Guayaquil", "Arica", 2100, 17),
    ("Guayaquil", "Iquique", 2500, 17),
    ("Callao", "Valparaiso", 2800, 18),
    ("Paita", "Arica", 1800, 16),
    ("Puerto Montt", "Valparaiso", 1100, 14),
    ("Iquique", "San Antonio", 3000, 18),
    ("Arica", "San Antonio", 2800, 18)
]

# ---------------------------------------------------
# 3. GENERACIÓN DE DATOS PARA ENTRENAR EL MODELO
# ---------------------------------------------------
np.random.seed(42)
random.seed(42)

data = []
n_samples = 1000

for _ in range(n_samples):
    origen, destino, dist_km, vel_knots = random.choice(rutas_distancias)
    
    distancia = dist_km * random.uniform(0.95, 1.05)
    tipo_nave = random.choice(["Contenedor", "Granel", "Refrigerada"])
    clima_o = random.choices(["Normal", "Tormenta", "Niebla"], [0.7, 0.2, 0.1])[0]
    clima_d = random.choices(["Normal", "Tormenta", "Niebla"], [0.75, 0.15, 0.1])[0]
    aduana = random.choices([0, 1], [0.8, 0.2])[0]
    mantenimiento = random.choices([0, 1], [0.92, 0.08])[0]

    velocidad_kmh = vel_knots * 1.852
    horas_base = distancia / velocidad_kmh
    dias_base = horas_base / 24

    retraso = 0
    if clima_o != "Normal": retraso += random.uniform(0.5, 3)
    if clima_d != "Normal": retraso += random.uniform(0.5, 3)
    if aduana: retraso += random.uniform(1, 4)
    if mantenimiento: retraso += random.uniform(1, 5)

    dias_real = dias_base + retraso
    dias_real = max(5, min(35, dias_real))

    data.append({
        "distancia_km": round(distancia, 1),
        "tipo_nave": tipo_nave,
        "puerto_origen": origen,
        "puerto_destino": destino,
        "clima_origen": clima_o,
        "clima_destino": clima_d,
        "aduanas_retraso": aduana,
        "mantenimiento_nave": mantenimiento,
        "dias_traslado_real": round(dias_real, 1)
    })

df = pd.DataFrame(data)
X = pd.get_dummies(df.drop("dias_traslado_real", axis=1))
y = df["dias_traslado_real"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)

# ---------------------------------------------------
# 4. FUNCIÓN DE PREDICCIÓN
# ---------------------------------------------------
def predecir(origen, destino):
    try:
        row = next(r for r in rutas_distancias if r[0] == origen and r[1] == destino)
        distancia_km = row[2]
    except:
        return None  # Ruta no encontrada

    input_data = pd.DataFrame([{
        "distancia_km": distancia_km,
        "aduanas_retraso": 0,
        "mantenimiento_nave": 0,
    }])

    for col in X_train.columns:
        if col.startswith("tipo_nave_"):
            input_data[col] = 1 if col == "tipo_nave_Contenedor" else 0
        elif col.startswith("puerto_origen_"):
            input_data[col] = 1 if col == f"puerto_origen_{origen}" else 0
        elif col.startswith("puerto_destino_"):
            input_data[col] = 1 if col == f"puerto_destino_{destino}" else 0
        elif col.startswith("clima_origen_"):
            input_data[col] = 1 if col == "clima_origen_Normal" else 0
        elif col.startswith("clima_destino_"):
            input_data[col] = 1 if col == "clima_destino_Normal" else 0
        elif col not in input_data.columns:
            input_data[col] = 0

    input_data = input_data[X_train.columns]
    pred_dias = model.predict(input_data)[0]
    fecha_llegada = datetime.now() + timedelta(days=pred_dias)
    confianza = "Alta" if mae < 2 else "Media"

    return {
        "dias": round(pred_dias, 1),
        "llegada": fecha_llegada.strftime("%Y-%m-%d"),
        "confianza": confianza
    }

# ---------------------------------------------------
# 5. MOSTRAR MAPA DE LA RUTA
# ---------------------------------------------------
def mostrar_mapa(origen, destino):
    try:
        lat_o, lon_o = puertos_coord[origen]
        lat_d, lon_d = puertos_coord[destino]
    except KeyError:
        messagebox.showerror("Error", "Coordenadas no encontradas para esta ruta.")
        return

    fig = go.Figure()
    fig.add_trace(go.Scattergeo(
        lon=[lon_o, lon_d],
        lat=[lat_o, lat_d],
        mode='lines+markers',
        line=dict(width=4, color='red', shape='spline'),
        marker=dict(size=12, color='red'),
        text=[origen, destino],
        textposition="top right"
    ))
    fig.update_geos(
        showocean=True, oceancolor="LightBlue",
        landcolor="LightGreen",
        projection_type="natural earth",
        showcountries=True,
        countrycolor="White"
    )
    fig.update_layout(
        title=f"🚢 Ruta: {origen} → {destino}",
        height=600,
        margin={"l": 0, "r": 0, "t": 50, "b": 0}
    )
    fig.show()

# ---------------------------------------------------
# 6. INTERFAZ GRÁFICA (VENTANA EMERGENTE)
# ---------------------------------------------------
def on_calcular():
    origen = combo_origen.get()
    destino = combo_destino.get()
    
    if not origen or not destino:
        messagebox.showwarning("Advertencia", "Selecciona origen y destino.")
        return
    
    resultado = predecir(origen, destino)
    if resultado is None:
        messagebox.showerror("Error", "Ruta no encontrada. Intenta con otra combinación.")
        return

    msg = f"""
📦 Predicción para envío:
➡️  Origen: {origen}
➡️  Destino: {destino}
⏱️  Tiempo estimado: {resultado['dias']} días
📅 Llegada estimada: {resultado['llegada']}
🔍 Nivel de confianza: {resultado['confianza']}
    """
    messagebox.showinfo("✅ Predicción realizada", msg)
    mostrar_mapa(origen, destino)

# Crear ventana
root = tk.Tk()
root.title("🌊 ChilePortPredict")
root.geometry("450x350")
root.configure(bg="#f0f8ff")

tk.Label(root, text="🚢 ChilePortPredict", font=("Arial", 16, "bold"), bg="#f0f8ff", fg="#003366").pack(pady=10)
tk.Label(root, text="Sistema de predicción de llegadas marítimas", font=("Arial", 10), bg="#f0f8ff").pack(pady=5)

tk.Label(root, text="Puerto de Origen:", bg="#f0f8ff", font=("Arial", 10)).pack(pady=5)
combo_origen = ttk.Combobox(root, values=list(puertos_coord.keys()), state="readonly", width=30, font=("Arial", 10))
combo_origen.pack(pady=5)

tk.Label(root, text="Puerto de Destino:", bg="#f0f8ff", font=("Arial", 10)).pack(pady=5)
combo_destino = ttk.Combobox(root, values=list(puertos_coord.keys()), state="readonly", width=30, font=("Arial", 10))
combo_destino.pack(pady=5)

btn = tk.Button(root, text="Calcular y Mostrar Ruta", command=on_calcular, bg="#4CAF50", fg="white", font=("Arial", 11, "bold"), padx=10, pady=8)
btn.pack(pady=20)

tk.Label(root, text="© 2025 ChilePortPredict | Marcelo Damas", font=("Arial", 8), bg="#f0f8ff").pack(side="bottom", pady=10)

# Iniciar interfaz
root.mainloop()