import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import folium
import os

# Leer el dataset FINAL para que incluya la radiación
ruta_dataset = r"D:\Users\Arturo\Escritorio\Tareas Uni\Semestre 8\Inteligencia de Negocios\Parcial 1\Proyecto Final\dataset_integrado.csv"
ruta_carpeta = r"D:\Users\Arturo\Escritorio\Tareas Uni\Semestre 8\Inteligencia de Negocios\Parcial 1\Proyecto Final"

print("Cargando datos para el EDA...")
df = pd.read_csv(ruta_dataset)
df['PERIODO'] = pd.to_datetime(df['PERIODO'])

# -------------------------------------------------------------------------
# A: Matriz de Correlación (AHORA INCLUYE RADIACIÓN)
# -------------------------------------------------------------------------
print("Generando Matriz de Correlación... (Cierra la ventana de la gráfica para continuar)")
plt.figure(figsize=(12, 8))
# Agregamos RADIACION a la lista
columnas_corr = ['MINIMA', 'MEDIA', 'MAXIMA', 'PRECIPITACION', 
                 'PM10_media_estado', 'PM25_media_estado', 'SO_2', 'NOx', 
                 'temp_media_lag1', 'precipitacion_lag1', 'RADIACION']
sns.heatmap(df[columnas_corr].corr(), annot=True, cmap='coolwarm', fmt=".2f", vmin=-1, vmax=1)
plt.title('Matriz de Correlación Nacional')
plt.show()

# -------------------------------------------------------------------------
# B: Lluvia vs Temperatura
# -------------------------------------------------------------------------
print("Generando Gráfico de Lluvia vs Temperatura... (Cierra la ventana para continuar)")
plt.figure(figsize=(8, 6))
sns.boxplot(x='Target_Lluvia', y='MEDIA', data=df, palette='Set2')
plt.title('Distribución de Temperatura Media: Lluvia vs No Lluvia')
plt.xlabel('Llueve (0 = No, 1 = Sí)')
plt.ylabel('Temperatura Media (°C)')
plt.show()

# -------------------------------------------------------------------------
# C: Precipitación vs Contaminación (Top 10)
# -------------------------------------------------------------------------
print("Generando Gráfico de Precipitación y Contaminación... (Cierra la ventana para continuar)")
estado_agg = df.groupby('ENTIDAD')[['PRECIPITACION', 'PM25_media_estado']].mean().reset_index()
estado_agg = estado_agg.sort_values(by='PRECIPITACION', ascending=False).head(10)

fig, ax1 = plt.subplots(figsize=(14, 6))
ax2 = ax1.twinx()
ax1.bar(estado_agg['ENTIDAD'], estado_agg['PRECIPITACION'], color='skyblue', label='Precipitación Media')
ax2.plot(estado_agg['ENTIDAD'], estado_agg['PM25_media_estado'], color='red', marker='o', label='PM2.5 (Contaminación)')
ax1.set_xlabel('Estados')
ax1.set_ylabel('Precipitación Media (mm)', color='skyblue')
ax2.set_ylabel('Concentración Promedio de PM2.5', color='red')
plt.title('Precipitación vs Contaminación por Partículas (Top 10)')
plt.xticks(rotation=45)
plt.show()

# -------------------------------------------------------------------------
# D: Mapa Interactivo con Folium
# -------------------------------------------------------------------------
print("Generando Mapa Interactivo...")
coordenadas_estados = {
    'Chiapas': [16.7569, -93.1292], 'Tabasco': [17.8409, -92.6189],
    'Ciudad de México': [19.4326, -99.1332], 'Nuevo León': [25.6866, -100.3161]
}

mapa_mexico = folium.Map(location=[23.6345, -102.5528], zoom_start=5)
for estado, coords in coordenadas_estados.items():
    datos_estado = df[df['ENTIDAD'] == estado]
    if not datos_estado.empty:
        precip_media = datos_estado['PRECIPITACION'].mean()
        folium.CircleMarker(
            location=coords, radius=precip_media / 10,
            popup=f"{estado}<br>Lluvia media: {precip_media:.2f} mm",
            color='blue', fill=True, fill_color='cyan'
        ).add_to(mapa_mexico)

ruta_mapa = os.path.join(ruta_carpeta, "mapa_lluvias.html")
mapa_mexico.save(ruta_mapa)
print(f"¡Proceso EDA terminado! Mapa interactivo guardado en: {ruta_mapa}")