import pandas as pd
import os

ruta = r"D:\Users\Arturo\Escritorio\Tareas Uni\Semestre 8\Inteligencia de Negocios\Parcial 1\Proyecto Final"

ruta_clima = os.path.join(ruta, "clima mexico.csv")
ruta_emisiones = os.path.join(ruta, "Emisiones contaminantes.csv")

# --------------------------------------------------------
# SECCIÓN 1: INTEGRACIÓN DE DATASETS Y FEATURE ENGINEERING
# --------------------------------------------------------
print("Cargando y procesando datos...")
df_clima = pd.read_csv(ruta_clima)
df_emisiones = pd.read_csv(ruta_emisiones)

# Filtrar Nacional y convertir fecha
df_clima = df_clima[df_clima["ENTIDAD"] != "Nacional"].copy()
df_clima["PERIODO"] = pd.to_datetime(df_clima["PERIODO"])

# Ordenar cronológicamente por Estado para poder hacer interpolación y lags correctamente
df_clima = df_clima.sort_values(by=["ENTIDAD", "PERIODO"])

# MANEJO DE GAPS: Interpolación lineal para rellenar datos faltantes (NaNs) en el clima
columnas_clima = ['MINIMA', 'MEDIA', 'MAXIMA', 'PRECIPITACION']
df_clima[columnas_clima] = df_clima.groupby('ENTIDAD')[columnas_clima].transform(lambda x: x.interpolate(method='linear'))

# PROMEDIOS DE ESTADO: Agrupar emisiones sacando el promedio para crear 'pm_media_estado'
cols_contaminantes = ['SO_2', 'CO', 'NOx', 'COV', 'PM_010', 'PM_2_5', 'NH_3']
df_emisiones_estado = df_emisiones.groupby("Entidad")[cols_contaminantes].mean().reset_index()

# Renombrar columnas para que coincida con lo que pide el profesor
df_emisiones_estado = df_emisiones_estado.rename(columns={
    'PM_010': 'PM10_media_estado', 
    'PM_2_5': 'PM25_media_estado'
})

# FUSIÓN (MERGE)
df_final = pd.merge(df_clima, df_emisiones_estado, left_on="ENTIDAD", right_on="Entidad", how="left")
df_final = df_final.drop(columns=["Entidad"])

# FEATURE ENGINEERING: Creación de variables lag (rezagadas 1 periodo)
# Esto le dice al modelo: "¿Qué temperatura/lluvia hubo en el periodo inmediatamente anterior?"
df_final['temp_media_lag1'] = df_final.groupby('ENTIDAD')['MEDIA'].shift(1)
df_final['precipitacion_lag1'] = df_final.groupby('ENTIDAD')['PRECIPITACION'].shift(1)

# Llenar los NaNs generados por el primer registro del shift con 0
df_final = df_final.fillna(0)

# --------------------------------------------------------
# SECCIÓN 2: OBJETIVOS DEL PROYECTO (BINARIZACIÓN)
# --------------------------------------------------------
# Objetivo: mm diaria binarizada > 0
# Creamos la columna objetivo (Target) para nuestros modelos de clasificación
df_final['Target_Lluvia'] = (df_final['PRECIPITACION'] > 0).astype(int)

# Guardar el dataset listo
ruta_salida = os.path.join(ruta, "dataset_integrado.csv")
df_final.to_csv(ruta_salida, index=False)

print("¡Dataset Integrado y Binarizado con éxito!")
print(f"Muestra de la binarización (Lluvia > 0):\n{df_final[['PRECIPITACION', 'Target_Lluvia']].head()}")