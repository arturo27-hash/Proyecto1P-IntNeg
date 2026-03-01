import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

# CORRECCIÓN 1: Leer el dataset final que ya tiene la radiación
ruta_dataset = r"D:\Users\Arturo\Escritorio\Tareas Uni\Semestre 8\Inteligencia de Negocios\Parcial 1\Proyecto Final\dataset_integrado.csv"
print("Cargando datos completos para Modelado...")
df = pd.read_csv(ruta_dataset)
df['PERIODO'] = pd.to_datetime(df['PERIODO'])

print("Realizando Split Temporal (Train <= 2019, Test >= 2020)...")
train = df[df['PERIODO'].dt.year <= 2019]
test = df[df['PERIODO'].dt.year >= 2020]

# CORRECCIÓN 2: Agregar RADIACION y radiacion_lag1 a las features
features = ['MINIMA', 'MEDIA', 'MAXIMA', 'PM10_media_estado', 'PM25_media_estado', 
            'SO_2', 'NOx', 'temp_media_lag1', 'precipitacion_lag1', 'RADIACION', 'radiacion_lag1']
target = 'Target_Lluvia'

X_train, y_train = train[features], train[target]
X_test, y_test = test[features], test[target]

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

resultados = {}

print("Entrenando Regresión Logística...")
lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train_scaled, y_train)
y_pred_lr = lr_model.predict(X_test_scaled)
resultados['LogReg'] = {
    'Accuracy': accuracy_score(y_test, y_pred_lr),
    'F1': f1_score(y_test, y_pred_lr),
    'AUC': roc_auc_score(y_test, lr_model.predict_proba(X_test_scaled)[:, 1]),
    'CM': confusion_matrix(y_test, y_pred_lr)
}

print("Entrenando Random Forest...")
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
y_pred_rf = rf_model.predict(X_test)
resultados['RandomForest'] = {
    'Accuracy': accuracy_score(y_test, y_pred_rf),
    'F1': f1_score(y_test, y_pred_rf),
    'AUC': roc_auc_score(y_test, rf_model.predict_proba(X_test)[:, 1]),
    'CM': confusion_matrix(y_test, y_pred_rf)
}

print("Entrenando XGBoost...")
xgb_model = XGBClassifier(eval_metric='logloss', random_state=42)
xgb_model.fit(X_train, y_train)
y_pred_xgb = xgb_model.predict(X_test)
resultados['XGBoost'] = {
    'Accuracy': accuracy_score(y_test, y_pred_xgb),
    'F1': f1_score(y_test, y_pred_xgb),
    'AUC': roc_auc_score(y_test, xgb_model.predict_proba(X_test)[:, 1]),
    'CM': confusion_matrix(y_test, y_pred_xgb)
}

print("Entrenando LSTM (Redes Neuronales)...")
X_train_lstm = X_train_scaled.reshape((X_train_scaled.shape[0], 1, X_train_scaled.shape[1]))
X_test_lstm = X_test_scaled.reshape((X_test_scaled.shape[0], 1, X_test_scaled.shape[1]))

lstm_model = Sequential()
lstm_model.add(LSTM(50, activation='relu', input_shape=(1, X_train_scaled.shape[1])))
lstm_model.add(Dense(1, activation='sigmoid'))
lstm_model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
lstm_model.fit(X_train_lstm, y_train, epochs=5, batch_size=32, verbose=0) 

y_pred_lstm_prob = lstm_model.predict(X_test_lstm)
y_pred_lstm = (y_pred_lstm_prob > 0.5).astype(int).flatten()
resultados['LSTM'] = {
    'Accuracy': accuracy_score(y_test, y_pred_lstm),
    'F1': f1_score(y_test, y_pred_lstm),
    'AUC': roc_auc_score(y_test, y_pred_lstm_prob.flatten()),
    'CM': confusion_matrix(y_test, y_pred_lstm)
}

print("\n--- RESUMEN DE MÉTRICAS ---")
df_resultados = pd.DataFrame(resultados).T
print(df_resultados[['Accuracy', 'F1', 'AUC']])
print("-" * 30)

print("\nGenerando Visualizaciones... (Cierra cada ventana para ver la siguiente)")

f1_scores = [resultados[m]['F1'] for m in resultados]
model_names = list(resultados.keys())

plt.figure(figsize=(10, 5))
sns.barplot(x=model_names, y=f1_scores, palette='viridis')
plt.title('Comparación de F1-Score por Modelo')
plt.ylabel('F1-Score')
plt.ylim(0, 1)
for i, v in enumerate(f1_scores):
    plt.text(i, v + 0.02, f"{v:.3f}", ha='center')
plt.show()

fig, axes = plt.subplots(2, 2, figsize=(12, 10))
axes = axes.flatten()
for i, (nombre, metricas) in enumerate(resultados.items()):
    sns.heatmap(metricas['CM'], annot=True, fmt='d', cmap='Blues', ax=axes[i])
    axes[i].set_title(f'Matriz de Confusión: {nombre}')
    axes[i].set_xlabel('Predicción')
    axes[i].set_ylabel('Real')
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 6))
importancias = pd.Series(rf_model.feature_importances_, index=features).sort_values(ascending=False)
sns.barplot(x=importancias, y=importancias.index, palette='magma')
plt.title('Importancia de las Variables (Feature Importance - Random Forest)')
plt.xlabel('Importancia Relativa')
plt.show()

print("¡Proceso de modelado finalizado exitosamente!")