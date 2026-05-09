---
title: Clasificador de Ingresos Census
emoji: 💰
colorFrom: blue
colorTo: indigo
sdk: streamlit
sdk_version: 1.57.0
app_file: app.py
pinned: false
---

# 💰 Clasificador de Ingresos Census

Predice si una persona genera ingresos mayores o iguales a 50K USD al año basado en sus características demográficas y laborales.

**Modelo:** XGBoost entrenado sobre el dataset Adult Income (Census Income) de UCI.
**Pipeline:** One-hot encoding para variables categóricas + imputación de valores nulos.
**Entrenamiento:** Validación cruzada 5-fold + optimización de hiperparámetros con W&B sweeps.

## Uso

1. Ajusta los valores en la barra lateral
2. Presiona **Predecir ingreso**
3. Revisa el resultado con la probabilidad asociada

También puedes usar los botones de **ejemplos rápidos** para cargar perfiles predefinidos.

## Métricas del modelo

| Métrica | Valor |
|---|---|
| Accuracy | 84% |
| ROC AUC | 93% |
| F1-Score | 72% |
| Recall | 85% |
