# Cotizador de precios Airbnb · Buenos Aires

Aplicación web del trabajo práctico integrador (*Implementación de modelos de aprendizaje automático*).
Estima el precio por noche (en ARS) de alojamientos en Buenos Aires a partir de datos de Airbnb.

## Cómo está hecha

1. El modelo (`B · LGBMRegressor` dentro de un pipeline de scikit-learn con transformación logarítmica del precio) se entrena en Colab.
2. Se empaqueta con **MLflow** (`mlflow.sklearn.save_model`) en la carpeta `model/`.
3. La app (`app.py`, con **Streamlit**) carga el paquete con `mlflow.pyfunc.load_model` y ofrece predicción individual y por lote (CSV).

## Versión del modelo

| Campo | Valor |
|---|---|
| Versión | 1.0.0 |
| Fecha de entrenamiento | 2026-12-05 |
| MdAPE (evaluación) | 16.8% |
| P90 APE (evaluación) | 49.6% |
| MAE (evaluación) | $31,910.09 ARS |
| R² (evaluación) | 0.529 |
| Python | 3.13.18 |

## Ejecutarla localmente

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Publicarla

Repositorio público en GitHub → [share.streamlit.io](https://share.streamlit.io) → *Create app* →
archivo principal `app.py` → en *Advanced settings* elegir Python 3.13.
