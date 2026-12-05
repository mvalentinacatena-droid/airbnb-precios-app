"""Cotizador de precios de alojamientos Airbnb (Buenos Aires) empaquetado con MLflow."""
import json
from pathlib import Path

import mlflow
import pandas as pd
import streamlit as st

CARPETA = Path(__file__).parent

st.set_page_config(page_title="Cotizador Airbnb · Buenos Aires", page_icon="🏠")

ETIQUETAS = {
    "neighbourhood_cleansed": "Barrio",
    "room_type": "Tipo de alojamiento",
    "property_type": "Tipo de propiedad",
    "bathrooms_text": "Baños",
    "accommodates": "Capacidad (huéspedes)",
    "bedrooms": "Dormitorios",
    "beds": "Camas",
    "minimum_nights": "Noches mínimas",
}


@st.cache_resource
def cargar_modelo():
    return mlflow.pyfunc.load_model(str(CARPETA / "model"))


@st.cache_data
def cargar_config():
    with open(CARPETA / "app_config.json", encoding="utf-8") as f:
        return json.load(f)


def aplicar_tipos(df: pd.DataFrame, dtypes: dict) -> pd.DataFrame:
    df = df.copy()
    for col, dtype in dtypes.items():
        if col in df.columns:
            try:
                df[col] = df[col].astype(dtype)
            except (ValueError, TypeError):
                pass
    return df


def fila_defaults(cfg: dict) -> dict:
    return {
        c: cfg["categoricas"][c]["default"] if c in cfg["categoricas"] else cfg["numericas"][c]["default"]
        for c in cfg["columnas"]
    }


modelo = cargar_modelo()
cfg = cargar_config()
COLUMNAS = cfg["columnas"]
VISIBLES = cfg["variables_formulario"]

# ---------------------------------------------------------------- barra lateral
with st.sidebar:
    st.header("Ficha del modelo")
    st.write(f"**Versión:** {cfg['version_modelo']}")
    st.write(f"**Entrenado:** {cfg['fecha_entrenamiento']}")
    st.write(f"**Algoritmo:** {cfg['algoritmo']}")
    st.write("**Métricas en evaluación:**")
    m = cfg["metricas_evaluacion"]
    st.write(f"- MdAPE: **{m['MdAPE']:.1%}**")
    st.write(f"- P90 APE: **{m['P90_APE']:.1%}**")
    st.write(f"- MAE: **${m['MAE_ARS']:,.0f} ARS**")
    st.write(f"- R²: **{m['R2']:.3f}**")
    st.caption(f"Precios entrenados hasta ${cfg['tope_precio']:,} ARS/noche. Uso académico.")

st.title("🏠 Cotizador de alojamientos Airbnb")
st.write("Estima el precio por noche (en ARS) a partir de las características principales del alojamiento.")

tab_caso, tab_lote = st.tabs(["Un alojamiento", "Lote (CSV)"])

# ---------------------------------------------------------------- un caso
with tab_caso:
    with st.form("formulario"):
        col_izq, col_der = st.columns(2)
        caso = fila_defaults(cfg)
        for i, col in enumerate(VISIBLES):
            destino = col_izq if i % 2 == 0 else col_der
            etiqueta = ETIQUETAS.get(col, col)
            if col in cfg["categoricas"]:
                info = cfg["categoricas"][col]
                caso[col] = destino.selectbox(
                    etiqueta,
                    info["opciones"],
                    index=info["opciones"].index(info["default"]),
                )
            else:
                info = cfg["numericas"][col]
                if info["es_entero"]:
                    caso[col] = destino.number_input(
                        etiqueta,
                        min_value=int(info["min"]),
                        max_value=int(info["max"]),
                        value=int(info["default"]),
                        step=1,
                    )
                else:
                    caso[col] = destino.number_input(
                        etiqueta,
                        min_value=float(info["min"]),
                        max_value=float(info["max"]),
                        value=float(info["default"]),
                        step=1.0,
                    )
        enviado = st.form_submit_button("Estimar precio", type="primary", key="predecir")

    if enviado:
        entrada = aplicar_tipos(pd.DataFrame([caso])[COLUMNAS], cfg["dtypes"])
        pred = float(modelo.predict(entrada)[0])
        st.metric("Precio estimado por noche", f"${pred:,.0f} ARS")
        with st.expander("Ver las variables ingresadas"):
            st.dataframe(entrada[VISIBLES], hide_index=True)

# ---------------------------------------------------------------- lote
with tab_lote:
    st.write("Subí un CSV con las mismas columnas del conjunto de entrenamiento.")
    plantilla = pd.DataFrame([fila_defaults(cfg)])[COLUMNAS]
    st.download_button(
        "Descargar plantilla CSV",
        plantilla.to_csv(index=False),
        file_name="plantilla_airbnb.csv",
        mime="text/csv",
    )

    archivo = st.file_uploader("Archivo CSV", type="csv")
    if archivo is not None:
        lote = pd.read_csv(archivo)
        faltantes = [c for c in COLUMNAS if c not in lote.columns]
        if faltantes:
            st.error(f"Faltan columnas en el archivo: {', '.join(faltantes)}")
        else:
            try:
                entrada_lote = aplicar_tipos(lote[COLUMNAS], cfg["dtypes"])
                lote["precio_estimado_ars"] = modelo.predict(entrada_lote)
            except Exception as error:
                st.error(f"El modelo rechazó los datos: {error}")
            else:
                c1, c2, c3 = st.columns(3)
                c1.metric("Alojamientos", f"{len(lote):,}")
                c2.metric("Mediana estimada", f"${lote['precio_estimado_ars'].median():,.0f} ARS")
                c3.metric("Promedio estimado", f"${lote['precio_estimado_ars'].mean():,.0f} ARS")
                st.dataframe(lote[VISIBLES + ["precio_estimado_ars"]].head(100), hide_index=True)
                st.download_button(
                    "Descargar predicciones",
                    lote.to_csv(index=False),
                    file_name="predicciones_airbnb.csv",
                    mime="text/csv",
                )
