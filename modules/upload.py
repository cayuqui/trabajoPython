# modules/upload.py
import streamlit as st
import pandas as pd
from utils.analyzer import DataAnalyzer

def _read_csv_safely(file) -> pd.DataFrame:
    # Intenta con utf-8; si falla, prueba latin-1
    try:
        return pd.read_csv(file)
    except UnicodeDecodeError:
        file.seek(0)
        return pd.read_csv(file, encoding="latin-1")

def render():
    st.title("📥 Carga del dataset (CSV)")
    st.markdown("Sube un archivo **.csv** para habilitar el análisis.")

    uploaded = st.file_uploader("Selecciona tu archivo CSV", type=["csv"])
    if uploaded is None:
        st.info("ℹ️ Aún no hay archivo cargado.")
        return

    try:
        df = _read_csv_safely(uploaded)
    except Exception as e:
        st.error(f"❌ Error al leer el CSV: {e}")
        return

    if df is None or df.empty:
        st.error("❌ El archivo está vacío o no fue posible leer datos.")
        return

    # Guarda en session_state
    st.session_state.df = df
    st.session_state.analyzer = DataAnalyzer(df)

    st.success("✅ Archivo cargado correctamente.")

    st.subheader("👀 Vista previa (head)")
    st.dataframe(df.head())

    st.subheader("📐 Dimensiones")
    c1, c2 = st.columns(2)
    with c1:
        st.metric("Filas", f"{df.shape[0]:,}")
    with c2:
        st.metric("Columnas", f"{df.shape[1]:,}")

    with st.expander("Ver nombres de columnas"):
        st.write(list(df.columns))