# app.py
import streamlit as st
import pandas as pd
from modules import home, upload, eda, conclusiones
from utils.analyzer import DataAnalyzer

st.set_page_config(page_title="EDA Modular con Streamlit", page_icon="📊", layout="wide")

# ---------------- Sidebar (Menú principal) ----------------
st.sidebar.title("📚 Menú")
modulo = st.sidebar.selectbox(
    "Ir a:",
    options=["Home", "Carga de datos", "EDA","Conclusiones"],
    index=0
)

# Parámetros globales de ejemplo (demuestra uso de slider/selectbox en sidebar)
st.sidebar.markdown("---")
st.sidebar.subheader("⚙️ Parámetros globales")
theme = st.sidebar.selectbox("Tema de gráficos (Seaborn)", ["default", "darkgrid", "whitegrid", "ticks"], index=1)
bins_global = st.sidebar.slider("Bins por defecto (Histogramas)", min_value=5, max_value=100, value=30, step=5)

# Estilo seaborn global
import seaborn as sns
if theme == "default":
    sns.set()
else:
    sns.set_style(theme)

# ---------------- Session State ----------------
if "df" not in st.session_state:
    st.session_state.df = None
if "analyzer" not in st.session_state:
    st.session_state.analyzer = None
if "bins_default" not in st.session_state:
    st.session_state.bins_default = bins_global

# Sincroniza bins del sidebar a session_state
st.session_state.bins_default = bins_global

# ---------------- Navegación ----------------
if modulo == "Home":
    home.render()

elif modulo == "Carga de datos":
    upload.render()

elif modulo == "EDA":
    if st.session_state.df is None:
        st.warning("🔒 Debes cargar un archivo CSV primero en **Carga de datos**. No se puede ejecutar el análisis sin datos.")
        st.stop()
    # Crea/actualiza el analizador si hace falta
    if st.session_state.analyzer is None:
        st.session_state.analyzer = DataAnalyzer(st.session_state.df)
    eda.render(st.session_state.analyzer)

elif modulo == "Conclusiones":  # 👈 nuevo caso
    if st.session_state.df is None:
        st.warning("🔒 Debes cargar un archivo CSV primero en **Carga de datos**.")
        st.stop()
    if st.session_state.analyzer is None:
        st.session_state.analyzer = DataAnalyzer(st.session_state.df)
    conclusiones.render(st.session_state.analyzer)
