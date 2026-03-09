# modules/home.py
import streamlit as st

def render():
    st.title("📊 Proyecto EDA Modular con Streamlit")
    st.markdown("""
    ### 🎯 Objetivo del proyecto  
    Desarrollar una aplicación **modular** en Python usando **Streamlit** que permita realizar un  
    **Análisis Exploratorio de Datos (EDA)** completo, utilizando widgets interactivos y organizado  
    por **módulos y pestañas**.

    ### 🧩 Características principales
    - Menú lateral con navegación por módulos (**Home**, **Carga de datos**, **EDA**)
    - Widgets: `st.sidebar`, `st.tabs`, `st.columns`, `st.selectbox`, `st.multiselect`, `st.slider`
    - Carga de CSV con validación (**requerido** antes del análisis)
    - EDA con **10 ítems**: info general, tipos, faltantes, descripciones, distribuciones, análisis univariado/bivariado, dinámico y **hallazgos clave**
    - Programación Orientada a Objetos con la clase `DataAnalyzer`

    ---
    ### 👩🏽‍💻 Datos del autor
    - **Nombre:** Carmen Quispe Huaman  
    - **Especialización:** Python for Analytics  
    - **Año:** 2026  
    - **Ubicación:** Cusco, Perú  
    - **Intereses:** Finanzas, analítica de datos, educación técnica
    """)