# modules/eda.py
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from utils.analyzer import DataAnalyzer

def render(analyzer: DataAnalyzer):
    st.title("🔎 Análisis Exploratorio de Datos (EDA)")
    df = analyzer.df

    # Tabs principales (10 ítems)
    tabs = st.tabs([
        "1) Info general",
        "2) Clasificación de variables",
        "3) Estadísticas descriptivas",
        "4) Valores faltantes",
        "5) Distribución numéricas",
        "6) Variables categóricas",
        "7) Bivariado (num vs cat)",
        "8) Bivariado (cat vs cat)",
        "9) Análisis dinámico",
        "10) Hallazgos clave"
    ])

    # ------------------------ Ítem 1 ------------------------
    with tabs[0]:
        st.subheader("1) Información general del dataset")
        c1, c2 = st.columns([1.4, 1])
        with c1:
            st.markdown("**Salida de `.info()`**")
            st.text(analyzer.get_info_text())
        with c2:
            st.markdown("**Tipos de datos**")
            st.dataframe(analyzer.dtypes_overview())
            st.markdown("**Conteo de valores nulos**")
            st.dataframe(df.isna().sum().sort_values(ascending=False))

    # ------------------------ Ítem 2 ------------------------
    with tabs[1]:
        st.subheader("2) Clasificación de variables")
        num_cols, cat_cols = analyzer.numeric_cols, analyzer.categorical_cols
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Numéricas**")
            st.write({"conteo": len(num_cols)})
            st.write(num_cols)
        with c2:
            st.markdown("**Categóricas**")
            st.write({"conteo": len(cat_cols)})
            st.write(cat_cols)
        st.info("Las variables numéricas se detectan por tipo de dato y heurística; object que parezcan números se reclasifican.")

    # ------------------------ Ítem 3 ------------------------
    with tabs[2]:
        st.subheader("3) Estadísticas descriptivas")
        st.markdown("Se muestran **media**, **mediana**, **moda**, **dispersión (std)** y percentiles.")
        selected_num = st.multiselect(
            "Selecciona columnas numéricas (opcional, por defecto todas):",
            options=analyzer.numeric_cols,
            default=analyzer.numeric_cols[: min(5, len(analyzer.numeric_cols))]
        )
        if len(selected_num) == 0:
            st.warning("Selecciona al menos una columna numérica.")
        else:
            st.dataframe(analyzer.descriptive_stats(selected_num))

    # ------------------------ Ítem 4 ------------------------
    with tabs[3]:
        st.subheader("4) Análisis de valores faltantes")
        miss = analyzer.missing_summary()
        c1, c2 = st.columns([1, 1])
        with c1:
            st.markdown("**Conteo y porcentaje de faltantes**")
            st.dataframe(miss)
        with c2:
            st.markdown("**Visualización simple**")
            top_n = st.slider("Top N columnas con más faltantes", 1, len(df.columns), min(10, len(df.columns)))
            top_miss = miss.head(top_n).sort_values("%_faltantes")
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.barh(top_miss.index, top_miss["%_faltantes"], color="#C44E52")
            ax.set_title("% de faltantes (Top N)")
            ax.set_xlabel("%")
            st.pyplot(fig)
        st.info("Considera imputación, eliminación o técnicas específicas según el impacto en el análisis/modelado.")

    # ------------------------ Ítem 5 ------------------------
    with tabs[4]:
        st.subheader("5) Distribución de variables numéricas")
        st.markdown("Histogramas con **bins** ajustables y **KDE**.")
        default_bins = st.session_state.get("bins_default", 30)
        bins = st.slider("Número de bins", 5, 100, default_bins, step=5)
        cols_num = st.multiselect(
            "Selecciona columnas numéricas a visualizar:",
            options=analyzer.numeric_cols,
            default=analyzer.numeric_cols[: min(4, len(analyzer.numeric_cols))]
        )
        if len(cols_num) > 0:
            fig = analyzer.plot_numerical_distributions(cols_num, bins=bins)
            if fig:
                st.pyplot(fig)
            st.caption("Interpretación: observa sesgos, multimodalidad, colas largas y outliers visibles.")
        else:
            st.warning("Selecciona al menos una columna numérica.")

    # ------------------------ Ítem 6 ------------------------
    with tabs[5]:
        st.subheader("6) Análisis de variables categóricas")
        cols_cat = st.multiselect(
            "Selecciona columnas categóricas a analizar:",
            options=analyzer.categorical_cols,
            default=analyzer.categorical_cols[: min(4, len(analyzer.categorical_cols))]
        )
        top_n = st.slider("Top N categorías por columna", 3, 30, 10)
        if len(cols_cat) > 0:
            fig = analyzer.plot_categorical_counts(cols_cat, top_n=top_n)
            if fig:
                st.pyplot(fig)
            st.caption("Sugerencia: compara proporciones para detectar clases desbalanceadas.")
        else:
            st.warning("Selecciona al menos una columna categórica.")

    # ------------------------ Ítem 7 ------------------------
    with tabs[6]:
        st.subheader("7) Análisis bivariado (numérico vs categórico)")

        # Aquí defines tus columnas fijas
        num_col = "MonthlyCharges"
        cat_col = "Churn"

        # Validación por si el dataset cargado no tiene esas columnas
        if num_col not in analyzer.df.columns or cat_col not in analyzer.df.columns:
            st.error(f"Las columnas fijas '{num_col}' o '{cat_col}' no existen en el dataset cargado.")
            st.stop()

        st.info(f"Analizando automáticamente: **{num_col}** vs **{cat_col}** (columnas fijas)")

        # Gráfico
        fig = analyzer.plot_bivariate_num_cat(num_col, cat_col)
        if fig:
            st.pyplot(fig)
        else:
            st.warning("El gráfico no pudo generarse (posiblemente no hay datos válidos).")

        # Estadísticas por grupo
        st.markdown("**Estadísticas por grupo (media, mediana, cantidad):**")
        grouped = analyzer.group_stats(cat_col, [num_col], agg_funcs=["mean", "median", "count"])
        st.dataframe(grouped)
    # ------------------------ Ítem 8 ------------------------
    with tabs[7]:
        st.subheader("8) Análisis bivariado (categórico vs categórico) — InternetService vs Churn")
        # Columnas fijas
        col1 = "InternetService"
        col2 = "Churn"

        # Validación
        if col1 not in analyzer.df.columns or col2 not in analyzer.df.columns:
            st.error("Las columnas 'InternetService' y 'Churn' no existen en el dataset.")
            st.stop()

        df = analyzer.df

        # Tabla de contingencia (conteo)
        st.markdown("**Tabla de contingencia:**")
        ct = pd.crosstab(df[col1], df[col2])
        st.dataframe(ct)

        # Heatmap simple
        fig = plt.figure(figsize=(6,4))
        sns.heatmap(ct, annot=True, fmt="d", cmap="Blues")
        plt.title("InternetService vs Churn")
        st.pyplot(fig)

    # ------------------------ Ítem 9 ------------------------
    with tabs[8]:
        st.subheader("9) Análisis basado en parámetros seleccionados (dinámico)")
        st.markdown("Configura un análisis flexible usando `selectbox` y `multiselect`.")
        col_tipo = st.selectbox("Tipo de análisis:", ["Resumen por categoría", "Comparar múltiples numéricas por categoría"])
        if col_tipo == "Resumen por categoría":
            if len(analyzer.categorical_cols) == 0 or len(analyzer.numeric_cols) == 0:
                st.warning("Se requieren columnas categóricas y numéricas.")
            else:
                by_col = st.selectbox("Agrupar por (categórica):", analyzer.categorical_cols, key="dyn_by")
                nums = st.multiselect("Columnas numéricas:", analyzer.numeric_cols, default=analyzer.numeric_cols[: min(3, len(analyzer.numeric_cols))], key="dyn_nums")
                if len(nums) > 0:
                    agg = st.multiselect("Agregaciones:", ["mean", "median", "std", "min", "max", "count"], default=["mean", "median", "count"])
                    grouped = analyzer.group_stats(by_col, nums, agg_funcs=agg)
                    st.dataframe(grouped)

                    st.markdown("**Visualización (media por grupo, si corresponde):**")
                    if "mean" in agg:
                        import numpy as np
                        for n in nums:
                            fig, ax = plt.subplots(figsize=(6, 4))
                            mean_series = analyzer.df.groupby(by_col)[n].mean().sort_values(ascending=False)
                            sns.barplot(x=mean_series.values, y=mean_series.index.astype(str), ax=ax, color="#8172B2")
                            ax.set_title(f"Media de {n} por {by_col}")
                            ax.set_xlabel("Media")
                            ax.set_ylabel(by_col)
                            st.pyplot(fig)
                else:
                    st.warning("Selecciona al menos una columna numérica.")
        else:
            st.info("Selecciona varias columnas numéricas y una categórica para comparar sus distribuciones.")
            if len(analyzer.categorical_cols) == 0 or len(analyzer.numeric_cols) == 0:
                st.warning("Se requieren columnas categóricas y numéricas.")
            else:
                by_col = st.selectbox("Agrupar por (categórica):", analyzer.categorical_cols, key="dyn_by2")
                nums = st.multiselect("Columnas numéricas:", analyzer.numeric_cols, default=analyzer.numeric_cols[: min(3, len(analyzer.numeric_cols))], key="dyn_nums2")
                if len(nums) > 0:
                    # Distribución comparada por grupo (boxplots en columnas)
                    col1, col2 = st.columns(2)
                    for i, n in enumerate(nums):
                        ax_col = col1 if i % 2 == 0 else col2
                        with ax_col:
                            fig, ax = plt.subplots(figsize=(6, 4))
                            sns.boxplot(data=analyzer.df, x=by_col, y=n, palette="Pastel1")
                            ax.set_title(f"{n} por {by_col}")
                            st.pyplot(fig)
                else:
                    st.warning("Selecciona al menos una columna numérica.")

    # ------------------------ Ítem 10 ------------------------
    with tabs[9]:
        st.subheader("10) Hallazgos clave")
        findings = analyzer.key_findings(top_k=5)

        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**Faltantes (Top):**")
            if findings["faltantes"]:
                for f in findings["faltantes"]:
                    st.write(f"- {f}")
            else:
                st.write("- No se detectaron faltantes relevantes.")

        with c2:
            st.markdown("**Variabilidad (numéricas):**")
            if findings["variabilidad"]:
                for f in findings["variabilidad"]:
                    st.write(f"- {f}")
            else:
                st.write("- No se pudo calcular dispersión (no hay numéricas).")

        with c3:
            st.markdown("**Categorías dominantes (fijas):**")

            # Define aquí tus columnas categóricas fijas
            fixed_cat_cols = ["gender", "Partner", "Dependents", "MultipleLines","InternetService","TechSupport","Contract"]

            # Verifica cuáles existen en el dataset
            existing = [c for c in fixed_cat_cols if c in analyzer.df.columns]
            missing = [c for c in fixed_cat_cols if c not in analyzer.df.columns]

            if len(existing) == 0:
                st.write("- Ninguna de las columnas fijas existe en el dataset actual.")
            else:
                for col in existing:
                    vc = analyzer.df[col].astype(str).value_counts(dropna=False)
                    if vc.empty:
                        st.write(f"- **{col}**: sin datos.")
                        continue
                    top_cat = vc.index[0]
                    top_count = int(vc.iloc[0])
                    total = int(vc.sum())
                    pct = (top_count / total * 100) if total > 0 else 0
                    st.write(f"- En **{col}**, la categoría más común es **'{top_cat}'** "
                        f"({top_count} de {total}, {pct:.2f}%).")

            if missing:
                st.caption(f"Columnas no encontradas en el dataset: {', '.join(missing)}")

        st.info("Usa estos insights para guiar la limpieza, ingeniería de características y selección de modelos.")