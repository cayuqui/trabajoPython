# modules/conclusions.py
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from utils.analyzer import DataAnalyzer

def _find_col(df: pd.DataFrame, candidates):
    """Devuelve el primer nombre de columna que exista en df de una lista de candidatos."""
    for c in candidates:
        if c in df.columns:
            return c
    return None

def _rate_by_category(df, target_col, cat_col):
    """Retorna tasa de churn por categoría y dataframe ordenado desc."""
    tbl = (df.groupby(cat_col)[target_col]
           .apply(lambda s: (s.astype(str).str.lower().isin(["yes", "si", "true", "1", "churn", "yes"]).mean()
                             if s.dtype == object else s.astype(int).mean()))
           .rename("churn_rate")
           .sort_values(ascending=False)
           .to_frame())
    # Si target es 'Yes/No' como string, conviértelo a 1/0 para robustez
    return tbl

def render(analyzer: DataAnalyzer):
    st.title("🧠 Conclusiones finales")
    st.caption("Sección enfocada en **toma de decisiones**. Análisis exploratorio y visual para comprender causas asociadas a la **fuga de clientes (Churn)**.")

    df = analyzer.df.copy()

    # -----------------------------
    # 1) Detección robusta de columnas estándar de churn y drivers frecuentes
    # -----------------------------
    churn_col = _find_col(df, ["Churn", "churn", "CHURN", "Target", "Exited", "Attrition_Flag"])
    tenure_col = _find_col(df, ["tenure", "Tenure", "ANTIGUEDAD"])
    charges_col = _find_col(df, ["MonthlyCharges", "Monthly_Charges", "monthly_charges", "TotalCharges", "total_charges"])
    contract_col = _find_col(df, ["Contract", "contract"])
    internet_col = _find_col(df, ["InternetService", "internetservice"])
    gender_col = _find_col(df, ["gender", "Gender"])
    partner_col = _find_col(df, ["Partner", "has_partner"])
    dependents_col = _find_col(df, ["Dependents", "dependents"])
    multiline_col = _find_col(df, ["MultipleLines", "multiplelines"])

    # Validación fuerte: necesitamos una columna de churn
    if churn_col is None:
        st.error("No se encontró la columna objetivo de fuga de clientes (p. ej., 'Churn'). Ajusta el nombre en tu dataset.")
        st.stop()

    # Convertir churn a binario robusto para cálculos
    churn_series = df[churn_col]
    if churn_series.dtype == object:
        churn_bin = churn_series.astype(str).str.lower().isin(["yes", "si", "true", "1", "churn", "y", "t"]).astype(int)
    else:
        # Si es numérico, asumimos 1=fuga, 0=retención
        churn_bin = churn_series.fillna(0).astype(int)

    df["_churn_bin"] = churn_bin

    st.subheader("📌 Resumen visual clave (contexto)")

    # --- A) Tasa general de churn
    churn_rate = churn_bin.mean()
    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("Tasa general de Churn", f"{churn_rate*100:.2f}%")
    with c2:
        st.metric("Clientes (n)", f"{len(df):,}")
    with c3:
        st.metric("Fugas (n)", f"{int(churn_bin.sum()):,}")

    # --- B) Tasa de churn por tipo de contrato (si existe)
    if contract_col is not None:
        rate_contract = (df.groupby(contract_col)["_churn_bin"].mean().sort_values(ascending=False))
        fig, ax = plt.subplots(figsize=(5.5, 3.8))
        sns.barplot(x=rate_contract.values*100, y=rate_contract.index.astype(str), ax=ax, color="#C44E52")
        ax.set_title("Churn por tipo de contrato (%)")
        ax.set_xlabel("% churn")
        st.pyplot(fig)

    # --- C) Tasa de churn por InternetService 
    if internet_col is not None:
        rate_internet = (df.groupby(internet_col)["_churn_bin"].mean().sort_values(ascending=False))
        fig, ax = plt.subplots(figsize=(5.5, 3.8))
        sns.barplot(x=rate_internet.values*100, y=rate_internet.index.astype(str), ax=ax, color="#4C72B0")
        ax.set_title("Churn por tipo de InternetService (%)")
        ax.set_xlabel("% churn")
        st.pyplot(fig)

    # --- D) Cargos vs Churn 
    if charges_col is not None:
        fig, ax = plt.subplots(figsize=(5.5, 3.8))
        sns.boxplot(data=df, x=df["_churn_bin"].map({0: "No Churn", 1: "Churn"}), y=charges_col, palette="Set2", ax=ax, showfliers=False)
        ax.set_title(f"{charges_col} por estado de Churn (boxplot)")
        ax.set_xlabel("Estado de Churn")
        ax.set_ylabel(charges_col)
        st.pyplot(fig)

    # --- E) Tenure vs Churn 
    if tenure_col is not None:
        fig, ax = plt.subplots(figsize=(5.5, 3.8))
        sns.boxplot(data=df, x=df["_churn_bin"].map({0: "No Churn", 1: "Churn"}), y=tenure_col, palette="Pastel1", ax=ax, showfliers=False)
        ax.set_title(f"{tenure_col} por estado de Churn (boxplot)")
        ax.set_xlabel("Estado de Churn")
        ax.set_ylabel(tenure_col)
        st.pyplot(fig)

    st.markdown("---")
    st.subheader("🧾 5 Conclusiones finales (enfoque de decisión)")

    conclusiones = []

    # 1) Contratos 
    if contract_col is not None and df[contract_col].nunique() >= 2:
        rates = (df.groupby(contract_col)["_churn_bin"].mean().sort_values(ascending=False))
        peor = rates.index[0]
        mejor = rates.index[-1]
        conclusiones.append(
            f"**El tipo de contrato influye en la fuga**: '{peor}' presenta la mayor tasa de Abandono "
            f"({rates.iloc[0]*100:.1f}%) mientras que '{mejor}' exhibe la menor ({rates.iloc[-1]*100:.1f}%). "
            f"**Acción**: incentivar el cambio hacia contratos de menor Abandono (e.g., descuentos por permanencia, upgrades)."
        )

    # 2) InternetService 
    if internet_col is not None and df[internet_col].nunique() >= 2:
        rates = (df.groupby(internet_col)["_churn_bin"].mean().sort_values(ascending=False))
        peor = rates.index[0]
        conclusiones.append(
            f"**La experiencia por tipo de servicio de Internet es crítica**: '{peor}' concentra la mayor tasa de abandono "
            f"({rates.iloc[0]*100:.1f}%). **Acción**: priorizar mejoras de calidad/soporte o paquetes de retención para ese segmento."
        )

    # 3) Cargos mensuales vs Abandono
    if charges_col is not None:
        # Discretizamos cargos para umbrales
        q75 = df[charges_col].quantile(0.75)
        high_cost_rate = df.loc[df[charges_col] >= q75, "_churn_bin"].mean()
        low_cost_rate = df.loc[df[charges_col] < q75, "_churn_bin"].mean()
        conclusiones.append(
            f"**Precio y percepción de valor impactan la fuga**: clientes en el cuartil superior de {charges_col} "
            f"presentan mayor abandono ({high_cost_rate*100:.1f}%) vs segmentos de menor cargo ({low_cost_rate*100:.1f}%). "
            f"**Acción**: ofrecer paquetes de valor, descuentos focalizados o comunicación de beneficios."
        )

    # 4) Antigüedad (tenure) vs churn 
    if tenure_col is not None:
        q25 = df[tenure_col].quantile(0.25)
        early_rate = df.loc[df[tenure_col] <= q25, "_churn_bin"].mean()
        late_rate = df.loc[df[tenure_col] > q25, "_churn_bin"].mean()
        conclusiones.append(
            f"**Riesgo temprano**: la fuga es mayor en clientes de menor antigüedad (≤ P25 de {tenure_col}), "
            f"con {early_rate*100:.1f}% vs {late_rate*100:.1f}% en el resto. **Acción**: programas de onboarding, "
            f"seguimiento proactivo y ofertas en los primeros meses."
        )

    

    # Si por alguna razón no alcanzamos 5 conclusiones (faltan columnas), completamos con una general basada en tasa global
    while len(conclusiones) < 5:
        conclusiones.append(
            f"**Priorizar retención**: con una tasa general de churn de {churn_rate*100:.1f}%, conviene "
            f"enfocar esfuerzos en segmentos y momentos críticos de la experiencia del cliente (soporte, precio, fidelización)."
        )

    # Mostrar 5 conclusiones finales
    for i, c in enumerate(conclusiones[:5], start=1):
        st.markdown(f"**Conclusión {i}.** {c}")

    st.info("Estas conclusiones se basan en análisis exploratorio y visual del dataset cargado, y están orientadas a **acciones de retención** .")