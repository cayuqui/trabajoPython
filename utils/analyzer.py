# utils/analyzer.py
from io import StringIO
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


class DataAnalyzer:
    """
    Clase para análisis exploratorio de datos (EDA).
    Encapsula estadísticas descriptivas, clasificación de variables y visualizaciones.
    """
    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        self.numeric_cols, self.categorical_cols = self.classify_variables()

    # -----------------------------
    # Información general
    # -----------------------------
    def get_info_text(self) -> str:
        buffer = StringIO()
        self.df.info(buf=buffer)
        info_str = buffer.getvalue()
        return info_str

    def dtypes_overview(self) -> pd.Series:
        return self.df.dtypes

    def missing_summary(self) -> pd.DataFrame:
        miss = self.df.isna().sum()
        perc = (miss / len(self.df) * 100).round(2)
        out = pd.DataFrame({"n_faltantes": miss, "%_faltantes": perc})
        return out.sort_values(by="n_faltantes", ascending=False)

    # -----------------------------
    # Clasificación de variables
    # -----------------------------
    def classify_variables(self) -> Tuple[List[str], List[str]]:
        num = self.df.select_dtypes(include=["number"]).columns.tolist()
        cat = self.df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

        # Heurística: convierte columnas object que sean numéricas a numérico
        # (sin alterar el df original; sólo se usa para clasificación)
        for c in [c for c in self.df.columns if c not in num + cat]:
            # Cols temporales que no entraron en num/cat (pocos casos)
            pass

        # Intento adicional: object que parecen numéricas
        for c in self.df.select_dtypes(include=["object"]).columns:
            sample = self.df[c].dropna().astype(str).str.replace(",", ".", regex=False)
            if len(sample) == 0:
                continue
            is_numeric_like = sample.str.match(r"^-?\d+(\.\d+)?$").mean() > 0.9
            if is_numeric_like and c not in num:
                num.append(c)
                if c in cat:
                    cat.remove(c)

        # Asegura unicidad
        num = list(dict.fromkeys(num))
        cat = [c for c in self.df.columns if c not in num]
        return num, cat

    # -----------------------------
    # Estadísticas descriptivas
    # -----------------------------
    def descriptive_stats(self, numeric_columns: Optional[List[str]] = None) -> pd.DataFrame:
        if numeric_columns is None:
            numeric_columns = self.numeric_cols
        # --- PASO CRÍTICO: Conversión de tipos ---
        for col in numeric_columns:
        # Convertimos a numérico por si vienen como strings
            self.df[col] = pd.to_numeric(self.df[col], errors='coerce')
            
        desc = self.df[numeric_columns].describe().T
        # Mediana
        desc["median"] = self.df[numeric_columns].median()
        # Moda (puede ser multimodal; tomamos la primera disponible)
        modes = {}
        for c in numeric_columns:
            m = self.df[c].mode(dropna=True)
            modes[c] = m.iloc[0] if len(m) > 0 else np.nan
        desc["mode"] = pd.Series(modes)
        return desc[["count", "mean", "median", "mode", "std", "min", "25%", "50%", "75%", "max"]]

    # -----------------------------
    # Visualizaciones
    # -----------------------------
    def plot_numerical_distributions(self, columns: List[str], bins: int = 20):
        n = len(columns)
        if n == 0:
            return None
        cols = 2
        rows = int(np.ceil(n / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 4 * rows))
        axes = np.array(axes).reshape(rows, cols)
        for i, col in enumerate(columns):
            r, c = divmod(i, cols)
            ax = axes[r, c]
            sns.histplot(self.df[col].dropna(), bins=bins, kde=True, ax=ax, color="#4C72B0")
            ax.set_title(f"Histograma: {col}")
        # Oculta ejes vacíos
        for j in range(i + 1, rows * cols):
            r, c = divmod(j, cols)
            axes[r, c].axis("off")
        plt.tight_layout()
        return fig

    def plot_categorical_counts(self, columns: List[str], top_n: int = 10):
        n = len(columns)
        if n == 0:
            return None
        cols = 2
        rows = int(np.ceil(n / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 4 * rows))
        axes = np.array(axes).reshape(rows, cols)
        for i, col in enumerate(columns):
            r, c = divmod(i, cols)
            ax = axes[r, c]
            vc = self.df[col].value_counts(dropna=False).head(top_n)
            sns.barplot(x=vc.values, y=vc.index.astype(str), ax=ax, color="#55A868")
            ax.set_title(f"Conteos: {col}")
            ax.set_xlabel("Frecuencia")
            ax.set_ylabel("Categoría")
        for j in range(i + 1, rows * cols):
            r, c = divmod(j, cols)
            axes[r, c].axis("off")
        plt.tight_layout()
        return fig

    def plot_bivariate_num_cat(self, num_col: str, cat_col: str):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        sns.boxplot(data=self.df, x=cat_col, y=num_col, ax=axes[0], palette="Set2")
        axes[0].set_title(f"{num_col} por {cat_col} (Boxplot)")
        sns.violinplot(data=self.df, x=cat_col, y=num_col, ax=axes[1], palette="Set3")
        axes[1].set_title(f"{num_col} por {cat_col} (Violin)")
        plt.tight_layout()
        return fig

    def bivariate_cat_cat_crosstab(self, cat1: str, cat2: str, normalize: bool = False) -> pd.DataFrame:
        if normalize:
            ct = pd.crosstab(self.df[cat1], self.df[cat2], normalize="index")
        else:
            ct = pd.crosstab(self.df[cat1], self.df[cat2])
        return ct

    def plot_cat_cat_heatmap(self, ct: pd.DataFrame, title: str = "Crosstab (Heatmap)"):
        plt.figure(figsize=(8, 6))
        sns.heatmap(ct, annot=True, fmt=".2f" if ct.max().max() <= 1 else "g", cmap="Blues")
        plt.title(title)
        plt.tight_layout()
        return plt.gcf()

    # -----------------------------
    # Análisis dinámico
    # -----------------------------
    def group_stats(self, by_col: str, numeric_cols: List[str], agg_funcs: List[str] = None) -> pd.DataFrame:
        if agg_funcs is None:
            agg_funcs = ["mean", "median", "std", "count"]
        grouped = self.df.groupby(by_col)[numeric_cols].agg(agg_funcs)
        return grouped

    # -----------------------------
    # Hallazgos clave (resumen)
    # -----------------------------
    def key_findings(self, top_k: int = 5) -> Dict[str, List[str]]:
        findings = {"faltantes": [], "variabilidad": [], "categorias": []}

        # Faltantes
        miss = self.missing_summary().head(top_k)
        for idx, row in miss.iterrows():
            if row["n_faltantes"] > 0:
                findings["faltantes"].append(
                    f"'{idx}' tiene {int(row['n_faltantes'])} valores faltantes ({row['%_faltantes']}%)."
                )

        # Variabilidad (numéricas con mayor std)
        if len(self.numeric_cols) > 0:
            stds = self.df[self.numeric_cols].std(numeric_only=True).sort_values(ascending=False).head(top_k)
            for col, val in stds.items():
                findings["variabilidad"].append(f"Alta dispersión en '{col}' (std = {val:.2f}).")

        # Categorías más frecuentes
        for c in self.categorical_cols[:top_k]:
            vc = self.df[c].value_counts(dropna=False).head(1)
            if len(vc) > 0:
                findings["categorias"].append(
                    f"En '{c}', la categoría más común es '{vc.index[0]}' ({int(vc.iloc[0])} registros)."
                )
        return findings