# -*- coding: utf-8 -*-
"""
Evaluación Final - Análisis de Datos (UAIN1008V)
Tema: Optimización de la Cadena de Suministro a través del Análisis de Datos
Autora: Yerimi Daniela Granda Mendoza (N00502207)
Docente: Vaneza Bernardet Arteaga Vega

Nota: el caso no entrega un archivo de datos, por lo que el conjunto histórico se
construye de forma simulada (semilla fija = 2026) con anomalías controladas. Con la
misma semilla, el resultado es idéntico en cada ejecución.

Uso (desde la raíz del proyecto):  python src/pipeline_analisis_datos.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats


def generar_dataset_crudo(ruta_salida="data/raw/ventas_consumo_masivo_raw.csv"):
    """Genera el conjunto de datos histórico (120,000 registros) con anomalías controladas."""
    np.random.seed(2026)
    n_base = 119280
    fechas = pd.date_range("2025-12-01", "2026-11-30", freq="D")

    categorias = ["Alimentos", "Cuidado del Hogar", "Cuidado Personal"]
    marcas_map = {
        "Alimentos": ["Alacena", "Primor", "Don Vittorio", "Nicolini", "Blanca Flor"],
        "Cuidado del Hogar": ["Bolívar", "Opal", "Marsella", "Sapolio", "Patito"],
        "Cuidado Personal": ["Fresh", "Mirror", "Aval", "Dento", "Plusbelle"],
    }
    canales = ["Tradicional", "Moderno", "B2B"]
    regiones = ["Lima", "Norte", "Sur", "Centro", "Oriente"]

    df = pd.DataFrame({
        "ID_Transaccion": [f"TRX-{i:06d}" for i in range(1, n_base + 1)],
        "Fecha_Venta": np.random.choice(fechas, size=n_base),
        "Categoria": np.random.choice(categorias, size=n_base, p=[0.55, 0.25, 0.20]),
        "Canal_Distribucion": np.random.choice(canales, size=n_base, p=[0.74, 0.19, 0.07]),
        "Region": np.random.choice(regiones, size=n_base, p=[0.46, 0.20, 0.14, 0.12, 0.08]),
    })

    df["Marca"] = [np.random.choice(marcas_map[c]) for c in df["Categoria"]]
    df["ID_Producto"] = [
        "SKU-" + c[:3].upper() + "-" + str(np.random.randint(100, 999))
        for c in df["Categoria"]
    ]

    tiene_desc = np.random.rand(n_base) < 0.24
    desc_vals = np.round(np.random.uniform(0.05, 0.35, size=n_base), 2)
    df["Descuento_Pct"] = np.where(tiene_desc, desc_vals, 0.00)

    base_qty = np.where(
        df["Canal_Distribucion"] == "B2B",
        np.random.gamma(3.8, 72, n_base),
        np.where(
            df["Canal_Distribucion"] == "Moderno",
            np.random.gamma(3.2, 46, n_base),
            np.random.gamma(3.0, 38, n_base),
        ),
    )
    df["Cantidad_Vendida"] = np.maximum(
        1, np.round(base_qty * (1 + 4.8 * df["Descuento_Pct"]))
    ).astype(int)

    base_price = np.where(
        df["Categoria"] == "Alimentos",
        np.random.gamma(3.2, 5.4, n_base),
        np.where(
            df["Categoria"] == "Cuidado del Hogar",
            np.random.gamma(3.5, 6.0, n_base),
            np.random.gamma(3.3, 6.8, n_base),
        ),
    )
    df["Precio_Unitario"] = np.round(np.clip(base_price, 1.50, 140.00), 2)

    base_log = np.where(
        df["Region"] == "Oriente",
        np.random.gamma(3.5, 1.18, n_base),
        np.where(
            df["Region"] == "Lima",
            np.random.gamma(3.0, 0.42, n_base),
            np.random.gamma(3.0, 0.64, n_base),
        ),
    )
    df["Costo_Logistico"] = np.round(np.clip(base_log, 0.25, 22.00), 2)
    df["Venta_Total"] = np.round(
        df["Cantidad_Vendida"] * df["Precio_Unitario"] * (1 - df["Descuento_Pct"]), 2
    )

    # Inyección de anomalías de calidad para auditoría
    idx_out_qty = np.random.choice(df.index, size=940, replace=False)
    df.loc[idx_out_qty, "Cantidad_Vendida"] = np.random.randint(1500, 4800, size=940)
    df.loc[idx_out_qty, "Venta_Total"] = np.round(
        df.loc[idx_out_qty, "Cantidad_Vendida"]
        * df.loc[idx_out_qty, "Precio_Unitario"]
        * (1 - df.loc[idx_out_qty, "Descuento_Pct"]),
        2,
    )

    idx_out_price = np.random.choice(df.index.difference(idx_out_qty), size=410, replace=False)
    df.loc[idx_out_price, "Precio_Unitario"] = np.round(
        df.loc[idx_out_price, "Precio_Unitario"] * 10, 2
    )
    df.loc[idx_out_price, "Venta_Total"] = np.round(
        df.loc[idx_out_price, "Cantidad_Vendida"]
        * df.loc[idx_out_price, "Precio_Unitario"]
        * (1 - df.loc[idx_out_price, "Descuento_Pct"]),
        2,
    )

    idx_neg = np.random.choice(df.index, size=135, replace=False)
    df.loc[idx_neg, "Cantidad_Vendida"] = -np.random.randint(1, 25, size=135)
    df.loc[idx_neg, "Venta_Total"] = np.round(
        df.loc[idx_neg, "Cantidad_Vendida"] * df.loc[idx_neg, "Precio_Unitario"], 2
    )

    df["Fecha_Venta"] = df["Fecha_Venta"].dt.strftime("%Y-%m-%d")
    idx_bad_date = np.random.choice(df.index, size=62, replace=False)
    df.loc[idx_bad_date[:35], "Fecha_Venta"] = "2099-01-15"
    df.loc[idx_bad_date[35:], "Fecha_Venta"] = "1900-01-01"

    idx_typo = np.random.choice(df.index, size=480, replace=False)
    df.loc[idx_typo[:280], "Canal_Distribucion"] = "tradicional "
    df.loc[idx_typo[280:400], "Canal_Distribucion"] = "Tradicionales"
    df.loc[idx_typo[400:], "Canal_Distribucion"] = "Mod."

    idx_math = np.random.choice(df.index.difference(idx_neg), size=610, replace=False)
    df.loc[idx_math, "Venta_Total"] = np.round(df.loc[idx_math, "Venta_Total"] * 1.18, 2)

    avail = df.index.difference(idx_typo)
    idx_null_canal = np.random.choice(avail, size=1680, replace=False)
    avail = avail.difference(idx_null_canal)
    idx_null_region = np.random.choice(avail, size=1320, replace=False)
    avail = avail.difference(idx_null_region)
    idx_null_costo = np.random.choice(avail, size=1140, replace=False)

    df.loc[idx_null_canal, "Canal_Distribucion"] = np.nan
    df.loc[idx_null_region, "Region"] = np.nan
    df.loc[idx_null_costo, "Costo_Logistico"] = np.nan

    dups = df.sample(n=720, random_state=2026)
    df_raw = (
        pd.concat([df, dups], ignore_index=True)
        .sample(frac=1, random_state=2026)
        .reset_index(drop=True)
    )

    os.makedirs(os.path.dirname(ruta_salida), exist_ok=True)
    df_raw.to_csv(ruta_salida, index=False)
    return df_raw


def diagnosticar_calidad(df_raw):
    """Sección 1: Diagnóstico de nulos, duplicados, outliers y reglas de consistencia."""
    print("=== 1. DIAGNÓSTICO DE CALIDAD DE DATOS ===")
    print(f"Dimensiones: {df_raw.shape[0]:,} filas x {df_raw.shape[1]} columnas")
    print(f"Duplicados exactos: {df_raw.duplicated().sum()} ({df_raw.duplicated().mean()*100:.2f}%)")
    print("Nulos por columna:")
    print(df_raw.isnull().sum()[df_raw.isnull().sum() > 0])
    print(
        f"Filas con >= 1 nulo: {df_raw.isnull().any(axis=1).sum()} "
        f"({df_raw.isnull().any(axis=1).mean()*100:.2f}%)"
    )

    for col in ["Cantidad_Vendida", "Venta_Total"]:
        q1, q3 = df_raw[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        lim_sup = q3 + 1.5 * iqr
        out_iqr = ((df_raw[col] < q1 - 1.5 * iqr) | (df_raw[col] > lim_sup)).sum()
        out_z = (np.abs(stats.zscore(df_raw[col])) > 3).sum()
        print(
            f"{col} -> IQR (k=1.5): LimSup={lim_sup:.2f}, Outliers={out_iqr} ({out_iqr/len(df_raw)*100:.2f}%) | "
            f"Z-Score (|Z|>3): Outliers={out_z} ({out_z/len(df_raw)*100:.2f}%)"
        )

    r1_neg = (df_raw["Cantidad_Vendida"] <= 0).sum()
    fechas_dt = pd.to_datetime(df_raw["Fecha_Venta"], errors="coerce")
    r2_date = ((fechas_dt < "2025-12-01") | (fechas_dt > "2026-11-30") | fechas_dt.isna()).sum()
    r3_cat = (~df_raw["Canal_Distribucion"].dropna().isin({"Tradicional", "Moderno", "B2B"})).sum()
    calc_venta = np.round(
        df_raw["Cantidad_Vendida"] * df_raw["Precio_Unitario"] * (1 - df_raw["Descuento_Pct"]), 2
    )
    r4_math = (np.abs(df_raw["Venta_Total"] - calc_venta) > 0.05).sum()
    print(f"Reglas rotas -> R1(Neg): {r1_neg}, R2(Fecha): {r2_date}, R3(Canal): {r3_cat}, R4(Math): {r4_math}")

    # Índice de integridad: % de registros sin ningún problema detectado
    # (no duplicado, sin nulos y sin ninguna de las 4 reglas rotas)
    canal_ok = df_raw["Canal_Distribucion"].isin({"Tradicional", "Moderno", "B2B"}) | df_raw["Canal_Distribucion"].isna()
    fila_mala = (
        df_raw.duplicated()
        | df_raw.isnull().any(axis=1)
        | (df_raw["Cantidad_Vendida"] <= 0)
        | (fechas_dt < "2025-12-01") | (fechas_dt > "2026-11-30") | fechas_dt.isna()
        | ~canal_ok
        | (np.abs(df_raw["Venta_Total"] - calc_venta) > 0.05)
    )
    integridad = (1 - fila_mala.mean()) * 100
    print(f"Registros con al menos un problema: {fila_mala.sum()} ({fila_mala.mean()*100:.2f}%) -> Integridad = {integridad:.2f}%")
    return {
        "filas": int(len(df_raw)), "duplicados": int(df_raw.duplicated().sum()),
        "nulos_por_columna": {k: int(v) for k, v in df_raw.isnull().sum()[df_raw.isnull().sum() > 0].items()},
        "filas_con_nulo": int(df_raw.isnull().any(axis=1).sum()),
        "reglas": {"R1": int(r1_neg), "R2": int(r2_date), "R3": int(r3_cat), "R4": int(r4_math)},
        "integridad_raw": round(float(integridad), 2),
        "filas_con_problema": int(fila_mala.sum()),
        "venta_min": float(df_raw["Venta_Total"].min()), "venta_media": float(df_raw["Venta_Total"].mean()),
        "venta_max": float(df_raw["Venta_Total"].max()),
    }


def limpiar_y_transformar(df_raw, ruta_salida="data/processed/ventas_consumo_masivo_clean.csv"):
    """Sección 2: Pipeline reproducible de limpieza y validación."""
    print("\n=== 2. LIMPIEZA Y TRANSFORMACIÓN ===")
    df_clean = df_raw.drop_duplicates().reset_index(drop=True)

    df_clean["Canal_Distribucion"] = df_clean["Canal_Distribucion"].replace({
        "tradicional ": "Tradicional",
        "Tradicionales": "Tradicional",
        "Mod.": "Moderno",
    })
    df_clean["Fecha_Venta"] = pd.to_datetime(df_clean["Fecha_Venta"]).clip(
        pd.Timestamp("2025-12-01"), pd.Timestamp("2026-11-30")
    )

    df_clean["Canal_Distribucion"] = df_clean["Canal_Distribucion"].fillna(
        df_clean["Canal_Distribucion"].mode()[0]
    )
    df_clean["Region"] = df_clean["Region"].fillna(df_clean["Region"].mode()[0])
    df_clean["Costo_Logistico"] = df_clean["Costo_Logistico"].fillna(
        df_clean.groupby("Region")["Costo_Logistico"].transform("median")
    )

    df_clean["Cantidad_Vendida"] = df_clean["Cantidad_Vendida"].abs()
    p99_qty = int(np.percentile(df_clean["Cantidad_Vendida"], 99))
    p99_price = np.round(np.percentile(df_clean["Precio_Unitario"], 99), 2)

    df_clean["Cantidad_Vendida"] = np.clip(df_clean["Cantidad_Vendida"], 1, p99_qty)
    df_clean["Precio_Unitario"] = np.clip(df_clean["Precio_Unitario"], 0.50, p99_price)
    df_clean["Venta_Total"] = np.round(
        df_clean["Cantidad_Vendida"] * df_clean["Precio_Unitario"] * (1 - df_clean["Descuento_Pct"]),
        2,
    )

    os.makedirs(os.path.dirname(ruta_salida), exist_ok=True)
    df_clean.to_csv(ruta_salida, index=False)
    print(f"Registros limpios finales: {len(df_clean):,} | Nulos restantes: {df_clean.isnull().sum().sum()}")
    return df_clean


def ejecutar_eda_y_kpis(df_clean):
    """Sección 3 y 4: Estadísticas descriptivas, pruebas de hipótesis y cálculo de KPIs."""
    print("\n=== 3. ANÁLISIS EXPLORATORIO (EDA) ===")
    num_cols = ["Cantidad_Vendida", "Precio_Unitario", "Venta_Total", "Descuento_Pct", "Costo_Logistico"]
    for c in num_cols:
        s = df_clean[c]
        print(
            f"{c}: Media={s.mean():.2f}, Mediana={s.median():.2f}, DE={s.std():.2f}, "
            f"IQR={s.quantile(0.75)-s.quantile(0.25):.2f}, Min={s.min():.2f}, Max={s.max():.2f}"
        )

    rho, p_rho = stats.spearmanr(df_clean["Descuento_Pct"], df_clean["Cantidad_Vendida"])
    grupos_costo = [g["Costo_Logistico"].values for _, g in df_clean.groupby("Region")]
    f_stat, p_val_f = stats.f_oneway(*grupos_costo)
    print(f"Spearman Descuento vs Cantidad: rho={rho:.4f} (p={p_rho:.2e})")
    print(f"ANOVA Costo Logístico por Región: F={f_stat:.2f} (p={p_val_f:.2e})")

    print("\n=== 4. INDICADORES CLAVE DE DESEMPEÑO (KPIs) ===")
    venta_global = df_clean["Venta_Total"].sum()
    costo_log_total = (df_clean["Costo_Logistico"] * df_clean["Cantidad_Vendida"]).sum()
    print(f"KPI 1 - Costo Logístico Relativo (CLR): {costo_log_total / venta_global * 100:.2f}%")
    print(f"KPI 2 - Volumen Promedio de Ticket (VPT): {df_clean['Cantidad_Vendida'].mean():.2f} unid.")
    print(f"KPI 3 - Ticket Promedio de Venta (TPV): S/ {df_clean['Venta_Total'].mean():,.2f}")
    print(f"KPI 4 - Tasa de Penetración de Descuentos (TPD): {(df_clean['Descuento_Pct'] > 0).mean() * 100:.2f}%")
    share_trad = (
        df_clean.loc[df_clean["Canal_Distribucion"] == "Tradicional", "Venta_Total"].sum()
        / venta_global
        * 100
    )
    print(f"KPI 5 - Participación Canal Tradicional: {share_trad:.2f}%")


def generar_visualizaciones(df_clean, dir_charts="charts"):
    """Genera las 6 figuras del EDA (las 2 vistas del panel salen de generar_panel_estatico)."""
    os.makedirs(dir_charts, exist_ok=True)
    df_clean = df_clean.copy()
    df_clean["Fecha_Venta"] = pd.to_datetime(df_clean["Fecha_Venta"])
    df_clean["Mes"] = df_clean["Fecha_Venta"].dt.to_period("M").astype(str)

    sns.set_theme(style="whitegrid", font_scale=1.05)
    palette_corp = ["#1B365D", "#2E6B9E", "#E07A5F", "#3D405B", "#81B29A"]
    order_reg = ["Lima", "Sur", "Norte", "Centro", "Oriente"]

    # Figura 1: Participación por Canal
    plt.figure(figsize=(7.5, 4.3))
    canal_pct = df_clean["Canal_Distribucion"].value_counts(normalize=True) * 100
    ax = sns.barplot(x=canal_pct.index, y=canal_pct.values, palette=["#1B365D", "#2E6B9E", "#E07A5F"])
    plt.title("Figura 1. Participación de Transacciones por Canal de Distribución (%)", fontsize=12, fontweight="bold", pad=12)
    plt.xlabel("Canal de Distribución", fontsize=10, fontweight="bold")
    plt.ylabel("Porcentaje de Transacciones (%)", fontsize=10, fontweight="bold")
    plt.ylim(0, 85)
    for p in ax.patches:
        ax.annotate(
            f"{p.get_height():.2f}%",
            (p.get_x() + p.get_width() / 2.0, p.get_height() + 1.5),
            ha="center", va="bottom", fontsize=10, fontweight="bold", color="#1B365D",
        )
    plt.tight_layout()
    plt.savefig(f"{dir_charts}/fig1_canal_barras.png", dpi=220)
    plt.close()

    # Figura 2: Histograma + KDE Venta Total
    plt.figure(figsize=(7.5, 4.3))
    sns.histplot(df_clean["Venta_Total"], bins=45, kde=True, color="#2E6B9E", edgecolor="white", alpha=0.75)
    plt.axvline(df_clean["Venta_Total"].mean(), color="#D9534F", linestyle="--", linewidth=1.8, label=f"Media: S/ {df_clean['Venta_Total'].mean():,.2f}")
    plt.axvline(df_clean["Venta_Total"].median(), color="#2CA02C", linestyle="-.", linewidth=1.8, label=f"Mediana: S/ {df_clean['Venta_Total'].median():,.2f}")
    plt.title("Figura 2. Distribución de la Venta Total por Transacción (PEN)", fontsize=12, fontweight="bold", pad=12)
    plt.xlabel("Venta Total por Ticket (PEN)", fontsize=10, fontweight="bold")
    plt.ylabel("Frecuencia Absoluta (Transacciones)", fontsize=10, fontweight="bold")
    plt.xlim(0, 18000)
    plt.legend(frameon=True, facecolor="white")
    plt.tight_layout()
    plt.savefig(f"{dir_charts}/fig2_venta_hist_kde.png", dpi=220)
    plt.close()

    # Figura 3: Boxplot Cantidad por Categoría
    plt.figure(figsize=(7.5, 4.3))
    sns.boxplot(data=df_clean, x="Categoria", y="Cantidad_Vendida", palette=["#1B365D", "#2E6B9E", "#81B29A"], showfliers=False)
    plt.title("Figura 3. Dispersión de Cantidad Vendida (Unidades) por Categoría", fontsize=12, fontweight="bold", pad=12)
    plt.xlabel("Categoría de Producto", fontsize=10, fontweight="bold")
    plt.ylabel("Cantidad Vendida (Unidades)", fontsize=10, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{dir_charts}/fig3_cantidad_categoria_box.png", dpi=220)
    plt.close()

    # Figura 4: Dispersión Descuento vs Cantidad
    rho_fig = stats.spearmanr(df_clean["Descuento_Pct"], df_clean["Cantidad_Vendida"])[0]
    sample_sc = df_clean.sample(n=3500, random_state=2026)
    plt.figure(figsize=(7.5, 4.3))
    sns.regplot(
        data=sample_sc,
        x=sample_sc["Descuento_Pct"] * 100,
        y="Cantidad_Vendida",
        scatter_kws={"alpha": 0.28, "color": "#2E6B9E", "s": 18},
        line_kws={"color": "#E07A5F", "linewidth": 2.2, "label": f"Tendencia lineal (Spearman ρ = {rho_fig:.2f})"},
    )
    plt.title("Figura 4. Relación entre Porcentaje de Descuento y Cantidad Vendida", fontsize=12, fontweight="bold", pad=12)
    plt.xlabel("Descuento Aplicado (%)", fontsize=10, fontweight="bold")
    plt.ylabel("Cantidad Vendida (Unidades)", fontsize=10, fontweight="bold")
    plt.legend(frameon=True, facecolor="white")
    plt.tight_layout()
    plt.savefig(f"{dir_charts}/fig4_descuento_cantidad_scatter.png", dpi=220)
    plt.close()

    # Figura 5: Violín Costo Logístico por Región
    plt.figure(figsize=(7.5, 4.3))
    sns.violinplot(data=df_clean, x="Region", y="Costo_Logistico", order=order_reg, palette=palette_corp, cut=0)
    plt.title("Figura 5. Distribución del Costo Logístico Unitario (PEN) por Región", fontsize=12, fontweight="bold", pad=12)
    plt.xlabel("Región Geográfica", fontsize=10, fontweight="bold")
    plt.ylabel("Costo Logístico Unitario (PEN)", fontsize=10, fontweight="bold")
    plt.ylim(0, 12)
    plt.tight_layout()
    plt.savefig(f"{dir_charts}/fig5_costo_region_violin.png", dpi=220)
    plt.close()

    # Figura 6: Heatmap Región x Canal
    pivot_hm = df_clean.pivot_table(
        values="Venta_Total", index="Region", columns="Canal_Distribucion", aggfunc="mean"
    ).loc[order_reg, ["Tradicional", "Moderno", "B2B"]]
    plt.figure(figsize=(7.5, 4.3))
    sns.heatmap(pivot_hm, annot=True, fmt=",.0f", cmap="YlGnBu", cbar_kws={"label": "Venta Promedio (PEN)"}, linewidths=0.8)
    plt.title("Figura 6. Ticket Promedio de Venta (PEN) según Región y Canal", fontsize=12, fontweight="bold", pad=12)
    plt.xlabel("Canal de Distribución", fontsize=10, fontweight="bold")
    plt.ylabel("Región Geográfica", fontsize=10, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{dir_charts}/fig6_heatmap_region_canal.png", dpi=220)
    plt.close()


def exportar_datos_panel(df_clean, metricas, ruta="dashboard/datos_panel.json"):
    """Agrega la base limpia por mes, canal y región para alimentar el panel interactivo."""
    import json
    d = df_clean.copy()
    d["Mes"] = pd.to_datetime(d["Fecha_Venta"]).dt.to_period("M").astype(str)
    d["CostoTotal"] = d["Costo_Logistico"] * d["Cantidad_Vendida"]
    d["ConDesc"] = (d["Descuento_Pct"] > 0).astype(int)
    g = d.groupby(["Mes", "Canal_Distribucion", "Region"]).agg(
        n=("ID_Transaccion", "count"), venta=("Venta_Total", "sum"),
        cant=("Cantidad_Vendida", "sum"), costo=("CostoTotal", "sum"), desc=("ConDesc", "sum"),
    ).reset_index()
    filas = [[r.Mes, r.Canal_Distribucion, r.Region, int(r.n), round(r.venta), int(r.cant), round(r.costo), int(r.desc)]
             for r in g.itertuples()]
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump({"cols": ["mes", "canal", "region", "n", "venta", "cant", "costo", "desc"],
                   "filas": filas, "calidad": metricas}, f, ensure_ascii=False, separators=(",", ":"))


def _semaforo(valor, verde, ambar):
    """verde/ambar son funciones booleanas; devuelve color y etiqueta."""
    if verde(valor):
        return "#2CA02C", "VERDE"
    if ambar(valor):
        return "#F0AD4E", "ÁMBAR"
    return "#D9534F", "ROJO"


def generar_panel_estatico(df_clean, metricas, dir_charts="charts"):
    """Figuras 7 y 8: vistas del panel de control (resumen comercial y Data Health)."""
    os.makedirs(dir_charts, exist_ok=True)
    d = df_clean.copy()
    d["Mes"] = pd.to_datetime(d["Fecha_Venta"]).dt.to_period("M").astype(str)
    vg = d["Venta_Total"].sum()
    clr = (d["Costo_Logistico"] * d["Cantidad_Vendida"]).sum() / vg * 100
    vpt, tpv = d["Cantidad_Vendida"].mean(), d["Venta_Total"].mean()
    tpd = (d["Descuento_Pct"] > 0).mean() * 100
    trad = d.loc[d["Canal_Distribucion"] == "Tradicional", "Venta_Total"].sum() / vg * 100
    kpis = [
        ("CLR", f"{clr:.2f}%", _semaforo(clr, lambda x: x < 8, lambda x: x <= 12)),
        ("VPT", f"{vpt:.1f} u.", _semaforo(vpt, lambda x: x > 150, lambda x: x >= 100)),
        ("TPV", f"S/ {tpv:,.0f}", _semaforo(tpv, lambda x: x > 3200, lambda x: x >= 2500)),
        ("TPD", f"{tpd:.2f}%", _semaforo(tpd, lambda x: 15 <= x <= 28, lambda x: 28 < x <= 35)),
        ("Part. Tradicional", f"{trad:.2f}%", _semaforo(trad, lambda x: x >= 68, lambda x: x >= 60)),
    ]
    order_reg = ["Lima", "Sur", "Norte", "Centro", "Oriente"]
    azul, claro, naranja = "#1B365D", "#2E6B9E", "#E07A5F"

    # ---- Página 1 ----
    fig = plt.figure(figsize=(12, 8.2))
    gs = fig.add_gridspec(3, 2, height_ratios=[0.55, 1, 1], hspace=0.55, wspace=0.28)
    fig.suptitle("Figura 7. Panel de control, página 1: resumen comercial y logístico\n"
                 "[Periodo: dic 2025 - nov 2026 | Canal: todos | Región: nacional]",
                 fontsize=12, fontweight="bold", color=azul)
    ax = fig.add_subplot(gs[0, :]); ax.axis("off")
    for i, (nombre, valor, (color, etiqueta)) in enumerate(kpis):
        x0 = i / 5 + 0.008
        ax.add_patch(plt.Rectangle((x0, 0.05), 0.18, 0.9, transform=ax.transAxes, fc="#F1F4F9", ec=color, lw=2.5))
        ax.text(x0 + 0.09, 0.75, nombre, ha="center", transform=ax.transAxes, fontsize=9, color="#3D405B")
        ax.text(x0 + 0.09, 0.40, valor, ha="center", transform=ax.transAxes, fontsize=14, fontweight="bold", color=azul)
        ax.text(x0 + 0.09, 0.12, etiqueta, ha="center", transform=ax.transAxes, fontsize=8, fontweight="bold", color=color)

    ax = fig.add_subplot(gs[1, 0])
    m = d.groupby("Mes")["Venta_Total"].sum() / 1e6
    ax.plot(m.index, m.values, marker="o", color=azul); ax.set_ylim(0, m.max() * 1.15)
    ax.set_title("Venta total mensual (millones de S/)", fontsize=10); ax.set_ylabel("Millones de S/")
    ax.tick_params(axis="x", rotation=45, labelsize=8)

    ax = fig.add_subplot(gs[1, 1])
    c = d.groupby("Canal_Distribucion")["Venta_Total"].sum().reindex(["Tradicional", "Moderno", "B2B"]) / vg * 100
    ax.bar(c.index, c.values, color=[azul, claro, naranja])
    for i, v in enumerate(c.values): ax.text(i, v + 1, f"{v:.1f}%", ha="center", fontsize=9)
    ax.set_title("Participación en la venta por canal (%)", fontsize=10); ax.set_ylabel("% de la venta total"); ax.set_ylim(0, 80)

    ax = fig.add_subplot(gs[2, 0])
    u = d.pivot_table(index="Region", columns="Categoria", values="Cantidad_Vendida", aggfunc="sum").loc[order_reg] / 1e6
    u.plot(kind="bar", stacked=True, ax=ax, color=[azul, "#81B29A", claro], rot=0)
    ax.set_title("Unidades vendidas por región y categoría (millones)", fontsize=10)
    ax.set_xlabel("Región"); ax.set_ylabel("Millones de unidades"); ax.legend(fontsize=7)

    ax = fig.add_subplot(gs[2, 1])
    r = d.groupby("Region").apply(lambda x: (x["Costo_Logistico"] * x["Cantidad_Vendida"]).sum() / x["Venta_Total"].sum() * 100).loc[order_reg]
    cols = ["#2CA02C" if v < 8 else "#F0AD4E" if v <= 12 else "#D9534F" for v in r.values]
    ax.bar(r.index, r.values, color=cols)
    for i, v in enumerate(r.values): ax.text(i, v + 0.4, f"{v:.1f}%", ha="center", fontsize=9)
    ax.axhline(8, color="#2CA02C", ls="--", lw=1); ax.axhline(12, color="#D9534F", ls="--", lw=1)
    ax.set_title("Costo logístico relativo por región (%)", fontsize=10); ax.set_xlabel("Región"); ax.set_ylabel("% sobre la venta")
    fig.savefig(f"{dir_charts}/fig7_panel_pagina1.png", dpi=200, bbox_inches="tight"); plt.close(fig)

    # ---- Página 2: Data Health ----
    fig, axs = plt.subplots(1, 3, figsize=(12, 4.2))
    fig.suptitle("Figura 8. Panel de control, página 2: salud de los datos (Data Health)", fontsize=12, fontweight="bold", color=azul)
    ax = axs[0]
    ax.bar(["Crudo", "Procesado"], [metricas["integridad_raw"], 100.0], color=[naranja, "#2CA02C"])
    for i, v in enumerate([metricas["integridad_raw"], 100.0]): ax.text(i, v + 1.5, f"{v:.2f}%", ha="center", fontsize=9)
    ax.set_ylim(0, 115); ax.set_ylabel("% de registros sin problemas"); ax.set_title("KPI 6: índice de integridad", fontsize=10)
    ax = axs[1]
    nul = metricas["nulos_por_columna"]
    ax.bar(list(nul.keys()), list(nul.values()), color=naranja, label="Antes")
    ax.bar(list(nul.keys()), [0] * len(nul), color="#2CA02C", label="Después")
    for i, v in enumerate(nul.values()): ax.text(i, v + 25, f"{v:,}", ha="center", fontsize=9)
    ax.set_ylim(0, max(nul.values()) * 1.2); ax.set_title("Valores nulos por variable", fontsize=10)
    ax.set_ylabel("Cantidad de nulos"); ax.tick_params(axis="x", labelsize=8, rotation=15); ax.legend(fontsize=8)
    ax = axs[2]
    pasos = ["Iniciales", "Sin duplicados", "Nulos imputados", "Outliers tratados"]
    vals = [metricas["filas"]] + [metricas["filas"] - metricas["duplicados"]] * 3
    ax.barh(pasos[::-1], vals[::-1], color=[claro, claro, claro, azul])
    for i, v in enumerate(vals[::-1]): ax.text(v + 800, i, f"{v:,}", va="center", fontsize=8)
    ax.set_xlim(0, metricas["filas"] * 1.25); ax.set_title("Registros en cada etapa del proceso", fontsize=10)
    ax.set_xlabel("Cantidad de registros")
    fig.tight_layout(); fig.savefig(f"{dir_charts}/fig8_panel_pagina2.png", dpi=200, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    df_crudo = generar_dataset_crudo()
    metricas = diagnosticar_calidad(df_crudo)
    df_limpio = limpiar_y_transformar(df_crudo)
    ejecutar_eda_y_kpis(df_limpio)
    generar_visualizaciones(df_limpio)
    generar_panel_estatico(df_limpio, metricas)
    exportar_datos_panel(df_limpio, metricas)
    print("\nPipeline completado exitosamente.")
