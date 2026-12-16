import os as _o2
from pathlib import Path as _P2
_RZ=_o2.path.dirname(_o2.path.dirname(_o2.path.abspath(__file__)))
_DATOS=_o2.path.join(_RZ,"bases_de_datos"); _RES=_o2.path.join(_RZ,"resultados")
_DATOS_P=_P2(_DATOS); _RES_P=_P2(_RES)
"""Funciones comunes para los analisis del TFG."""
import pandas as pd
import numpy as np

# Reglas del indice de bienestar (ingenieria inversa de los 11 dias reales,
# reproducen score_pct al 100%)
UMBRALES = {
    "hr_ok":    ("hr_mean",        "<=", 95.0),
    "hrv_ok":   ("hrv_rmssd_mean", ">=", 40.0),
    "resp_ok":  ("resp_mean",      "<=", 18.0),
    "sleep_ok": ("sleep_minutes",  ">=", 450.0),
    "mvpa_ok":  ("MVPA_min",       ">=", 30.0),
    "steps_ok": ("steps_total",    ">=", 5000.0),
}

def _aplica(serie, op, thr):
    return serie <= thr if op == "<=" else serie >= thr

def calcula_bienestar(df):
    df = df.copy()
    flags = []
    for flag, (col, op, thr) in UMBRALES.items():
        df[flag] = _aplica(df[col], op, thr).astype(int)
        flags.append(flag)
    df["score_pct"] = df[flags].mean(axis=1) * 100.0
    df["categoria"] = pd.cut(df["score_pct"], bins=[-0.1, 50, 80, 100.1],
                             labels=["bajo", "medio", "alto"])
    return df

RUTA = _o2.path.join(_DATOS,"dataset_aumentado.xlsx")

def carga_horario(hojas=("01_real", "02_mbb", "03_sintetico")):
    xl = pd.ExcelFile(RUTA)
    return pd.concat([xl.parse(h) for h in hojas], ignore_index=True)

def agrega_diario(df_h):
    g = df_h.groupby(["subject_id", "date", "data_source"], observed=True)
    diario = g.agg(
        hr_mean=("hr_mean", "mean"),
        hrv_rmssd_mean=("hrv_mean", "mean"),
        eda_mean=("eda_mean", "mean"),
        temp_mean=("temp_mean", "mean"),
        resp_mean=("resp_mean", "mean"),
        met_mean=("met_mean", "mean"),
        steps_total=("steps_sum", "sum"),
        sleep_minutes=("sleep_min", "sum"),
        MVPA_min=("mvpa_min", "sum"),
        sedentary_min=("sedentary_min", "sum"),
        phone_min_total=("phone_use_min", "sum"),
        is_weekend=("is_weekend", "max"),
        horas_cubiertas=("hr_mean", lambda s: s.notna().sum()),
    ).reset_index()
    diario = diario[diario["horas_cubiertas"] >= 6].reset_index(drop=True)
    return diario

# Indice de bienestar DIURNO (5 componentes, sin sueno) para la base aumentada,
# que es de horas de vigilia -> el sueno no es recuperable.
UMBRALES_DIURNO = {k:v for k,v in UMBRALES.items() if k != "sleep_ok"}

def calcula_bienestar_diurno(df):
    df = df.copy()
    flags = []
    for flag, (col, op, thr) in UMBRALES_DIURNO.items():
        df[flag] = _aplica(df[col], op, thr).astype(int)
        flags.append(flag)
    df["score_pct"] = df[flags].mean(axis=1) * 100.0
    df["categoria"] = pd.cut(df["score_pct"], bins=[-0.1, 50, 79, 100.1],
                             labels=["bajo", "medio", "alto"])
    return df
