import os as _o2
from pathlib import Path as _P2
_RZ=_o2.path.dirname(_o2.path.dirname(_o2.path.abspath(__file__)))
_DATOS=_o2.path.join(_RZ,"bases_de_datos"); _RES=_o2.path.join(_RZ,"resultados")
_DATOS_P=_P2(_DATOS); _RES_P=_P2(_RES)
"""
================================================================================
TFG — Aumentación de la base de datos (Capa 1 + Capa 2)
================================================================================
Pipeline en dos capas siguiendo la taxonomía de Pérez et al. (2024,
Knowledge-Based Systems):

    CAPA 1 — Síntesis a partir de datos reales (Familia 1 del paper)
        Stationary Block Bootstrap (Politis & Romano 1994) + jittering
        multivariante calibrado a la covarianza intra-estrato del sujeto.

    CAPA 2 — Síntesis híbrida con Red Bayesiana Gaussiana (Familia 3)
        DAG estructural con la hipótesis inyectada explícitamente
        (phone_use -> activación simpática -> ΔHR, ΔHRV, ΔEDA).
        Muestreo de sujetos virtuales con baselines variables.
        Coeficientes de literatura (Shaffer & Ginsberg 2017,
        Boucsein 2012, AHA).

Entrada:
    merged_hourly_awake.csv   (171 horas de vigilia, 1 sujeto real)

Salida:
    dataset_aumentado.xlsx    (7 hojas: real / mbb / sintetico /
                               combinado / params / validacion / metadatos)
    validacion_aumentacion.png
    informe_aumentacion.csv
================================================================================
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

# ----------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------
SEED = 42
np.random.seed(SEED)

HERE = Path(__file__).resolve().parent
INPUT_CSV = _DATOS_P / "merged_hourly_awake.csv"
OUT_XLSX = _DATOS_P / "dataset_aumentado.xlsx"
OUT_VAL_PNG = _RES_P / "validacion_aumentacion.png"
OUT_INFO = _RES_P / "informe_aumentacion.csv"

BIOMARKERS = ["hr_mean", "hrv_mean", "eda_mean",
              "temp_mean", "resp_mean", "met_mean"]

# Capa 1 — MBB
N_REPLICAS_MBB = 30
MEAN_BLOCK_LEN = 6
JITTER_FRACTION = 0.15

# Capa 2 — Sujetos sintéticos
N_VIRTUAL_SUBJECTS = 25
DAYS_PER_SUBJECT = 14
VIGILIA_HOURS = list(range(7, 24))

# Priors (mean, std) — sujetos virtuales
PRIOR_BASELINE_HR = (85, 8)
PRIOR_BASELINE_HRV = (80, 25)
PRIOR_BASELINE_EDA = (0.3, 0.3)
PRIOR_BASELINE_TEMP = (30.0, 1.5)
PRIOR_BASELINE_RESP = (16, 2.5)
PRIOR_BASELINE_MET = (2.5, 0.5)
PRIOR_SIMPATH = (1.0, 0.3)

# Coeficientes hipótesis — efecto/minuto de móvil (literatura)
PRIOR_ALPHA_HR  = (+0.10, 0.05)
PRIOR_ALPHA_HRV = (-0.30, 0.10)
PRIOR_ALPHA_EDA = (+0.008, 0.003)
PRIOR_ALPHA_TEMP = (+0.005, 0.003)
PRIOR_ALPHA_RESP = (+0.02, 0.01)
PRIOR_ALPHA_MET = (-0.003, 0.002)


# ======================================================================
# CARGA
# ======================================================================
def cargar_real():
    df = pd.read_csv(INPUT_CSV, parse_dates=["date"])
    df["data_source"] = "real"
    df["subject_id"] = "S00_real"
    print(f"[REAL] Filas: {len(df)} | "
          f"HR_n={df['hr_mean'].notna().sum()} | "
          f"HRV_n={df['hrv_mean'].notna().sum()} | "
          f"EDA_n={df['eda_mean'].notna().sum()} | "
          f"Resp_n={df['resp_mean'].notna().sum()}")
    return df


def estadisticos_intra_estrato(df_real):
    estratos = {}
    for h in range(24):
        sub = df_real[df_real["hour"] == h]
        valid = sub[BIOMARKERS].dropna()
        if len(valid) >= 2:
            estratos[h] = {
                "n": len(valid),
                "mean": valid.mean().values,
                "std": valid.std().values,
                "cov": valid.cov().values,
            }
    return estratos


# ======================================================================
# CAPA 1 — STATIONARY BLOCK BOOTSTRAP + JITTERING
# ======================================================================
def stationary_bootstrap_indices(n, mean_block_len, n_target):
    """Politis & Romano (1994). Bloques de longitud geométrica."""
    p = 1.0 / mean_block_len
    indices = []
    i = np.random.randint(n)
    while len(indices) < n_target:
        indices.append(i % n)
        if np.random.random() < p:
            i = np.random.randint(n)
        else:
            i = (i + 1) % n
    return np.array(indices[:n_target])


def jitter_multivariante(values, hour_arr, estratos):
    """Ruido N(0, Σ_h) — preserva covarianza intra-hora."""
    out = values.copy().astype(float)
    for h in np.unique(hour_arr):
        if h not in estratos:
            continue
        mask = hour_arr == h
        cov = estratos[h]["cov"] * (JITTER_FRACTION ** 2)
        n_h = mask.sum()
        noise = np.random.multivariate_normal(
            mean=np.zeros(len(BIOMARKERS)), cov=cov, size=n_h)
        idx = np.where(mask)[0]
        out[idx] = out[idx] + noise
    return out


def aplicar_mbb(df_real, estratos):
    print(f"\n[MBB] {N_REPLICAS_MBB} réplicas | bloque medio {MEAN_BLOCK_LEN}h | "
          f"jitter {JITTER_FRACTION*100:.0f}%")
    n_real = len(df_real)
    frames = []
    for k in range(N_REPLICAS_MBB):
        idx = stationary_bootstrap_indices(n_real, MEAN_BLOCK_LEN, n_real)
        boot = df_real.iloc[idx].copy().reset_index(drop=True)
        boot[BIOMARKERS] = jitter_multivariante(
            boot[BIOMARKERS].values, boot["hour"].values, estratos)
        boot = clip_fisiologico(boot)
        boot["data_source"] = "mbb_aug"
        boot["subject_id"] = f"S00_mbb_{k:02d}"
        boot["date"] = pd.date_range("2027-01-01", periods=n_real, freq="h").date
        boot["replica_id"] = k
        frames.append(boot)
    out = pd.concat(frames, ignore_index=True)
    print(f"      Total filas MBB: {len(out)}")
    return out


def clip_fisiologico(df):
    df.loc[df["hr_mean"] < 35, "hr_mean"] = 35
    df.loc[df["hr_mean"] > 200, "hr_mean"] = 200
    df.loc[df["hrv_mean"] < 5, "hrv_mean"] = 5
    df.loc[df["hrv_mean"] > 250, "hrv_mean"] = 250
    df.loc[df["eda_mean"] < 0, "eda_mean"] = 0.001
    df.loc[df["eda_mean"] > 25, "eda_mean"] = 25
    df.loc[df["temp_mean"] < 20, "temp_mean"] = 20
    df.loc[df["temp_mean"] > 38, "temp_mean"] = 38
    df.loc[df["resp_mean"] < 8, "resp_mean"] = 8
    df.loc[df["resp_mean"] > 30, "resp_mean"] = 30
    df.loc[df["met_mean"] < 0.9, "met_mean"] = 0.9
    df.loc[df["met_mean"] > 8, "met_mean"] = 8
    return df


# ======================================================================
# CAPA 2 — RED BAYESIANA / MODELO CAUSAL ESTRUCTURAL
# ======================================================================
#
# DAG (la hipótesis vive en la ESTRUCTURA, no en los datos):
#
#  [Latentes sujeto]      [hora del día]      [is_weekend]
#       │                       │                   │
#       └── baselines/sens ──┐  └── circadian ──┐  └── bias finde
#                            ▼                  ▼
#                          phone_use_min ◄──────┘
#                            │
#                            ▼
#                    arousal_simpático (latente = phone × sens)
#                            │
#         ┌──────┬───────┬───┴───┬────────┬────────┐
#         ▼      ▼       ▼       ▼        ▼        ▼
#         HR↑   HRV↓   EDA↑   Temp↑    Resp↑    MET↓
# ======================================================================

def circadian_curve(hour, baseline, amplitude=1.0):
    return baseline + amplitude * np.cos(2 * np.pi * (hour - 15) / 24)


def sample_subject_params(rng):
    return {
        "baseline_HR":   rng.normal(*PRIOR_BASELINE_HR),
        "baseline_HRV":  max(20, rng.normal(*PRIOR_BASELINE_HRV)),
        "baseline_EDA":  max(0.05, rng.normal(*PRIOR_BASELINE_EDA)),
        "baseline_TEMP": rng.normal(*PRIOR_BASELINE_TEMP),
        "baseline_RESP": rng.normal(*PRIOR_BASELINE_RESP),
        "baseline_MET":  max(1.0, rng.normal(*PRIOR_BASELINE_MET)),
        "simpath_sens":  max(0.3, rng.normal(*PRIOR_SIMPATH)),
        "alpha_HR":      rng.normal(*PRIOR_ALPHA_HR),
        "alpha_HRV":     rng.normal(*PRIOR_ALPHA_HRV),
        "alpha_EDA":     rng.normal(*PRIOR_ALPHA_EDA),
        "alpha_TEMP":    rng.normal(*PRIOR_ALPHA_TEMP),
        "alpha_RESP":    rng.normal(*PRIOR_ALPHA_RESP),
        "alpha_MET":     rng.normal(*PRIOR_ALPHA_MET),
    }


def phone_use_dist(hour, is_weekend, rng):
    base = {7:5, 8:8, 9:15, 10:25, 11:30, 12:35, 13:25, 14:30,
            15:35, 16:40, 17:45, 18:35, 19:30, 20:50, 21:55, 22:45, 23:25}
    mean = base.get(hour, 20)
    if is_weekend:
        mean *= 1.2
    return float(np.clip(rng.normal(mean, 12), 0, 60))


def generar_sujeto_virtual(sid, rng):
    params = sample_subject_params(rng)
    rows = []
    start_date = pd.Timestamp("2027-02-01") + pd.Timedelta(days=sid * 30)
    for d in range(DAYS_PER_SUBJECT):
        date = start_date + pd.Timedelta(days=d)
        is_weekend = int(date.dayofweek >= 5)
        dow = date.day_name()[:3]
        for h in VIGILIA_HOURS:
            phone = phone_use_dist(h, is_weekend, rng)
            arousal = phone * params["simpath_sens"]

            hr = (circadian_curve(h, params["baseline_HR"], 8.0)
                  + params["alpha_HR"] * arousal
                  + rng.normal(0, 6.0))
            hrv = max(10, params["baseline_HRV"]
                      - circadian_curve(h, 0, 15)
                      + params["alpha_HRV"] * arousal
                      + rng.normal(0, 12.0))
            eda = max(0.001, params["baseline_EDA"]
                      * (1 + 0.5 * np.sin(2*np.pi*(h-6)/24))
                      + params["alpha_EDA"] * arousal
                      + rng.normal(0, 0.08))
            temp = (params["baseline_TEMP"]
                    + 0.8 * np.sin(2*np.pi*(h-16)/24)
                    + params["alpha_TEMP"] * arousal
                    + rng.normal(0, 0.5))
            resp = (params["baseline_RESP"]
                    + params["alpha_RESP"] * arousal
                    + rng.normal(0, 1.0))
            met = max(1.0, params["baseline_MET"]
                      + 0.4 * (h in [8,13,18])
                      + params["alpha_MET"] * arousal
                      + rng.normal(0, 0.4))

            steps = max(0, rng.normal(900 + 50*(h in [8,17,20]), 600))
            mvpa = max(0, min(60, rng.normal(18, 10)))
            sedentary = max(0, min(60, rng.normal(60 - mvpa - 10, 8)))

            rows.append({
                "date": date.date(), "hour": h,
                "timestamp": f"{date.date()} {h:02d}:00",
                "phone_use_min": phone, "is_weekend": is_weekend,
                "day_of_week": dow,
                "hr_mean": hr, "hrv_mean": hrv, "eda_mean": eda,
                "eda_auc": eda * 60, "temp_mean": temp, "resp_mean": resp,
                "steps_sum": steps, "sleep_min": 0,
                "mvpa_min": mvpa, "sedentary_min": sedentary,
                "met_mean": met, "n_minutes": 60, "tod": "day",
                "data_source": "synthetic",
                "subject_id": f"S{sid+1:02d}_synth",
                "replica_id": np.nan,
            })
    df = pd.DataFrame(rows)
    df = clip_fisiologico(df)
    df.attrs["params"] = params
    return df


def aplicar_capa2(rng):
    print(f"\n[BN] {N_VIRTUAL_SUBJECTS} sujetos × {DAYS_PER_SUBJECT} d × "
          f"{len(VIGILIA_HOURS)} h | DAG: phone_use → arousal → biomarcadores")
    cohorte, parametros = [], []
    for sid in range(N_VIRTUAL_SUBJECTS):
        df_s = generar_sujeto_virtual(sid, rng)
        cohorte.append(df_s)
        parametros.append({"subject_id": f"S{sid+1:02d}_synth",
                           **df_s.attrs["params"]})
    out = pd.concat(cohorte, ignore_index=True)
    params_df = pd.DataFrame(parametros)
    print(f"     Total filas sintéticas: {len(out)}")
    return out, params_df


# ======================================================================
# VALIDACIÓN
# ======================================================================
def validar_y_graficar(df_real, df_mbb, df_synth):
    print("\n[VAL] Validación visual + estadística...")
    fig = plt.figure(figsize=(16, 12))
    gs = fig.add_gridspec(3, 3, hspace=0.4, wspace=0.3)
    targets = ["hr_mean","hrv_mean","eda_mean",
               "temp_mean","resp_mean","met_mean"]
    for i, col in enumerate(targets):
        ax = fig.add_subplot(gs[i // 3, i % 3])
        for src, dfx, color in [("real",  df_real,  "#1f77b4"),
                                 ("mbb",   df_mbb,   "#2ca02c"),
                                 ("synth", df_synth, "#d62728")]:
            v = dfx[col].dropna()
            if len(v) > 0:
                ax.hist(v, bins=30, alpha=0.5, density=True,
                        label=f"{src} (n={len(v)})", color=color)
        ax.set_title(col, fontsize=11, fontweight="bold")
        ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # Circadiano HR
    ax = fig.add_subplot(gs[2, 0])
    for src, dfx, color in [("real",  df_real,  "#1f77b4"),
                             ("mbb",   df_mbb,   "#2ca02c"),
                             ("synth", df_synth, "#d62728")]:
        g = dfx.groupby("hour")["hr_mean"].mean()
        ax.plot(g.index, g.values, marker="o", label=src, color=color)
    ax.set_title("Circadiano — HR media/hora", fontsize=10, fontweight="bold")
    ax.set_xlabel("Hora"); ax.set_ylabel("HR (bpm)")
    ax.legend(); ax.grid(alpha=0.3)

    # phone vs HRV
    ax = fig.add_subplot(gs[2, 1])
    for src, dfx, color in [("real",  df_real,  "#1f77b4"),
                             ("synth", df_synth, "#d62728")]:
        sub = dfx[["phone_use_min","hrv_mean"]].dropna()
        ax.scatter(sub["phone_use_min"], sub["hrv_mean"],
                   alpha=0.3, s=10, label=src, color=color)
        if len(sub) > 5:
            z = np.polyfit(sub["phone_use_min"], sub["hrv_mean"], 1)
            xs = np.linspace(0, 60, 50)
            ax.plot(xs, z[0]*xs + z[1], color=color, linewidth=2)
    ax.set_title("Hipótesis — phone_use vs HRV", fontsize=10, fontweight="bold")
    ax.set_xlabel("Móvil (min/h)"); ax.set_ylabel("HRV (ms)")
    ax.legend(); ax.grid(alpha=0.3)

    # phone vs EDA
    ax = fig.add_subplot(gs[2, 2])
    for src, dfx, color in [("real",  df_real,  "#1f77b4"),
                             ("synth", df_synth, "#d62728")]:
        sub = dfx[["phone_use_min","eda_mean"]].dropna()
        ax.scatter(sub["phone_use_min"], sub["eda_mean"],
                   alpha=0.3, s=10, label=src, color=color)
        if len(sub) > 5:
            z = np.polyfit(sub["phone_use_min"], sub["eda_mean"], 1)
            xs = np.linspace(0, 60, 50)
            ax.plot(xs, z[0]*xs + z[1], color=color, linewidth=2)
    ax.set_title("Hipótesis — phone_use vs EDA", fontsize=10, fontweight="bold")
    ax.set_xlabel("Móvil (min/h)"); ax.set_ylabel("EDA (µS)")
    ax.legend(); ax.grid(alpha=0.3)

    fig.suptitle("Validación de la aumentación — Real vs MBB vs Sintético (BN)",
                 fontsize=14, fontweight="bold")
    plt.savefig(OUT_VAL_PNG, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"      Figura: {OUT_VAL_PNG.name}")

    # KS-tests + descriptivos
    rows = []
    for col in BIOMARKERS:
        rv = df_real[col].dropna().values
        mv = df_mbb[col].dropna().values
        sv = df_synth[col].dropna().values
        ks_mbb = stats.ks_2samp(rv, mv) if len(rv) > 5 and len(mv) > 5 else (np.nan, np.nan)
        ks_syn = stats.ks_2samp(rv, sv) if len(rv) > 5 and len(sv) > 5 else (np.nan, np.nan)
        rows.append({
            "variable": col,
            "real_mean": np.mean(rv) if len(rv) else np.nan,
            "real_std": np.std(rv) if len(rv) else np.nan,
            "real_n": len(rv),
            "mbb_mean": np.mean(mv) if len(mv) else np.nan,
            "mbb_std": np.std(mv) if len(mv) else np.nan,
            "mbb_n": len(mv),
            "synth_mean": np.mean(sv) if len(sv) else np.nan,
            "synth_std": np.std(sv) if len(sv) else np.nan,
            "synth_n": len(sv),
            "KS_real_vs_mbb_stat": ks_mbb[0],
            "KS_real_vs_mbb_p": ks_mbb[1],
            "KS_real_vs_synth_stat": ks_syn[0],
            "KS_real_vs_synth_p": ks_syn[1],
        })
    info = pd.DataFrame(rows)
    info.to_csv(OUT_INFO, index=False)
    print(f"      Métricas: {OUT_INFO.name}")
    return info


# ======================================================================
# MAIN
# ======================================================================
def main():
    print("=" * 70)
    print("  AUMENTACIÓN DE DATOS TFG — Capa 1 (MBB) + Capa 2 (BN)")
    print("=" * 70)

    df_real = cargar_real()
    estratos = estadisticos_intra_estrato(df_real)
    df_mbb = aplicar_mbb(df_real, estratos)
    rng = np.random.default_rng(SEED + 1)
    df_synth, params_df = aplicar_capa2(rng)

    common_cols = ["date","hour","timestamp","phone_use_min","is_weekend",
                   "day_of_week","hr_mean","hrv_mean","eda_mean","eda_auc",
                   "temp_mean","resp_mean","steps_sum","sleep_min","mvpa_min",
                   "sedentary_min","met_mean","n_minutes","tod",
                   "data_source","subject_id"]
    df_real_o = df_real.reindex(columns=common_cols)
    df_mbb_o  = df_mbb.reindex(columns=common_cols)
    df_synth_o = df_synth.reindex(columns=common_cols)
    df_combined = pd.concat([df_real_o, df_mbb_o, df_synth_o], ignore_index=True)

    info = validar_y_graficar(df_real, df_mbb, df_synth)

    print(f"\n[OUT] Escribiendo Excel: {OUT_XLSX.name}")
    metadatos = pd.DataFrame([
        ["seed", SEED],
        ["n_real", len(df_real)],
        ["n_mbb", len(df_mbb)],
        ["n_synthetic", len(df_synth)],
        ["n_total", len(df_combined)],
        ["mean_block_length_hours", MEAN_BLOCK_LEN],
        ["jitter_fraction", JITTER_FRACTION],
        ["n_replicas_mbb", N_REPLICAS_MBB],
        ["n_virtual_subjects", N_VIRTUAL_SUBJECTS],
        ["days_per_subject", DAYS_PER_SUBJECT],
        ["framework", "Perez et al. 2024 KBS - Familia 1 + Familia 3"],
        ["capa1_method", "Stationary Block Bootstrap (Politis & Romano 1994) + multivariate jitter"],
        ["capa2_method", "Linear Gaussian Bayesian Network with structural causal model"],
        ["hypothesis_in_DAG", "phone_use -> simpath_arousal -> (HR+, HRV-, EDA+, RESP+, MET-)"],
        ["priors_source", "AHA (HR), Shaffer & Ginsberg 2017 (HRV), Boucsein 2012 (EDA)"],
    ], columns=["parametro", "valor"])

    with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as w:
        df_real_o.to_excel(w, sheet_name="01_real", index=False)
        df_mbb_o.to_excel(w, sheet_name="02_mbb", index=False)
        df_synth_o.to_excel(w, sheet_name="03_sintetico", index=False)
        df_combined.to_excel(w, sheet_name="04_combinado", index=False)
        params_df.to_excel(w, sheet_name="05_params_sujetos", index=False)
        info.to_excel(w, sheet_name="06_validacion", index=False)
        metadatos.to_excel(w, sheet_name="07_metadatos", index=False)

    print("\n" + "=" * 70)
    print("  RESUMEN FINAL")
    print("=" * 70)
    print(f"  Real           : {len(df_real):>6} filas")
    print(f"  MBB augmented  : {len(df_mbb):>6} filas")
    print(f"  Sintético (BN) : {len(df_synth):>6} filas")
    print(f"  TOTAL combinado: {len(df_combined):>6} filas")
    print(f"\n  Excel : {OUT_XLSX}")
    print(f"  Fig   : {OUT_VAL_PNG}")
    print(f"  CSV   : {OUT_INFO}")


if __name__ == "__main__":
    main()
