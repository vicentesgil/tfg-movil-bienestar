import os as _o2
from pathlib import Path as _P2
_RZ=_o2.path.dirname(_o2.path.dirname(_o2.path.abspath(__file__)))
_DATOS=_o2.path.join(_RZ,"bases_de_datos"); _RES=_o2.path.join(_RZ,"resultados")
_DATOS_P=_P2(_DATOS); _RES_P=_P2(_RES)
"""
================================================================================
TFG — Validación bayesiana jerárquica con PyMC
================================================================================
Espeja la metodología de Pérez et al. (2024, KBS) Sección 4: usa inferencia
bayesiana jerárquica para (i) demostrar la identificabilidad del efecto
inyectado en los datos sintéticos, y (ii) cuantificar la incertidumbre del
efecto observado en los datos reales del sujeto único.

Estrategia TSTR (Train-Synthetic-Test-Real):

    PASO 1 — Modelo jerárquico sobre los 25 sujetos sintéticos.
             Recuperamos el coeficiente poblacional mu_beta (efecto medio
             del uso del móvil sobre HRV / HR / EDA). Si los IC del 95%
             contienen el coeficiente teórico inyectado, el modelo es
             identificable y el pipeline funciona.

    PASO 2 — Modelo bayesiano sobre los 10 días del sujeto real.
             Reportamos beta con prior vago (objetivo) y con prior informado
             por el posterior sintético (uso del conocimiento de la cohorte
             virtual como regularización).

Salidas:
    posteriors_sinteticos.png    — densidades posteriores + ground truth
    forest_subject_betas.png     — forest plot de pendientes por sujeto
    comparacion_real_vs_synth.png — beta real (vago vs informado)
    resultados_bayesianos.csv    — tabla de estimaciones con IC95%
================================================================================
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pymc as pm
import arviz as az
import warnings
warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
DATA = _DATOS_P / "dataset_aumentado.xlsx"

# Tres biomarcadores objetivo y sus efectos inyectados (ground truth)
TARGETS = {
    "hrv_mean": {"alpha_true": -0.30, "label": "HRV (RMSSD)",  "unit": "ms"},
    "hr_mean":  {"alpha_true": +0.10, "label": "HR media",     "unit": "bpm"},
    "eda_mean": {"alpha_true": +0.008,"label": "EDA (SCL)",    "unit": "µS"},
}

# Sampling
N_DRAWS = 1500
N_TUNE = 1000
N_CHAINS = 2
SEED = 42

# Subsample sintéticos para no tardar 30 min (mantenemos diversidad de sujetos)
SUBSAMPLE_PER_SUBJECT = 80   # 25 sujetos × 80 = 2000 obs


# ======================================================================
# MODELO 1 — JERÁRQUICO SOBRE SINTÉTICOS
# ======================================================================
def modelo_jerarquico_sinteticos(synth, target, rng):
    print(f"\n  >> Modelo jerárquico sobre sintéticos — target: {target}")
    sub = synth[["subject_id", "phone_use_min", target]].dropna()

    # Subsample por sujeto para acelerar
    sub = sub.groupby("subject_id").apply(
        lambda d: d.sample(min(len(d), SUBSAMPLE_PER_SUBJECT), random_state=SEED)
    ).reset_index(drop=True)

    subj_codes, subj_names = pd.factorize(sub["subject_id"])
    n_subjects = len(subj_names)
    x = sub["phone_use_min"].values
    y = sub[target].values

    with pm.Model() as model:
        # Hiperpriors poblacionales (lo que queremos recuperar)
        mu_alpha = pm.Normal("mu_alpha", mu=y.mean(), sigma=30)
        sigma_alpha = pm.HalfNormal("sigma_alpha", sigma=20)
        mu_beta  = pm.Normal("mu_beta", mu=0, sigma=1)      # ← efecto medio
        sigma_beta = pm.HalfNormal("sigma_beta", sigma=0.5)

        # Parametrización non-centered (mejor sampling)
        alpha_z = pm.Normal("alpha_z", mu=0, sigma=1, shape=n_subjects)
        beta_z  = pm.Normal("beta_z",  mu=0, sigma=1, shape=n_subjects)
        alpha = pm.Deterministic("alpha", mu_alpha + sigma_alpha * alpha_z)
        beta  = pm.Deterministic("beta",  mu_beta  + sigma_beta  * beta_z)

        # Ruido
        sigma_y = pm.HalfNormal("sigma_y", sigma=y.std())

        # Predicción
        mu = alpha[subj_codes] + beta[subj_codes] * x
        pm.Normal("y_obs", mu=mu, sigma=sigma_y, observed=y)

        idata = pm.sample(N_DRAWS, tune=N_TUNE, chains=N_CHAINS,
                          random_seed=SEED, progressbar=False,
                          target_accept=0.9, return_inferencedata=True)
    return idata, subj_names, sub


# ======================================================================
# MODELO 2 — BAYESIANO SOBRE DATOS REALES
# ======================================================================
def modelo_real(real, target, beta_prior_mu=0.0, beta_prior_sigma=1.0, label=""):
    print(f"  >> Modelo bayesiano sobre reales — target: {target} | prior {label}")
    sub = real[["phone_use_min", target]].dropna()
    x = sub["phone_use_min"].values
    y = sub[target].values

    with pm.Model() as model:
        alpha = pm.Normal("alpha", mu=y.mean(), sigma=30)
        beta  = pm.Normal("beta",  mu=beta_prior_mu, sigma=beta_prior_sigma)
        sigma_y = pm.HalfNormal("sigma_y", sigma=y.std())
        mu = alpha + beta * x
        pm.Normal("y_obs", mu=mu, sigma=sigma_y, observed=y)
        idata = pm.sample(N_DRAWS, tune=N_TUNE, chains=N_CHAINS,
                          random_seed=SEED, progressbar=False,
                          target_accept=0.9, return_inferencedata=True)
    return idata


# ======================================================================
# VISUALIZACIONES
# ======================================================================
def plot_posteriors_sinteticos(results_synth):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, (target, payload) in zip(axes, results_synth.items()):
        idata, _, _ = payload["idata"], payload["subj_names"], payload["sub"]
        post = idata.posterior["mu_beta"].values.flatten()
        truth = TARGETS[target]["alpha_true"]
        ax.hist(post, bins=50, density=True, color="#1f77b4", alpha=0.7)
        ax.axvline(truth, color="red", linestyle="--", linewidth=2,
                   label=f"Inyectado = {truth:+.3f}")
        ax.axvline(post.mean(), color="black", linestyle="-", linewidth=1,
                   label=f"Posterior mean = {post.mean():+.4f}")
        ci_lo, ci_hi = np.percentile(post, [2.5, 97.5])
        ax.axvspan(ci_lo, ci_hi, alpha=0.15, color="#1f77b4",
                   label=f"IC 95% = [{ci_lo:+.3f}, {ci_hi:+.3f}]")
        ax.set_title(f"{TARGETS[target]['label']}\nposterior de μ_β (efecto poblacional)",
                     fontsize=11, fontweight="bold")
        ax.set_xlabel(f"β (Δ{TARGETS[target]['unit']} por min de móvil)")
        ax.set_ylabel("densidad")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.suptitle("Identificabilidad del modelo — posterior de μ_β en datos sintéticos",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    out = _RES_P / "posteriors_sinteticos.png"
    plt.savefig(out, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"     -> {out.name}")


def plot_forest_subject_betas(results_synth):
    fig, axes = plt.subplots(1, 3, figsize=(15, 7))
    for ax, (target, payload) in zip(axes, results_synth.items()):
        idata = payload["idata"]
        subj_names = payload["subj_names"]
        betas = idata.posterior["beta"].values
        n_s = betas.shape[-1]
        means = betas.mean(axis=(0,1))
        los   = np.percentile(betas, 2.5, axis=(0,1))
        his   = np.percentile(betas, 97.5, axis=(0,1))
        order = np.argsort(means)
        y_pos = np.arange(n_s)
        ax.errorbar(means[order], y_pos,
                    xerr=[means[order]-los[order], his[order]-means[order]],
                    fmt="o", color="#1f77b4", markersize=4, capsize=2,
                    elinewidth=1)
        truth = TARGETS[target]["alpha_true"]
        ax.axvline(truth, color="red", linestyle="--",
                   label=f"valor inyectado = {truth:+.3f}")
        ax.axvline(0, color="gray", linestyle=":", alpha=0.5)
        ax.set_yticks(y_pos)
        ax.set_yticklabels([subj_names[i] for i in order], fontsize=7)
        ax.set_title(f"{TARGETS[target]['label']} — β por sujeto sintético",
                     fontsize=11, fontweight="bold")
        ax.set_xlabel("β (efecto del móvil)")
        ax.legend(fontsize=8, loc="lower right")
        ax.grid(alpha=0.3, axis="x")
    plt.tight_layout()
    out = _RES_P / "forest_subject_betas.png"
    plt.savefig(out, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"     -> {out.name}")


def plot_real_vs_synth(results_synth, results_real_vague, results_real_informed):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, target in zip(axes, TARGETS.keys()):
        post_s = results_synth[target]["idata"].posterior["mu_beta"].values.flatten()
        post_v = results_real_vague[target].posterior["beta"].values.flatten()
        post_i = results_real_informed[target].posterior["beta"].values.flatten()
        truth = TARGETS[target]["alpha_true"]

        ax.hist(post_s, bins=40, density=True, alpha=0.5,
                color="#d62728", label=f"Sintéticos (jerárquico)")
        ax.hist(post_v, bins=40, density=True, alpha=0.5,
                color="#2ca02c", label=f"Reales — prior vago")
        ax.hist(post_i, bins=40, density=True, alpha=0.5,
                color="#1f77b4", label=f"Reales — prior informado")
        ax.axvline(truth, color="red", linestyle="--", linewidth=1.5,
                   label=f"inyectado = {truth:+.3f}")
        ax.axvline(0, color="gray", linestyle=":", alpha=0.5)
        ax.set_title(f"{TARGETS[target]['label']}",
                     fontsize=11, fontweight="bold")
        ax.set_xlabel(f"β (Δ{TARGETS[target]['unit']} por min de móvil)")
        ax.set_ylabel("densidad")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
    fig.suptitle("Comparación de posteriores — sintéticos vs reales",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    out = _RES_P / "comparacion_real_vs_synth.png"
    plt.savefig(out, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"     -> {out.name}")


# ======================================================================
# RESUMEN TABULAR
# ======================================================================
def resumen_tabular(results_synth, results_real_vague, results_real_informed):
    rows = []
    for target in TARGETS.keys():
        truth = TARGETS[target]["alpha_true"]
        # Sintético
        post_s = results_synth[target]["idata"].posterior["mu_beta"].values.flatten()
        # Real vago
        post_v = results_real_vague[target].posterior["beta"].values.flatten()
        # Real informado
        post_i = results_real_informed[target].posterior["beta"].values.flatten()

        rows.append({
            "biomarcador": TARGETS[target]["label"],
            "unidad": TARGETS[target]["unit"],
            "valor_inyectado_teórico": truth,
            # Sintéticos
            "synth_mu_beta_mean": float(post_s.mean()),
            "synth_IC95_low": float(np.percentile(post_s, 2.5)),
            "synth_IC95_high": float(np.percentile(post_s, 97.5)),
            "synth_recupera_signo": np.sign(post_s.mean()) == np.sign(truth),
            "synth_IC_contiene_truth": (np.percentile(post_s, 2.5) <= truth <= np.percentile(post_s, 97.5)),
            # Reales con prior vago
            "real_vago_beta_mean": float(post_v.mean()),
            "real_vago_IC95_low": float(np.percentile(post_v, 2.5)),
            "real_vago_IC95_high": float(np.percentile(post_v, 97.5)),
            "real_vago_prob_signo_correcto": float((np.sign(post_v) == np.sign(truth)).mean()),
            # Reales con prior informado
            "real_inf_beta_mean": float(post_i.mean()),
            "real_inf_IC95_low": float(np.percentile(post_i, 2.5)),
            "real_inf_IC95_high": float(np.percentile(post_i, 97.5)),
            "real_inf_prob_signo_correcto": float((np.sign(post_i) == np.sign(truth)).mean()),
        })
    df = pd.DataFrame(rows)
    out = _RES_P / "resultados_bayesianos.csv"
    df.to_csv(out, index=False)
    print(f"\n  Tabla resumen -> {out.name}")
    return df


# ======================================================================
# MAIN
# ======================================================================
def main():
    print("=" * 70)
    print("  MODELO BAYESIANO JERÁRQUICO — TSTR (Train Synthetic, Test Real)")
    print("=" * 70)

    print("\n[1/4] Cargando datasets...")
    real  = pd.read_excel(DATA, sheet_name="01_real")
    synth = pd.read_excel(DATA, sheet_name="03_sintetico")
    print(f"      real: {len(real)} filas  |  synth: {len(synth)} filas")

    rng = np.random.default_rng(SEED)

    # ---------- PASO 1: jerárquico sobre sintéticos ----------
    print("\n[2/4] Ajustando modelos jerárquicos sobre los sintéticos...")
    results_synth = {}
    for target in TARGETS.keys():
        idata, subj_names, sub = modelo_jerarquico_sinteticos(synth, target, rng)
        results_synth[target] = {"idata": idata, "subj_names": subj_names, "sub": sub}

    # ---------- PASO 2: bayesiano sobre reales (prior vago) ----------
    print("\n[3/4] Ajustando modelos sobre los reales (prior vago)...")
    results_real_vague = {}
    for target in TARGETS.keys():
        results_real_vague[target] = modelo_real(real, target,
            beta_prior_mu=0.0, beta_prior_sigma=1.0, label="vago N(0,1)")

    # ---------- PASO 2.5: bayesiano sobre reales (prior informado del sintético) ----------
    print("\n     Ajustando modelos sobre los reales (prior informado)...")
    results_real_informed = {}
    for target in TARGETS.keys():
        post_s = results_synth[target]["idata"].posterior["mu_beta"].values.flatten()
        results_real_informed[target] = modelo_real(real, target,
            beta_prior_mu=float(post_s.mean()),
            beta_prior_sigma=float(post_s.std() * 2),  # x2 para mantenerlo regularizador
            label=f"informado N({post_s.mean():.3f}, {post_s.std()*2:.3f})")

    # ---------- PASO 3: visualizaciones ----------
    print("\n[4/4] Generando visualizaciones...")
    plot_posteriors_sinteticos(results_synth)
    plot_forest_subject_betas(results_synth)
    plot_real_vs_synth(results_synth, results_real_vague, results_real_informed)

    # ---------- PASO 4: tabla resumen ----------
    df = resumen_tabular(results_synth, results_real_vague, results_real_informed)
    print("\n  Resumen:")
    cols = ["biomarcador","valor_inyectado_teórico","synth_mu_beta_mean",
            "synth_IC95_low","synth_IC95_high","synth_IC_contiene_truth",
            "real_vago_beta_mean","real_vago_IC95_low","real_vago_IC95_high",
            "real_vago_prob_signo_correcto"]
    print(df[cols].round(4).to_string(index=False))

    print("\n" + "=" * 70)
    print("  DONE")
    print("=" * 70)


if __name__ == "__main__":
    main()
