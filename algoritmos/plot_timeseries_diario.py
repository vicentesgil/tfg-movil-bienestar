import os as _o2
from pathlib import Path as _P2
_RZ=_o2.path.dirname(_o2.path.dirname(_o2.path.abspath(__file__)))
_DATOS=_o2.path.join(_RZ,"bases_de_datos"); _RES=_o2.path.join(_RZ,"resultados")
_DATOS_P=_P2(_DATOS); _RES_P=_P2(_RES)

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import MultipleLocator

# CONFIG
BASE = Path(__file__).resolve().parent

WEARABLE_DIR = _DATOS_P / "wearable_data"
PHONE_HOURLY = _DATOS_P / "phone_hourly.csv"
OUT_DIR = _RES_P / "diario"
OUT_DIR.mkdir(exist_ok=True, parents=True)

try:
    ROOT = next(WEARABLE_DIR.rglob("participant_data"))
except StopIteration:
    raise FileNotFoundError(
        f"No se ha encontrado ninguna carpeta 'participant_data' dentro de {WEARABLE_DIR}"
    )



# Mapeos para señales categóricas
def cat_activity_class(x):
    mapping = {"still": 0, "generic": 1, "walking": 2, "biking": 3, "running": 4}
    return mapping.get(x, np.nan)

def cat_activity_intensity(x):
    mapping = {"sedentary": 0, "LPA": 1, "MPA": 2, "VPA": 3}
    return mapping.get(x, np.nan)

def cat_body_position(x):
    mapping = {"supine": 0, "prone": 1, "left": 2, "right": 3,
               "standing": 4, "upright": 4, "sitting": 4}
    return mapping.get(x, np.nan)


SIGNALS = [
    ("pulse-rate",              "pulse_rate_bpm",               "Pulse rate",            "bpm",        None,                 "#d62728"),
    ("prv",                     "prv_rmssd_ms",                 "HRV (PRV-RMSSD)",       "ms",         None,                 "#9467bd"),
    ("respiratory-rate",        "respiratory_rate_brpm",        "Respiratory rate",      "brpm",       None,                 "#17becf"),
    ("eda",                     "eda_scl_usiemens",             "EDA (SCL)",             "µS",         None,                 "#ff7f0e"),
    ("temperature",             "temperature_celsius",          "Skin temperature",      "°C",         None,                 "#e377c2"),
    ("accelerometers-std",      "accelerometers_std_g",         "Accel std",             "g",          None,                 "#1f77b4"),
    ("actigraphy-counts",       "vector_magnitude",             "Actigraphy magnitude",  "counts",     None,                 "#2ca02c"),
    ("activity-counts",         "activity_counts",              "Activity counts",       "counts",     None,                 "#8c564b"),
    ("met",                     "met",                          "MET",                   "MET",        None,                 "#bcbd22"),
    ("step-counts",             "step_counts",                  "Steps",                 "steps/min",  None,                 "#7f7f7f"),
    ("activity-classification", "activity_class",               "Activity class",        "0=still…4=run", cat_activity_class,    "#1f77b4"),
    ("activity-intensity",      "activity_intensity",           "Activity intensity",    "0=sed…3=VPA", cat_activity_intensity, "#ff7f0e"),
    ("body-position",           "body_position_left",           "Body position",         "0=sup…4=upright", cat_body_position, "#2ca02c"),
    ("sleep-detection",         "sleep_detection_stage",        "Sleep stage",           "code",       None,                 "#9467bd"),
    ("wearing-detection",       "wearing_detection_percentage", "Wearing %",             "%",          None,                 "#8c564b"),
    ("acticounts",              "acticounts_x_axis",            "Acticounts X axis",     "counts",     None,                 "#17becf"),
]



# CARGA POR DÍA
def load_day_signal(day_str, suffix, value_col, transform=None):
    """Carga la serie minuto-a-minuto de una señal en un día concreto."""
    day_dir = ROOT / day_str
    participant_dirs = [d for d in day_dir.iterdir() if d.is_dir()] if day_dir.exists() else []
    if not participant_dirs:
        return pd.DataFrame(columns=["timestamp", "value"])
    path = participant_dirs[0] / "digital_biomarkers" / "aggregated_per_minute"
    files = list(path.glob(f"*_{day_str}_{suffix}.csv"))
    if not files:
        return pd.DataFrame(columns=["timestamp", "value"])
    df = pd.read_csv(files[0])
    df["timestamp"] = pd.to_datetime(df["timestamp_iso"], utc=True).dt.tz_convert(None)
    if value_col not in df.columns:
        return pd.DataFrame(columns=["timestamp", "value"])
    sub = df[["timestamp", value_col]].copy()
    sub.columns = ["timestamp", "value"]
    if transform is not None:
        sub["value"] = sub["value"].apply(transform)
    sub["value"] = pd.to_numeric(sub["value"], errors="coerce")
    return sub


def load_phone_hourly():
    df = pd.read_csv(PHONE_HOURLY, parse_dates=["date"])
    df["date_str"] = df["date"].dt.strftime("%Y-%m-%d")
    return df



# FIGURA POR DÍA
def plot_one_day(day_str, phone_df_day):
    """Genera una figura para un único día: móvil arriba + 16 señales debajo."""
    n_signals = len(SIGNALS)
    n_rows = n_signals + 1
    fig, axes = plt.subplots(n_rows, 1, figsize=(14, 1.5 * n_rows), sharex=True)

    fecha_dt = pd.to_datetime(day_str)
    dow = fecha_dt.strftime("%A")
    total = int(phone_df_day["phone_use_min"].sum()) if not phone_df_day.empty else 0
    fig.suptitle(f"Día {day_str} ({dow}) — Uso móvil total: {total} min",
                 fontsize=14, fontweight="bold", y=0.998)

    # ---- Panel del móvil (horas) ----
    ax = axes[0]
    if not phone_df_day.empty:
        hours = phone_df_day["hour"].values
        usage = phone_df_day["phone_use_min"].values
        ax.bar(hours, usage, width=0.85, color="#d62728", alpha=0.85,
               edgecolor="black", linewidth=0.4)
        for h, u in zip(hours, usage):
            if u > 0:
                ax.text(h, u + 1.5, f"{int(u)}", ha="center", fontsize=7)
        ax.set_ylim(0, max(60, usage.max() * 1.25))
    else:
        ax.text(0.5, 0.5, "(sin datos de uso de móvil este día)",
                ha="center", va="center", transform=ax.transAxes, color="gray")
        ax.set_ylim(0, 60)
    ax.set_ylabel("Móvil\n(min/h)", fontsize=9)
    ax.set_title("Uso del móvil por hora", fontsize=10, loc="left")
    ax.grid(True, alpha=0.3, axis="y")

    # ---- 16 paneles de señales ----
    for i, (suffix, col, label, unit, transform, color) in enumerate(SIGNALS):
        ax = axes[i + 1]
        ts = load_day_signal(day_str, suffix, col, transform)
        if ts.empty or ts["value"].notna().sum() == 0:
            ax.text(0.5, 0.5, "(sin datos)", ha="center", va="center",
                    transform=ax.transAxes, color="gray", fontsize=9)
        else:
            # convertir timestamp a hora decimal del día (0–24)
            hours_dec = ts["timestamp"].dt.hour + ts["timestamp"].dt.minute / 60.0
            ax.plot(hours_dec, ts["value"], color=color, linewidth=0.7, alpha=0.9)
        ax.set_ylabel(f"{label}\n({unit})", fontsize=8)
        ax.grid(True, alpha=0.3)

    # Eje X compartido (0–24h)
    axes[-1].set_xlim(0, 24)
    axes[-1].xaxis.set_major_locator(MultipleLocator(2))
    axes[-1].xaxis.set_minor_locator(MultipleLocator(1))
    axes[-1].set_xlabel("Hora del día", fontsize=10)
    for ax in axes:
        ax.set_xlim(0, 24)

    plt.tight_layout(rect=[0, 0, 1, 0.997])
    out_path = OUT_DIR / f"dia_{day_str}.png"
    plt.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close()
    return out_path


# MAIN
def main():
    print("Cargando uso del móvil por horas...")
    phone = load_phone_hourly()
    print(f"  {phone['date_str'].nunique()} días con datos de móvil")

    print("\nGenerando figura por día...")
    day_dirs = sorted([d.name for d in ROOT.iterdir() if d.is_dir()])
    for day in day_dirs:
        phone_day = phone[phone["date_str"] == day].sort_values("hour")
        path = plot_one_day(day, phone_day)
        n_phone = phone_day["phone_use_min"].sum() if not phone_day.empty else 0
        print(f"  {day} -> {path.name}  (móvil: {int(n_phone)} min)")

    print(f"\nFiguras guardadas en: {OUT_DIR}")


if __name__ == "__main__":
    main()
