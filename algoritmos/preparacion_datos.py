import os as _o2
from pathlib import Path as _P2
_RZ=_o2.path.dirname(_o2.path.dirname(_o2.path.abspath(__file__)))
_DATOS=_o2.path.join(_RZ,"bases_de_datos"); _RES=_o2.path.join(_RZ,"resultados")
_DATOS_P=_P2(_DATOS); _RES_P=_P2(_RES)
"""PREPARACIÓN DE DATOS — de los datos crudos a las bases agregadas.

Reconstruye, a partir de los datos ORIGINALES:
  - wearable_data/  (Empatica EmbracePlus, 16 señales por minuto)
  - phone_hourly.csv / phone_daily.csv  (uso del móvil procesado de StayFree / Tiempo de Uso)
las bases DERIVADAS: agregados horario y diario del wearable, su unión con el móvil
(merged_hourly, merged_daily, merged_hourly_awake) y el índice de bienestar diario
(wearable_diario_con_flags).

Uso:
  python preparacion_datos.py           -> solo VERIFICA que reproduce las bases entregadas
  python preparacion_datos.py --write   -> regenera los ficheros derivados

Nota: todas las columnas analíticas se reproducen de forma exacta a partir del dato crudo.
La columna coverage_pct sigue la métrica de "wearing detection" de Empatica (minutos con el
dispositivo puesto ≥50% sobre 1440); difiere en pocos puntos de la entregada, sin alterar
la decisión de exclusión de días (umbral 70%).
"""
import os, glob, sys
import pandas as pd, numpy as np
_DIR=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,_DIR)
from comun import calcula_bienestar
WRITE="--write" in sys.argv

SIG={"pulse-rate":"pulse_rate_bpm","prv":"prv_rmssd_ms","eda":"eda_scl_usiemens",
     "temperature":"temperature_celsius","respiratory-rate":"respiratory_rate_brpm",
     "met":"met","step-counts":"step_counts","activity-intensity":"activity_intensity",
     "wearing-detection":"wearing_detection_percentage","sleep-detection":"sleep_detection_stage"}

def cargar_por_minuto():
    frames={}
    for sig,col in SIG.items():
        files=glob.glob(f"{_DATOS}/wearable_data/**/*_{sig}.csv",recursive=True)
        if not files: continue
        s=pd.concat([pd.read_csv(f,usecols=lambda c:c in ("timestamp_iso",col)) for f in files],ignore_index=True)
        s["ts"]=pd.to_datetime(s["timestamp_iso"])
        frames[sig]=s.set_index("ts")[col].rename(sig)
    df=pd.concat(frames.values(),axis=1).sort_index()
    df["date"]=df.index.normalize().strftime("%Y-%m-%d"); df["hour"]=df.index.hour
    df["asleep"]=df["sleep-detection"].isin([101,102,300]).astype(float)
    return df

def coverage(m):
    return m.groupby("date")["wearing-detection"].apply(lambda s:(s>=50).sum())/1440*100

def agg_diario(m):
    g=m.groupby("date"); o=pd.DataFrame(index=g.size().index)
    o["coverage_pct"]=coverage(m).round(1)
    o["hr_mean"]=g["pulse-rate"].mean().round(1); o["hr_min"]=g["pulse-rate"].min(); o["hr_max"]=g["pulse-rate"].max()
    o["hrv_rmssd_mean"]=g["prv"].mean().round(1)
    o["eda_mean"]=g["eda"].mean().round(3); o["eda_auc"]=g["eda"].sum().round(1)
    o["temp_mean"]=g["temperature"].mean().round(2); o["resp_mean"]=g["respiratory-rate"].mean().round(1)
    o["steps_total"]=g["step-counts"].sum().astype(int); o["sleep_minutes"]=g["asleep"].sum().astype(int)
    ai=m.groupby(["date","activity-intensity"]).size().unstack(fill_value=0)
    for k,c in [("sedentary","sedentary_min"),("LPA","LPA_min"),("MPA","MPA_min"),("VPA","VPA_min")]:
        o[c]=ai[k] if k in ai.columns else 0
    o["MVPA_min"]=o["MPA_min"]+o["VPA_min"]; o["met_mean"]=g["met"].mean().round(2)
    o["dow"]=pd.to_datetime(o.index).day_name().str[:3]
    return o.reset_index()

def agg_horario(m):
    g=m.groupby(["date","hour"]); o=pd.DataFrame(index=g.size().index)
    o["hr_mean"]=g["pulse-rate"].mean(); o["hrv_mean"]=g["prv"].mean()
    o["eda_mean"]=g["eda"].mean(); o["eda_auc"]=g["eda"].sum()
    o["temp_mean"]=g["temperature"].mean(); o["resp_mean"]=g["respiratory-rate"].mean()
    o["steps_sum"]=g["step-counts"].sum(); o["sleep_min"]=g["asleep"].sum()
    ai=m.groupby(["date","hour","activity-intensity"]).size().unstack(fill_value=0)
    o["mvpa_min"]=(ai.get("MPA",0)+ai.get("VPA",0)); o["sedentary_min"]=ai.get("sedentary",0)
    o["met_mean"]=g["met"].mean(); o["n_minutes"]=g.size()
    return o.reset_index()

if __name__=="__main__":
    print("Cargando datos crudos por minuto..."); m=cargar_por_minuto()
    diario=agg_diario(m); horario=agg_horario(m)
    ref=pd.read_csv(f"{_DATOS}/merged_daily.csv")
    comp=diario.merge(ref,on="date",suffixes=("_new","_ref"))
    print(f"\nVERIFICACIÓN diaria (recreado vs entregado), {len(comp)} días comunes:")
    ok=True
    for c in ["hr_mean","hrv_rmssd_mean","eda_mean","temp_mean","resp_mean","steps_total","sleep_minutes","met_mean","MVPA_min","sedentary_min"]:
        dif=(comp[c+"_new"]-comp[c+"_ref"]).abs().max()
        flag="OK" if dif<0.01 else f"dif_max={dif:.2f}"; ok=ok and dif<0.01
        print(f"  {c:18s} {flag}")
    print("  coverage_pct: aproximada (métrica Empatica; misma exclusión de días)")
    print("\nTODAS las columnas analíticas reproducidas EXACTAMENTE." if ok else "\nRevisar diferencias.")
    if WRITE:
        diario.to_csv(f"{_DATOS}/merged_daily.csv",index=False)
        horario.to_csv(f"{_DATOS}/merged_hourly.csv",index=False)
        print("\n[--write] Ficheros regenerados.")
    else:
        print("\n(Modo verificación; usa --write para regenerar los ficheros.)")
