import os as _o2
from pathlib import Path as _P2
_RZ=_o2.path.dirname(_o2.path.dirname(_o2.path.abspath(__file__)))
_DATOS=_o2.path.join(_RZ,"bases_de_datos"); _RES=_o2.path.join(_RZ,"resultados")
_DATOS_P=_P2(_DATOS); _RES_P=_P2(_RES)
"""Genera bienestar_diario.png: panel diario de uso del movil, indice de bienestar
y sueno, para inspeccionar visualmente la relacion entre uso del movil y fisiologia.
Datos: wearable_diario_con_flags.csv + phone_daily.csv."""
import os as _os
_DIR=_os.path.dirname(_os.path.abspath(__file__))
import pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Patch

w=pd.read_csv(f"{_DATOS}/wearable_diario_con_flags.csv")
p=pd.read_csv(f"{_DATOS}/phone_daily.csv")[["date","total_min"]]
d=w.merge(p,on="date",how="left").sort_values("date").reset_index(drop=True)
x=range(len(d)); fechas=d["date"]

fig,ax=plt.subplots(3,1,figsize=(12,8.5),sharex=True)

mov=d["total_min"]/60
ax[0].bar(x,mov,color="#4c78a8")
ax[0].axhline(mov.mean(),ls="--",color="#e76f51",label="media (%.1f h)"%mov.mean())
ax[0].set_ylabel("Móvil (horas)"); ax[0].set_title("Uso del móvil (diario)"); ax[0].legend(fontsize=9)

col={"bajo":"#e76f51","medio":"#e9c46a","alto":"#2a9d8f"}
ax[1].bar(x,d["score_pct"],color=[col.get(c,"#999") for c in d["categoria"]])
ax[1].axhline(50,ls=":",color="grey"); ax[1].axhline(80,ls=":",color="grey")
ax[1].set_ylabel("Bienestar (%)"); ax[1].set_title("Índice de bienestar (% de criterios cumplidos)")
ax[1].legend(handles=[Patch(color=col["bajo"],label="bajo (≤50)"),
                      Patch(color=col["medio"],label="medio (50–80)"),
                      Patch(color=col["alto"],label="alto (>80)")],fontsize=8,ncol=3)

sue=d["sleep_minutes"]/60
ax[2].axhspan(7,9,color="#2a9d8f",alpha=0.15,label="rango recomendado 7–9 h")
ax[2].bar(x,sue,color="#9b8bc4")
ax[2].set_ylabel("Sueño (horas)"); ax[2].set_title("Sueño detectado"); ax[2].legend(fontsize=9)

ax[2].set_xticks(list(x)); ax[2].set_xticklabels(fechas,rotation=45,ha="right",fontsize=8)
ax[2].set_xlabel("Fecha")
plt.tight_layout(); plt.savefig(f"{_RES}/bienestar_diario.png",dpi=150)
print("bienestar_diario.png regenerado (3 paneles)")
