import os as _o2
from pathlib import Path as _P2
_RZ=_o2.path.dirname(_o2.path.dirname(_o2.path.abspath(__file__)))
_DATOS=_o2.path.join(_RZ,"bases_de_datos"); _RES=_o2.path.join(_RZ,"resultados")
_DATOS_P=_P2(_DATOS); _RES_P=_P2(_RES)
"""ANALISIS CATEGORIAS de movil vs bienestar (datos reales)
[Modulo fusionado del TFG — generado a partir de los analisis originales]
"""

"""ANALISIS 10: categorias de uso del movil vs bienestar (datos reales).
Responde: una hora de redes afecta igual que una de productividad/juegos/entretenimiento?"""
import os as _os
_DIR=_os.path.dirname(_os.path.abspath(__file__))
import pandas as pd, numpy as np
from scipy.stats import pearsonr
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

ph=pd.read_csv(f"{_DATOS}/phone_daily.csv")
_rf=pd.read_csv(f"{_DATOS}/wearable_diario_con_flags.csv")
def _zc(x):
    x=pd.to_numeric(x,errors="coerce"); return (x-x.mean())/(x.std(ddof=0)+1e-9)
_rf["ic_continuo"]=(_zc(_rf.hrv_rmssd_mean)-_zc(_rf.hr_mean)-_zc(_rf.resp_mean)-_zc(_rf.eda_mean)+_zc(_rf.sleep_minutes)+_zc(_rf.steps_total))/6
ic=_rf[["date","ic_continuo"]]
wb=pd.read_csv(f"{_DATOS}/wearable_diario_con_flags.csv")[
    ["date","score_pct","eda_mean","hrv_rmssd_mean","hr_mean","sleep_minutes"]]
df=ph.merge(ic,on="date").merge(wb,on="date")
print(f"Dias: {len(df)}")

CAT={"social_min":"Redes sociales","entretenimiento_min":"Entretenimiento",
     "productividad_min":"Productividad","juegos_min":"Juegos"}
OUT={"ic_continuo":"Bienestar (continuo)","score_pct":"Bienestar (umbral)",
     "eda_mean":"EDA (arousal)","sleep_minutes":"Sueno (min)"}

def cci(x,y,B=5000):
    d=pd.DataFrame({"x":x,"y":y}).dropna()
    if len(d)<5 or d.x.std()==0: return np.nan,np.nan,np.nan,np.nan
    r,p=pearsonr(d.x,d.y); rng=np.random.default_rng(11); bo=[]
    for _ in range(B):
        i=rng.integers(0,len(d),len(d)); xs,ys=d.x.values[i],d.y.values[i]
        if np.std(xs)>0 and np.std(ys)>0: bo.append(pearsonr(xs,ys)[0])
    return r,np.percentile(bo,2.5),np.percentile(bo,97.5),p

filas=[]
for c,cn in CAT.items():
    for o,on in OUT.items():
        r,lo,hi,p=cci(df[c],df[o])
        filas.append({"categoria":cn,"resultado":on,"r":round(r,3) if r==r else None,
                      "IC95":f"[{lo:.2f}, {hi:.2f}]" if r==r else None,
                      "p":round(p,4) if r==r else None})
res=pd.DataFrame(filas); res.to_csv(f"{_RES}/a10_categorias_correlaciones.csv",index=False)
print("\n== CATEGORIA de movil vs RESULTADO (r, IC95%, datos reales) ==")
print(res.to_string(index=False))

# media de uso por categoria (contexto)
print("\nUso medio por categoria (min/dia):")
print(df[list(CAT)].mean().round(0).to_string())

# Figura: heatmap de correlaciones categoria x resultado
piv=res.pivot(index="categoria",columns="resultado",values="r").astype(float)
piv=piv[["Bienestar (continuo)","Bienestar (umbral)","EDA (arousal)","Sueno (min)"]]
fig,ax=plt.subplots(figsize=(9,4.5))
im=ax.imshow(piv.values,cmap="RdBu_r",vmin=-1,vmax=1)
ax.set_xticks(range(piv.shape[1])); ax.set_xticklabels(piv.columns,rotation=20,ha="right")
ax.set_yticks(range(piv.shape[0])); ax.set_yticklabels(piv.index)
for i in range(piv.shape[0]):
    for j in range(piv.shape[1]):
        ax.text(j,i,f"{piv.values[i,j]:+.2f}",ha="center",va="center",fontsize=10)
plt.colorbar(im,label="correlacion r")
ax.set_title("Categoria de uso del movil vs bienestar/fisiologia (real, n=%d)"%len(df))
plt.tight_layout(); plt.savefig(f"{_RES}/fig_a10_categorias.png",dpi=150)
print("\nOK categorias")
