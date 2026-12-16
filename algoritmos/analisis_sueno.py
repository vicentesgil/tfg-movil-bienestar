import os as _o2
from pathlib import Path as _P2
_RZ=_o2.path.dirname(_o2.path.dirname(_o2.path.abspath(__file__)))
_DATOS=_o2.path.join(_RZ,"bases_de_datos"); _RES=_o2.path.join(_RZ,"resultados")
_DATOS_P=_P2(_DATOS); _RES_P=_P2(_RES)
"""ANALISIS SUENO: cantidad (movil->sueno->bienestar) + MBB + calidad
[Modulo fusionado del TFG — generado a partir de los analisis originales]
"""


# ===================== analisis7_sueno.py =====================
"""ANALISIS 7 (NOCHE): cadena movil tarde-noche (dia t) -> sueno de esa noche
-> bienestar del dia siguiente (t+1). Sobre datos REALES. IC por bootstrap."""
import os as _os
_DIR=_os.path.dirname(_os.path.abspath(__file__))
import pandas as pd, numpy as np
from scipy.stats import pearsonr
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

h=pd.read_csv(f"{_DATOS}/merged_hourly.csv")
flags=pd.read_csv(f"{_DATOS}/wearable_diario_con_flags.csv")[["date","score_pct"]]
dias=sorted(h["date"].unique())

# Construir registros nocturnos: para cada dia t con dia t+1 disponible
piv_phone=h.pivot_table(index="date",columns="hour",values="phone_use_min",aggfunc="sum")
piv_sleep=h.pivot_table(index="date",columns="hour",values="sleep_min",aggfunc="sum")
reg=[]
for i in range(len(dias)-1):
    t,t1=dias[i],dias[i+1]
    # movil tarde-noche del dia t (19h-23h)
    mov_noche=piv_phone.loc[t,[c for c in range(19,24) if c in piv_phone.columns]].sum()
    mov_total=piv_phone.loc[t].sum()
    # sueno de esa noche: 22-23h de t + 0-9h de t+1
    s_t=piv_sleep.loc[t,[c for c in [22,23] if c in piv_sleep.columns]].sum()
    s_t1=piv_sleep.loc[t1,[c for c in range(0,10) if c in piv_sleep.columns]].sum()
    sueno=s_t+s_t1
    bien_t1=flags.loc[flags.date==t1,"score_pct"]
    reg.append({"dia_t":t,"dia_t1":t1,"movil_noche_min":mov_noche,
                "movil_total_min":mov_total,"sueno_noche_min":sueno,
                "bienestar_t1":float(bien_t1.iloc[0]) if len(bien_t1) else np.nan})
n=pd.DataFrame(reg).dropna()
n.to_csv(f"{_RES}/a7_dataset_nocturno.csv",index=False)
print(f"Noches analizadas (real): {len(n)}\n")
print(n.round(1).to_string(index=False))

def corr_ci(x,y,B=5000):
    x,y=np.asarray(x),np.asarray(y); r=pearsonr(x,y)[0]
    boot=[]
    rng=np.random.default_rng(42)
    for _ in range(B):
        idx=rng.integers(0,len(x),len(x))
        if np.std(x[idx])>0 and np.std(y[idx])>0:
            boot.append(pearsonr(x[idx],y[idx])[0])
    lo,hi=np.percentile(boot,[2.5,97.5])
    return r,lo,hi,pearsonr(x,y)[1]

print("\n== CADENA CAUSAL (real, IC95% bootstrap) ==")
pasos=[("movil_noche_min","sueno_noche_min","1) Movil tarde-noche -> Sueno esa noche"),
       ("sueno_noche_min","bienestar_t1","2) Sueno -> Bienestar dia siguiente"),
       ("movil_noche_min","bienestar_t1","3) Movil tarde-noche -> Bienestar dia siguiente")]
filas=[]
for x,y,lab in pasos:
    r,lo,hi,p=corr_ci(n[x],n[y])
    filas.append({"relacion":lab,"r":round(r,3),"IC95":f"[{lo:.2f}, {hi:.2f}]","p":round(p,4)})
    print(f"  {lab}: r={r:+.3f}  IC95=[{lo:+.2f},{hi:+.2f}]  p={p:.4f}")
pd.DataFrame(filas).to_csv(f"{_RES}/a7_cadena_sueno.csv",index=False)

# Figura: 3 paneles de la cadena
fig,ax=plt.subplots(1,3,figsize=(16,5))
pares=[("movil_noche_min","sueno_noche_min","Movil tarde-noche (min)","Sueno esa noche (min)"),
       ("sueno_noche_min","bienestar_t1","Sueno esa noche (min)","Bienestar dia siguiente"),
       ("movil_noche_min","bienestar_t1","Movil tarde-noche (min)","Bienestar dia siguiente")]
for k,(x,y,xl,yl) in enumerate(pares):
    ax[k].scatter(n[x],n[y],color="#264653",s=60)
    m,b=np.polyfit(n[x],n[y],1); xs=np.linspace(n[x].min(),n[x].max(),20)
    ax[k].plot(xs,m*xs+b,"r-"); ax[k].set_xlabel(xl); ax[k].set_ylabel(yl)
    r=pearsonr(n[x],n[y]); ax[k].set_title(f"r={r[0]:+.2f} (p={r[1]:.3f})")
fig.suptitle("Cadena noche: movil -> sueno -> bienestar (datos reales, n=%d)"%len(n))
plt.tight_layout(); plt.savefig(f"{_RES}/fig_a7_sueno.png",dpi=150)
print("\nOK analisis sueno")


# ===================== analisis7b_sueno_mbb.py =====================
"""ANALISIS 7b: aumentacion MBB (honesta) de la cadena nocturna.
Moving Block Bootstrap sobre las noches reales: remuestrea bloques de noches
consecutivas (preserva dependencia temporal, NO inyecta ningun efecto)."""
import os as _os
_DIR=_os.path.dirname(_os.path.abspath(__file__))
import pandas as pd, numpy as np
from scipy.stats import pearsonr

n=pd.read_csv(f"{_RES}/a7_dataset_nocturno.csv")
cols=["movil_noche_min","sueno_noche_min","bienestar_t1"]
X=n[cols].values
N=len(X); L=3   # longitud de bloque (noches)
rng=np.random.default_rng(42)

def mbb_sample():
    out=[]
    while len(out)<N*10:                       # serie aumentada x10
        s=rng.integers(0,N-L+1)
        out.extend(range(s,s+L))
    return X[np.array(out[:N*10])]

# Distribucion de los coef. de la cadena sobre 2000 series MBB
pares=[(0,1,"Movil noche -> Sueno"),(1,2,"Sueno -> Bienestar t+1"),
       (0,2,"Movil noche -> Bienestar t+1")]
res={lab:[] for _,_,lab in pares}
for _ in range(2000):
    S=mbb_sample()
    for a,b,lab in pares:
        if np.std(S[:,a])>0 and np.std(S[:,b])>0:
            res[lab].append(pearsonr(S[:,a],S[:,b])[0])
print(f"Base nocturna aumentada por MBB: {N*10} noches-sinteticas por replica, 2000 replicas\n")
print("== Cadena nocturna con aumentacion MBB (media e IC95%) ==")
filas=[]
for _,_,lab in pares:
    arr=np.array(res[lab]); m=arr.mean(); lo,hi=np.percentile(arr,[2.5,97.5])
    filas.append({"relacion":lab,"r_MBB_medio":round(m,3),"IC95":f"[{lo:.2f}, {hi:.2f}]"})
    print(f"  {lab}: r={m:+.3f}  IC95=[{lo:+.2f}, {hi:+.2f}]")
pd.DataFrame(filas).to_csv(f"{_RES}/a7b_cadena_sueno_mbb.csv",index=False)
print("\nOK MBB sueno")


# ===================== analisis8_calidad_sueno.py =====================
"""ANALISIS 8: calidad del sueno vs uso del movil (horas totales) y vs movil tardio.
Calidad: duracion, eficiencia, despertares (fragmentacion), % sueno profundo
(estadios por minuto) y HR/HRV nocturnos (recuperacion)."""
import os as _os
_DIR=_os.path.dirname(_os.path.abspath(__file__))
import pandas as pd, numpy as np, glob
from scipy.stats import pearsonr
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

# --- 1) Calidad del sueno por noche desde estadios por minuto ---
files=sorted(glob.glob(f"{_DATOS}/wearable_data/**/*sleep-detection.csv",recursive=True))
sd=pd.concat([pd.read_csv(f) for f in files],ignore_index=True)
sd["ts"]=pd.to_datetime(sd["timestamp_iso"])
sd=sd.sort_values("ts").reset_index(drop=True)
# asleep = estadio en {101,102,300}; awake = 0 ; profundo = 102
sd["asleep"]=sd.sleep_detection_stage.isin([101,102,300]).astype(int)
sd["deep"]=(sd.sleep_detection_stage==102).astype(int)
# asignar cada minuto a una "noche t" (noche que empieza el dia t):
#   hora>=18 -> noche del propio dia ; hora<12 -> noche del dia anterior
def night_id(t):
    return (t.normalize() if t.hour>=18 else (t.normalize()-pd.Timedelta(days=1)))
sd["noche"]=sd["ts"].apply(night_id)
filas=[]
for noche,g in sd.groupby("noche"):
    g=g[(g.ts>=noche+pd.Timedelta(hours=20))&(g.ts<=noche+pd.Timedelta(days=1,hours=12))]
    if g.asleep.sum()<60: continue
    dormido=g[g.asleep==1]
    periodo=(dormido.ts.max()-dormido.ts.min()).total_seconds()/60+1
    asleep_min=g.asleep.sum()
    efic=asleep_min/periodo*100 if periodo>0 else np.nan
    # despertares: transiciones asleep->awake dentro del periodo de sueno
    win=g[(g.ts>=dormido.ts.min())&(g.ts<=dormido.ts.max())]
    desp=int(((win.asleep.shift()==1)&(win.asleep==0)).sum())
    prof=g.deep.sum()/asleep_min*100 if asleep_min>0 else np.nan
    filas.append({"noche":noche.strftime("%Y-%m-%d"),"dur_min":asleep_min,
                  "eficiencia_%":round(efic,1),"despertares":desp,"profundo_%":round(prof,1)})
cal=pd.DataFrame(filas)

# --- 2) Movil (total y tardio) + HR/HRV nocturnos desde merged_hourly ---
h=pd.read_csv(f"{_DATOS}/merged_hourly.csv")
pp=h.pivot_table(index="date",columns="hour",values="phone_use_min",aggfunc="sum")
dias=sorted(h.date.unique())
mov=[]
for i,t in enumerate(dias):
    total=pp.loc[t].sum()
    tardio=pp.loc[t,[c for c in [21,22,23] if c in pp.columns]].sum()
    if i+1<len(dias):
        t1=dias[i+1]
        tardio+=pp.loc[t1,[c for c in [0,1] if c in pp.columns]].sum()
    mov.append({"noche":t,"movil_total_min":total,"movil_tardio_min":tardio})
mov=pd.DataFrame(mov)
noche_hr=h[h.hour.isin([0,1,2,3,4,5,6,7])].groupby("date").agg(
    hr_noche=("hr_mean","mean"),hrv_noche=("hrv_mean","mean")).reset_index().rename(columns={"date":"noche"})

df=cal.merge(mov,on="noche",how="inner").merge(noche_hr,on="noche",how="left")
df.to_csv(f"{_RES}/a8_calidad_sueno.csv",index=False)
print(f"Noches con calidad de sueno: {len(df)}\n")
print(df.round(1).to_string(index=False))

# --- 3) Correlaciones movil vs calidad (con IC bootstrap) ---
def cci(x,y,B=5000):
    d=pd.DataFrame({"x":x,"y":y}).dropna()
    if len(d)<5: return (np.nan,)*4
    r,p=pearsonr(d.x,d.y); rng=np.random.default_rng(7); bo=[]
    for _ in range(B):
        idx=rng.integers(0,len(d),len(d))
        xs,ys=d.x.values[idx],d.y.values[idx]
        if np.std(xs)>0 and np.std(ys)>0: bo.append(pearsonr(xs,ys)[0])
    return r,np.percentile(bo,2.5),np.percentile(bo,97.5),p

calidad=["dur_min","eficiencia_%","despertares","profundo_%","hr_noche","hrv_noche"]
mejor={"dur_min":"+","eficiencia_%":"+","despertares":"-","profundo_%":"+","hr_noche":"-","hrv_noche":"+"}
res=[]
for pred in ["movil_total_min","movil_tardio_min"]:
    for q in calidad:
        r,lo,hi,p=cci(df[pred],df[q])
        res.append({"predictor":pred,"calidad":q,"mejor_calidad_si":mejor[q],
                    "r":round(r,3) if r==r else None,
                    "IC95":f"[{lo:.2f}, {hi:.2f}]" if r==r else None,
                    "p":round(p,4) if r==r else None})
res=pd.DataFrame(res); res.to_csv(f"{_RES}/a8_correlaciones_calidad.csv",index=False)
print("\n== MOVIL vs CALIDAD DEL SUENO (r, IC95%) ==")
print(res.to_string(index=False))

# Figura: barras de r para movil_total y movil_tardio
fig,ax=plt.subplots(1,2,figsize=(15,5),sharey=True)
for k,pred in enumerate(["movil_total_min","movil_tardio_min"]):
    s=res[res.predictor==pred]
    ax[k].barh(s.calidad,s.r.astype(float),color=["#e76f51" if v<0 else "#2a9d8f" for v in s.r.astype(float)])
    ax[k].axvline(0,color="k",lw=.6); ax[k].set_title(pred); ax[k].set_xlabel("correlacion r")
fig.suptitle("Uso del movil vs CALIDAD del sueno (datos reales, n=%d)"%len(df))
plt.tight_layout(); plt.savefig(f"{_RES}/fig_a8_calidad_sueno.png",dpi=150)
print("\nOK calidad sueno")
