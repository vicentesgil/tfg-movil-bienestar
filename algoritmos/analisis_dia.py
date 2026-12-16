import os as _o2
from pathlib import Path as _P2
_RZ=_o2.path.dirname(_o2.path.dirname(_o2.path.abspath(__file__)))
_DATOS=_o2.path.join(_RZ,"bases_de_datos"); _RES=_o2.path.join(_RZ,"resultados")
_DATOS_P=_P2(_DATOS); _RES_P=_P2(_RES)
"""ANALISIS DIA (vigilia): senales<->bienestar, multivariante movil<->biomarcadores, mejor senal
[Modulo fusionado del TFG — generado a partir de los analisis originales]
"""


# ===================== analisis1_senales_bienestar.py =====================
import os as _os
_DIR = _os.path.dirname(_os.path.abspath(__file__))
"""ANALISIS 1: que senales del wearable se relacionan mejor con el bienestar.
Parte A: datos REALES, indice completo de 6 componentes (n=11).
Parte B: base AUMENTADA, indice diurno de 5 componentes (n grande)."""
import pandas as pd, numpy as np, sys
sys.path.insert(0, _DIR)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from comun import (carga_horario, agrega_diario, calcula_bienestar,
                   calcula_bienestar_diurno)
OUT = _DIR

# ---------- PARTE A: datos reales, indice completo ----------
real = pd.read_csv(f"{_DATOS}/wearable_diario_con_flags.csv")
realb = calcula_bienestar(real)
SEN_R = ["hr_mean","hrv_rmssd_mean","eda_mean","temp_mean","resp_mean","met_mean",
         "steps_total","sleep_minutes","MVPA_min","sedentary_min"]
filasA=[]
for s in SEN_R:
    rho,p = spearmanr(realb[s], realb["score_pct"])
    filasA.append({"senal":s,"spearman_rho":round(rho,3),"p":round(p,4)})
corrA = pd.DataFrame(filasA).reindex(pd.DataFrame(filasA).spearman_rho.abs().sort_values(ascending=False).index)
flags6=["hr_ok","hrv_ok","resp_ok","sleep_ok","mvpa_ok","steps_ok"]
limA = ((1-realb[flags6]).mean()*100).sort_values(ascending=False)
print("== PARTE A (real, n=11): corr senal-bienestar ==\n", corrA.to_string(index=False))
print("\n== PARTE A: % dias que cada componente limita ==\n", limA.round(1))
corrA.to_csv(f"{_RES}/a1_real_correlaciones.csv", index=False)
limA.to_csv(f"{_RES}/a1_real_factor_limitante.csv", header=["pct_fallo"])

# ---------- PARTE B: base aumentada, indice diurno ----------
diario = agrega_diario(carga_horario())
diario = calcula_bienestar_diurno(diario)
diario.to_csv(f"{_DATOS}/bienestar_diario_aumentado.csv", index=False)
print("\n== PARTE B: dias-sujeto:", len(diario), "dist:", dict(diario.categoria.value_counts()))
SEN = ["hr_mean","hrv_rmssd_mean","eda_mean","temp_mean","resp_mean","met_mean",
       "steps_total","MVPA_min","sedentary_min"]
d = diario.dropna(subset=SEN+["score_pct"]).copy()
filasB=[]
for s in SEN:
    rho,p=spearmanr(d[s], d["score_pct"]); filasB.append({"senal":s,"spearman_rho":round(rho,3),"p":round(p,4),"abs":abs(rho)})
corrB=pd.DataFrame(filasB).sort_values("abs",ascending=False)
rf=RandomForestRegressor(n_estimators=400,random_state=42,n_jobs=-1).fit(d[SEN].values,d["score_pct"].values)
pi=permutation_importance(rf,d[SEN].values,d["score_pct"].values,n_repeats=30,random_state=42,n_jobs=-1)
imp=pd.DataFrame({"senal":SEN,"importancia":pi.importances_mean}).sort_values("importancia",ascending=False)
flags5=["hr_ok","hrv_ok","resp_ok","mvpa_ok","steps_ok"]
limB=((1-diario[flags5]).mean()*100).sort_values(ascending=False)
print("\n== PARTE B: corr senal-bienestar diurno ==\n", corrB.drop(columns="abs").to_string(index=False))
print("\n== PARTE B: importancia permutacion ==\n", imp.to_string(index=False))
print("\n== PARTE B: % dias que cada componente limita ==\n", limB.round(1))
corrB.drop(columns="abs").to_csv(f"{_RES}/a1_aum_correlaciones.csv",index=False)
imp.to_csv(f"{_RES}/a1_aum_importancia.csv",index=False)
limB.to_csv(f"{_RES}/a1_aum_factor_limitante.csv",header=["pct_fallo"])

# Figura
fig,ax=plt.subplots(1,3,figsize=(17,5))
c=corrB.set_index("senal")["spearman_rho"]
ax[0].barh(c.index[::-1],c.values[::-1],color=["#2a9d8f" if v>0 else "#e76f51" for v in c.values[::-1]])
ax[0].axvline(0,color="k",lw=.6); ax[0].set_title("Correlacion Spearman senal-bienestar\n(base aumentada, indice diurno)")
ii=imp.set_index("senal")["importancia"]
ax[1].barh(ii.index[::-1],ii.values[::-1],color="#264653"); ax[1].set_title("Importancia por permutacion (RandomForest)")
ax[2].bar(limB.index,limB.values,color="#e9c46a"); ax[2].set_title("% dias que cada componente limita el bienestar")
ax[2].tick_params(axis="x",rotation=45)
plt.tight_layout(); plt.savefig(f"{_RES}/fig_a1_senales_bienestar.png",dpi=150)
print("\nOK analisis 1")


# ===================== analisis2_multivariante.py =====================
import os as _os
_DIR = _os.path.dirname(_os.path.abspath(__file__))
"""ANALISIS 2: relacion multivariante entre uso del movil y biomarcadores.
Datos horarios de vigilia. Regresion multiple por biomarcador con controles de
actividad y contexto + correlacion parcial. Comparacion real / MBB / sintetico y
recuperacion de los signos de la hipotesis causal (DAG)."""
import pandas as pd, numpy as np, sys
sys.path.insert(0, _DIR)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from scipy.stats import zscore
from comun import carga_horario
OUT=_DIR

h = carga_horario()
BIOM = {"hr_mean":"+","hrv_mean":"-","eda_mean":"+","resp_mean":"+","met_mean":"-"}  # signo esperado DAG
CTRL = ["phone_use_min","mvpa_min","sedentary_min","is_weekend"]

# ---- 1) Matriz de correlacion (todas las variables horarias) ----
varc=["phone_use_min","hr_mean","hrv_mean","eda_mean","temp_mean","resp_mean",
      "met_mean","steps_sum","mvpa_min","sedentary_min"]
cm=h[varc].corr(method="spearman")
cm.to_csv(f"{_RES}/a2_matriz_correlacion.csv")
fig,ax=plt.subplots(figsize=(9,7)); im=ax.imshow(cm,cmap="RdBu_r",vmin=-1,vmax=1)
ax.set_xticks(range(len(varc))); ax.set_xticklabels(varc,rotation=45,ha="right")
ax.set_yticks(range(len(varc))); ax.set_yticklabels(varc)
for i in range(len(varc)):
    for j in range(len(varc)): ax.text(j,i,f"{cm.iloc[i,j]:.2f}",ha="center",va="center",fontsize=7)
plt.colorbar(im); ax.set_title("Correlacion Spearman (datos horarios)")
plt.tight_layout(); plt.savefig(f"{_RES}/fig_a2_matriz_correlacion.png",dpi=150)

# ---- 2) Regresion multiple por biomarcador y fuente (predictores estandarizados) ----
res=[]
for fuente in ["real","mbb_aug","synthetic"]:
    sub=h[h.data_source==fuente].copy()
    for bio,signo in BIOM.items():
        cols=[bio]+CTRL
        s=sub[cols].dropna()
        if len(s)<30: 
            continue
        # estandarizar continuos para coef comparables
        for c in [bio,"phone_use_min","mvpa_min","sedentary_min"]:
            s[c]=zscore(s[c])
        m=smf.ols(f"{bio} ~ phone_use_min + mvpa_min + sedentary_min + C(is_weekend)",data=s).fit()
        b=m.params["phone_use_min"]; p=m.pvalues["phone_use_min"]
        signo_obs="+" if b>0 else "-"
        res.append({"fuente":fuente,"biomarcador":bio,"n":len(s),
                    "coef_movil_std":round(b,4),"p":round(p,4),
                    "signo_obs":signo_obs,"signo_DAG":signo,
                    "coincide":signo_obs==signo,"R2":round(m.rsquared,3)})
reg=pd.DataFrame(res)
reg.to_csv(f"{_RES}/a2_regresion_multiple.csv",index=False)
print("== Regresion multiple (coef. movil estandarizado, controlando actividad) ==")
print(reg.to_string(index=False))

# ---- 3) Correlacion parcial movil-biomarcador controlando actividad ----
def parcial(df,x,y,covs):
    d=df[[x,y]+covs].dropna()
    if len(d)<30: return np.nan,np.nan,len(d)
    import statsmodels.api as sm
    rx=sm.OLS(d[x],sm.add_constant(d[covs])).fit().resid
    ry=sm.OLS(d[y],sm.add_constant(d[covs])).fit().resid
    from scipy.stats import pearsonr
    r,p=pearsonr(rx,ry); return r,p,len(d)
pc=[]
for fuente in ["real","mbb_aug","synthetic"]:
    sub=h[h.data_source==fuente]
    for bio in BIOM:
        r,p,n=parcial(sub,"phone_use_min",bio,["mvpa_min","sedentary_min"])
        pc.append({"fuente":fuente,"biomarcador":bio,"r_parcial":round(r,4) if r==r else None,
                   "p":round(p,4) if p==p else None,"n":n})
pcd=pd.DataFrame(pc); pcd.to_csv(f"{_RES}/a2_correlacion_parcial.csv",index=False)
print("\n== Correlacion parcial movil-biomarcador (controla actividad) ==")
print(pcd.to_string(index=False))

# Figura resumen: coef movil por biomarcador y fuente
fig,ax=plt.subplots(figsize=(10,5))
piv=reg.pivot(index="biomarcador",columns="fuente",values="coef_movil_std")
piv=piv[["real","mbb_aug","synthetic"]]
piv.plot(kind="bar",ax=ax,color=["#264653","#2a9d8f","#e9c46a"])
ax.axhline(0,color="k",lw=.6); ax.set_ylabel("Coef. movil estandarizado")
ax.set_title("Efecto del uso del movil sobre cada biomarcador (controlando actividad)")
plt.tight_layout(); plt.savefig(f"{_RES}/fig_a2_coef_movil.png",dpi=150)
print("\nOK analisis 2")


# ===================== analisis4_mejor_senal.py =====================
import os as _os
_DIR = _os.path.dirname(_os.path.abspath(__file__))
"""ANALISIS 4: que biomarcador es el mejor para estudiar el bienestar en relacion
con el uso del movil. Se puntua cada senal por 5 criterios y se combina."""
import pandas as pd, numpy as np, sys
sys.path.insert(0, _DIR)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy.stats import pearsonr, spearmanr
from comun import carga_horario, agrega_diario, calcula_bienestar_diurno
OUT=_DIR

h=carga_horario()
diario=calcula_bienestar_diurno(agrega_diario(h))
BIOM={"hr_mean":"+","hrv_mean":"-","eda_mean":"+","temp_mean":None,"resp_mean":"+","met_mean":"-"}
bio_diario={"hr_mean":"hr_mean","hrv_mean":"hrv_rmssd_mean","eda_mean":"eda_mean",
            "temp_mean":"temp_mean","resp_mean":"resp_mean","met_mean":"met_mean"}

def parcial(df,x,y,covs):
    d=df[[x,y]+covs].dropna()
    if len(d)<30: return np.nan,np.nan
    rx=sm.OLS(d[x],sm.add_constant(d[covs])).fit().resid
    ry=sm.OLS(d[y],sm.add_constant(d[covs])).fit().resid
    return pearsonr(rx,ry)

real=h[h.data_source=="real"]; synth=h[h.data_source=="synthetic"]
filas=[]
for bio,signo in BIOM.items():
    cob=real[bio].notna().mean()*100
    # relacion bruta y parcial movil-bio en real
    dr=real[[bio,"phone_use_min"]].dropna()
    r_bruta=pearsonr(dr[bio],dr["phone_use_min"])[0] if len(dr)>30 else np.nan
    r_parc,p_parc=parcial(real,"phone_use_min",bio,["mvpa_min","sedentary_min"])
    # signo en real y sintetico
    rs=synth[[bio,"phone_use_min"]].dropna()
    r_synth=pearsonr(rs[bio],rs["phone_use_min"])[0]
    signo_real="+" if (r_parc==r_parc and r_parc>0) else "-"
    signo_synth="+" if r_synth>0 else "-"
    consistente = signo_real==signo_synth
    # confundidor: cuanto cambia la relacion al controlar actividad (menor=mas robusto)
    confund = abs(r_bruta - r_parc) if (r_bruta==r_bruta and r_parc==r_parc) else np.nan
    # relevancia para bienestar (corr con indice diurno)
    rel = abs(spearmanr(diario[bio_diario[bio]],diario["score_pct"],nan_policy="omit")[0])
    filas.append({"biomarcador":bio,"cobertura_real_%":round(cob,1),
        "r_parcial_movil(real)":round(r_parc,3) if r_parc==r_parc else None,
        "p_parcial":round(p_parc,4) if p_parc==p_parc else None,
        "signo_real":signo_real,"signo_synth":signo_synth,"consistente":consistente,
        "robustez_confundidor":round(1-min(confund,1),3) if confund==confund else None,
        "relevancia_bienestar":round(rel,3)})
tab=pd.DataFrame(filas)

# Score compuesto (0-1) normalizando criterios
def norm(s): 
    s=s.astype(float); return (s-s.min())/(s.max()-s.min()+1e-9)
tab["s_cobertura"]=norm(tab["cobertura_real_%"])
tab["s_relacion"]=norm(tab["r_parcial_movil(real)"].abs())
tab["s_consistencia"]=tab["consistente"].astype(float)
tab["s_robustez"]=norm(tab["robustez_confundidor"])
tab["s_relevancia"]=norm(tab["relevancia_bienestar"])
# pesos: relacion y consistencia con movil son lo mas importante para esta pregunta
tab["SCORE"]=(0.30*tab.s_relacion+0.25*tab.s_consistencia+0.20*tab.s_robustez
              +0.15*tab.s_cobertura+0.10*tab.s_relevancia)
tab=tab.sort_values("SCORE",ascending=False)
cols=["biomarcador","cobertura_real_%","r_parcial_movil(real)","p_parcial",
      "signo_real","signo_synth","consistente","robustez_confundidor",
      "relevancia_bienestar","SCORE"]
print(tab[cols].to_string(index=False))
tab[cols].to_csv(f"{_RES}/a4_ranking_mejor_senal.csv",index=False)

fig,ax=plt.subplots(figsize=(9,5))
ax.barh(tab.biomarcador[::-1],tab.SCORE[::-1],color="#2a9d8f")
for i,(b,s) in enumerate(zip(tab.biomarcador[::-1],tab.SCORE[::-1])):
    ax.text(s+.01,i,f"{s:.2f}",va="center")
ax.set_title("Idoneidad de cada biomarcador para enlazar uso del movil con bienestar")
ax.set_xlabel("Score compuesto (0-1)")
plt.tight_layout(); plt.savefig(f"{_RES}/fig_a4_mejor_senal.png",dpi=150)
print("\n>> Mejor senal:", tab.iloc[0].biomarcador)
