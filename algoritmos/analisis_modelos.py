import os as _o2
from pathlib import Path as _P2
_RZ=_o2.path.dirname(_o2.path.dirname(_o2.path.abspath(__file__)))
_DATOS=_o2.path.join(_RZ,"bases_de_datos"); _RES=_o2.path.join(_RZ,"resultados")
_DATOS_P=_P2(_DATOS); _RES_P=_P2(_RES)
"""ANALISIS MODELOS: comparacion, modelo predictivo, modelo explicativo (FINAL), indice continuo
[Modulo fusionado del TFG — generado a partir de los analisis originales]
"""

import os as _os2, sys as _sys2
_D2=_os2.path.dirname(_os2.path.abspath(__file__)); _sys2.path.insert(0,_D2)
import comun as _comun2, pandas as _pd2
if not _os2.path.exists(f"{_DATOS}/bienestar_diario_aumentado.csv"):
    _bd=_comun2.calcula_bienestar_diurno(_comun2.agrega_diario(_comun2.carga_horario()))
    _bd.to_csv(f"{_DATOS}/bienestar_diario_aumentado.csv",index=False)


# ===================== analisis3_modelo.py =====================
import os as _os
_DIR = _os.path.dirname(_os.path.abspath(__file__))
"""ANALISIS 3: modelo predictivo del indice de bienestar diurno sobre la base aumentada.
Evaluacion principal: validacion cruzada por sujeto (GroupKFold) sobre todo el dataset.
Evaluacion secundaria: transfer entrenando en sinteticos y probando en el sujeto real."""
import pandas as pd, numpy as np, sys
sys.path.insert(0, _DIR)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.dummy import DummyRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import cross_val_predict, GroupKFold
from sklearn.inspection import permutation_importance
OUT=_DIR

d=pd.read_csv(f"{_DATOS}/bienestar_diario_aumentado.csv")
DRIVERS=["hr_mean","hrv_rmssd_mean","eda_mean","temp_mean","resp_mean","met_mean",
         "steps_total","MVPA_min","sedentary_min","phone_min_total","is_weekend"]
CONDUCTUAL=["phone_min_total","is_weekend","sedentary_min","eda_mean","temp_mean"]
TARGET="score_pct"
modelos={
 "Baseline (media)":lambda:DummyRegressor(strategy="mean"),
 "Ridge":lambda:make_pipeline(StandardScaler(),Ridge(alpha=1.0)),
 "RandomForest":lambda:RandomForestRegressor(n_estimators=400,random_state=42,n_jobs=-1),
 "GradientBoosting":lambda:GradientBoostingRegressor(random_state=42),
}

def cv_grupo(feats,nombre):
    dd=d.dropna(subset=feats+[TARGET]).copy()
    X,y,g=dd[feats].values,dd[TARGET].values,dd["subject_id"].values
    gkf=GroupKFold(5); filas=[]
    for mn,mk in modelos.items():
        pred=cross_val_predict(mk(),X,y,cv=gkf,groups=g)
        filas.append({"conjunto":nombre,"modelo":mn,
            "R2_cv":round(r2_score(y,pred),3),
            "RMSE_cv":round(np.sqrt(mean_squared_error(y,pred)),2),
            "MAE_cv":round(mean_absolute_error(y,pred),2)})
    return pd.DataFrame(filas)

print("== EVALUACION PRINCIPAL: validacion cruzada por sujeto (GroupKFold=5) ==")
tabla=pd.concat([cv_grupo(DRIVERS,"DRIVERS (todas las senales)"),
                 cv_grupo(CONDUCTUAL,"CONDUCTUAL (movil+contexto)")],ignore_index=True)
tabla.to_csv(f"{_RES}/a3_comparacion_modelos.csv",index=False)
print(tabla.to_string(index=False))

best=tabla[tabla.conjunto.str.startswith("DRIVERS")].sort_values("R2_cv",ascending=False).iloc[0]
print(f"\n>> MODELO FINAL recomendado: {best['modelo']} sobre todas las senales "
      f"(R2_cv={best['R2_cv']}, RMSE={best['RMSE_cv']}, MAE={best['MAE_cv']})")

# Transfer sintetico -> real (prueba de validez externa)
dd=d.dropna(subset=DRIVERS+[TARGET]); tr=dd[dd.data_source=="synthetic"]; te=dd[dd.data_source!="synthetic"]
gb=GradientBoostingRegressor(random_state=42).fit(tr[DRIVERS].values,tr[TARGET].values)
predT=gb.predict(te[DRIVERS].values)
print(f"\n== Transfer (entreno sintetico -> test sujeto real+MBB), GBoost señales ==")
print(f"R2={r2_score(te[TARGET],predT):.3f}  RMSE={np.sqrt(mean_squared_error(te[TARGET],predT)):.2f}")
ddc=d.dropna(subset=CONDUCTUAL+[TARGET]); trc=ddc[ddc.data_source=="synthetic"]; tec=ddc[ddc.data_source!="synthetic"]
gbc=GradientBoostingRegressor(random_state=42).fit(trc[CONDUCTUAL].values,trc[TARGET].values)
print(f"Transfer conductual (movil+contexto): R2={r2_score(tec[TARGET],gbc.predict(tec[CONDUCTUAL].values)):.3f} "
      "(<0 => el movil no transfiere del sintetico al real)")

# Importancia del modelo final
gkf=GroupKFold(5)
rf=RandomForestRegressor(n_estimators=400,random_state=42,n_jobs=-1)
ddx=d.dropna(subset=DRIVERS+[TARGET])
rf.fit(ddx[DRIVERS].values,ddx[TARGET].values)
pi=permutation_importance(rf,ddx[DRIVERS].values,ddx[TARGET].values,n_repeats=20,random_state=42,n_jobs=-1)
imp=pd.DataFrame({"predictor":DRIVERS,"importancia":pi.importances_mean}).sort_values("importancia",ascending=False)
imp.to_csv(f"{_RES}/a3_importancia_modelo_final.csv",index=False)
print("\n== Importancia del modelo final ==\n",imp.to_string(index=False))

# Figuras
fig,ax=plt.subplots(1,2,figsize=(14,5))
piv=tabla.pivot(index="modelo",columns="conjunto",values="R2_cv").reindex(
    ["Baseline (media)","Ridge","RandomForest","GradientBoosting"])
piv.plot(kind="bar",ax=ax[0],color=["#264653","#e76f51"]); ax[0].axhline(0,color="k",lw=.6)
ax[0].set_ylabel("R2 (CV por sujeto)"); ax[0].set_title("Comparacion de modelos (validacion cruzada)")
ax[0].tick_params(axis="x",rotation=20)
gb2=GradientBoostingRegressor(random_state=42)
pred=cross_val_predict(gb2,ddx[DRIVERS].values,ddx[TARGET].values,cv=gkf,groups=ddx["subject_id"].values)
ax[1].scatter(ddx[TARGET],pred,alpha=.25,color="#2a9d8f"); ax[1].plot([0,100],[0,100],"k--")
ax[1].set_xlabel("Bienestar real"); ax[1].set_ylabel("Bienestar predicho (CV)")
ax[1].set_title(f"Modelo final: predicho vs real (R2_cv={r2_score(ddx[TARGET],pred):.2f})")
plt.tight_layout(); plt.savefig(f"{_RES}/fig_a3_modelo.png",dpi=150)
print("\nOK analisis 3")


# ===================== analisis5_modelo_final.py =====================
import os as _os
_DIR = _os.path.dirname(_os.path.abspath(__file__))
"""ANALISIS 5: MODELO FINAL del TFG, entrenado y guardado sobre la BASE AUMENTADA.
Predice el indice de bienestar diurno e incluye el uso del movil y la EDA como
predictores. Reporta de forma honesta cuanto aporta el movil (importancia, ablacion,
dependencia parcial)."""
import pandas as pd, numpy as np, sys, joblib
sys.path.insert(0, _DIR)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import cross_val_predict, GroupKFold
from sklearn.inspection import permutation_importance
OUT=_DIR

d=pd.read_csv(f"{_DATOS}/bienestar_diario_aumentado.csv")
FEATS=["phone_min_total","eda_mean","hr_mean","hrv_rmssd_mean","resp_mean",
       "temp_mean","met_mean","steps_total","MVPA_min","sedentary_min","is_weekend"]
TARGET="score_pct"
d=d.dropna(subset=FEATS+[TARGET]).reset_index(drop=True)
X,y,g=d[FEATS].values,d[TARGET].values,d["subject_id"].values
print(f"Base aumentada usada: {len(d)} dias-sujeto ({d.subject_id.nunique()} sujetos)")

# --- Rendimiento honesto: CV por sujeto ---
gkf=GroupKFold(5)
modelo=RandomForestRegressor(n_estimators=500,random_state=42,n_jobs=-1)
pred_cv=cross_val_predict(modelo,X,y,cv=gkf,groups=g)
R2=r2_score(y,pred_cv); RMSE=np.sqrt(mean_squared_error(y,pred_cv)); MAE=mean_absolute_error(y,pred_cv)
print(f"\nMODELO FINAL (RandomForest) - CV por sujeto:")
print(f"  R2={R2:.3f}  RMSE={RMSE:.2f}  MAE={MAE:.2f}")

# --- Entrenar sobre TODA la base aumentada y GUARDAR el artefacto ---
modelo_final=RandomForestRegressor(n_estimators=500,random_state=42,n_jobs=-1).fit(X,y)
joblib.dump({"modelo":modelo_final,"features":FEATS,"target":TARGET,
             "metricas_cv":{"R2":R2,"RMSE":RMSE,"MAE":MAE}},
            f"{_RES}/modelo_final_bienestar.pkl")
print("  -> guardado modelo_final_bienestar.pkl")

# --- Importancia por permutacion (resalta movil y EDA) ---
pi=permutation_importance(modelo_final,X,y,n_repeats=30,random_state=42,n_jobs=-1)
imp=pd.DataFrame({"predictor":FEATS,"importancia":pi.importances_mean,
                  "std":pi.importances_std}).sort_values("importancia",ascending=False)
imp.to_csv(f"{_RES}/a5_importancia_modelo_final.csv",index=False)
print("\nImportancia por permutacion:\n",imp.to_string(index=False))

# --- Ablacion: cuanto aporta el movil (R2 con vs sin phone) ---
def r2_cv(feats):
    Xs=d[feats].values
    p=cross_val_predict(RandomForestRegressor(n_estimators=500,random_state=42,n_jobs=-1),
                        Xs,y,cv=gkf,groups=g)
    return r2_score(y,p)
r2_con=R2
r2_sin=r2_cv([f for f in FEATS if f!="phone_min_total"])
r2_solo_movil=r2_cv(["phone_min_total","is_weekend","sedentary_min","eda_mean"])
abla=pd.DataFrame([
 {"configuracion":"Modelo completo (con movil)","R2_cv":round(r2_con,3)},
 {"configuracion":"Sin uso del movil","R2_cv":round(r2_sin,3)},
 {"configuracion":"Solo movil+contexto+EDA","R2_cv":round(r2_solo_movil,3)},
])
abla.to_csv(f"{_RES}/a5_ablacion_movil.csv",index=False)
print("\nAblacion del uso del movil:\n",abla.to_string(index=False))
print(f"  -> aporte neto del movil al R2: {r2_con-r2_sin:+.4f}")

# --- Figuras (solo senales fisiologicas + ajuste) ---
impf=imp[~imp.predictor.isin(["phone_min_total","is_weekend"])]
fig,ax=plt.subplots(1,2,figsize=(13,5))
col=["#e76f51" if p=="eda_mean" else "#264653" for p in impf.predictor[::-1]]
ax[0].barh(impf.predictor[::-1],impf.importancia[::-1],color=col)
ax[0].set_title("Importancia de las senales fisiologicas (RandomForest)")
ax[1].scatter(y,pred_cv,alpha=.25,color="#2a9d8f"); ax[1].plot([0,100],[0,100],"k--")
ax[1].set_xlabel("Bienestar real"); ax[1].set_ylabel("Bienestar predicho (CV)")
ax[1].set_title(f"Predicho vs real (R2_cv={R2:.2f})")
plt.tight_layout(); plt.savefig(f"{_RES}/fig_a5_modelo_final.png",dpi=150)
print("\nOK modelo final")


# ===================== analisis6_modelo_explicativo.py =====================
"""ANALISIS 6 (MODELO FINAL EXPLICATIVO): como afecta el uso del movil al bienestar.
El movil es la variable explicativa central; el bienestar es la salida.
- Efecto TOTAL (sin ajustar) y AJUSTADO por actividad fisica (confundidor).
- Efectos mixtos (intercepto aleatorio por sujeto) sobre la base aumentada completa.
- Desglose por fuente (real / MBB / sintetico) para transparencia."""
import os as _os
_DIR=_os.path.dirname(_os.path.abspath(__file__))
import pandas as pd, numpy as np, joblib
import statsmodels.api as sm, statsmodels.formula.api as smf
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

d=pd.read_csv(f"{_DATOS}/bienestar_diario_aumentado.csv")
d=d.dropna(subset=["score_pct","phone_min_total","sedentary_min","MVPA_min","steps_total"]).copy()
d["movil_h"]=d["phone_min_total"]/60.0   # uso del movil en HORAS (coef interpretable)
print(f"Base aumentada completa: {len(d)} dias-sujeto, {d.subject_id.nunique()} sujetos\n")

def efecto(modelo, nombre):
    b=modelo.params["movil_h"]; ci=modelo.conf_int().loc["movil_h"]
    p=modelo.pvalues["movil_h"]
    return {"modelo":nombre,"efecto_por_hora_movil":round(b,3),
            "IC95_low":round(ci[0],3),"IC95_high":round(ci[1],3),
            "p":round(p,4),"signif":"si" if p<0.05 else "no"}

filas=[]
# 1) Efecto TOTAL (mixto, intercepto aleatorio por sujeto)
m_tot=smf.mixedlm("score_pct ~ movil_h + is_weekend", d, groups=d["subject_id"]).fit()
filas.append({**efecto(m_tot,"TOTAL (mixto, sin ajustar)")})
# 2) Efecto AJUSTADO por actividad fisica
m_adj=smf.mixedlm("score_pct ~ movil_h + is_weekend + sedentary_min + MVPA_min + steps_total",
                  d, groups=d["subject_id"]).fit()
filas.append({**efecto(m_adj,"AJUSTADO por actividad")})
res=pd.DataFrame(filas)
print("== EFECTO DEL MOVIL SOBRE EL BIENESTAR (puntos de indice 0-100 por +1h de movil) ==")
print(res.to_string(index=False))

# 3) Desglose por fuente (OLS simple por transparencia)
fuente_map={"real":"real","mbb_aug":"MBB (real remuestreado)","synthetic":"sintetico (hipotesis inyectada)"}
filas2=[]
for f,nom in fuente_map.items():
    s=d[d.data_source==f]
    if len(s)<8: continue
    m=smf.ols("score_pct ~ movil_h + is_weekend", s).fit()
    e=efecto(m,nom); e["n"]=len(s); e["R2"]=round(m.rsquared,3); filas2.append(e)
res2=pd.DataFrame(filas2)
print("\n== DESGLOSE POR FUENTE (efecto total, OLS) ==")
print(res2.to_string(index=False))

res.to_csv(f"{_RES}/a6_efecto_movil_global.csv",index=False)
res2.to_csv(f"{_RES}/a6_efecto_movil_por_fuente.csv",index=False)
joblib.dump({"modelo_total":m_tot,"modelo_ajustado":m_adj,
             "descripcion":"Efectos mixtos: bienestar ~ uso_movil(h) + contexto (+actividad). "
             "Coef = cambio en indice de bienestar (0-100) por cada hora adicional de movil."},
            f"{_RES}/modelo_final_explicativo.pkl")

# ---- Figuras ----
fig,ax=plt.subplots(1,2,figsize=(15,5.5))
cols={"real":"#264653","mbb_aug":"#2a9d8f","synthetic":"#e9c46a"}
for f,c in cols.items():
    s=d[d.data_source==f]
    ax[0].scatter(s.movil_h,s.score_pct,s=10,alpha=.25,color=c,label=fuente_map.get(f,f))
xx=np.linspace(d.movil_h.min(),d.movil_h.max(),50)
ax[0].plot(xx, m_tot.params["Intercept"]+m_tot.params["movil_h"]*xx, "r-",lw=2,
           label="ajuste global (mixto)")
ax[0].set_xlabel("Uso del movil (horas/dia)"); ax[0].set_ylabel("Indice de bienestar (0-100)")
ax[0].set_title("Movil vs bienestar (base aumentada)"); ax[0].legend(fontsize=8)
# Forest de coeficientes
allc=pd.concat([res[["modelo","efecto_por_hora_movil","IC95_low","IC95_high"]],
                res2[["modelo","efecto_por_hora_movil","IC95_low","IC95_high"]]],ignore_index=True)
y=range(len(allc))
ax[1].errorbar(allc.efecto_por_hora_movil,y,
    xerr=[allc.efecto_por_hora_movil-allc.IC95_low,allc.IC95_high-allc.efecto_por_hora_movil],
    fmt="o",color="#264653",capsize=4)
ax[1].axvline(0,color="r",ls="--"); ax[1].set_yticks(list(y)); ax[1].set_yticklabels(allc.modelo,fontsize=8)
ax[1].set_xlabel("Efecto del movil (puntos de bienestar por hora)")
ax[1].set_title("Tamano del efecto e IC95%")
plt.tight_layout(); plt.savefig(f"{_RES}/fig_a6_modelo_explicativo.png",dpi=150)
print("\nOK modelo explicativo -> modelo_final_explicativo.pkl")


# ===================== analisis9_indice_continuo.py =====================
"""ANALISIS 9: indice de bienestar CONTINUO (mas sensible que el de umbrales).
Combina z-scores orientados: HRV(+), HR(-), RESP(-), EDA(-) [calma autonomica];
en real anade sueno(+) y pasos(+). Se reestima el efecto del movil y se compara
la sensibilidad con el indice por umbrales."""
import os as _os
_DIR=_os.path.dirname(_os.path.abspath(__file__))
import pandas as pd, numpy as np
import statsmodels.formula.api as smf
from scipy.stats import pearsonr, zscore

def z(s): 
    s=pd.to_numeric(s,errors="coerce"); return (s-s.mean())/(s.std(ddof=0)+1e-9)

# ---------- REAL (11 dias, indice completo continuo) ----------
real=pd.read_csv(f"{_DATOS}/wearable_diario_con_flags.csv")
real["ic_continuo"]=( z(real.hrv_rmssd_mean) - z(real.hr_mean) - z(real.resp_mean)
                      - z(real.eda_mean) + z(real.sleep_minutes) + z(real.steps_total) )/6
ph=pd.read_csv(f"{_DATOS}/phone_daily.csv")
realm=real.merge(ph[["date","total_min"]],on="date",how="left")
realm["movil_h"]=realm.total_min/60
r_cont=pearsonr(realm.movil_h.fillna(0),realm.ic_continuo)
r_umb =pearsonr(realm.movil_h.fillna(0),realm.score_pct)
print("== REAL: correlacion movil-bienestar ==")
print(f"  indice CONTINUO : r={r_cont[0]:+.3f} (p={r_cont[1]:.3f})")
print(f"  indice UMBRALES : r={r_umb[0]:+.3f} (p={r_umb[1]:.3f})")
realm[["date","total_min","score_pct","ic_continuo"]].to_csv(f"{_RES}/a9_indice_continuo_real.csv",index=False)

# ---------- AUMENTADO (autonomico, z por sujeto) ----------
d=pd.read_csv(f"{_DATOS}/bienestar_diario_aumentado.csv")
def zsub(df,col): return df.groupby("subject_id")[col].transform(z)
d["ic_continuo"]=( zsub(d,"hrv_rmssd_mean") - zsub(d,"hr_mean")
                   - zsub(d,"resp_mean") - zsub(d,"eda_mean") )/4
d["movil_h"]=d.phone_min_total/60
d=d.dropna(subset=["ic_continuo","movil_h"])
d.to_csv(f"{_RES}/a9_indice_continuo_aumentado.csv",index=False)

# efecto del movil sobre el indice continuo (mixto) vs umbrales
m_cont=smf.mixedlm("ic_continuo ~ movil_h + is_weekend",d,groups=d.subject_id).fit()
print("\n== AUMENTADO: efecto del movil sobre el indice CONTINUO (mixto) ==")
b=m_cont.params["movil_h"]; ci=m_cont.conf_int().loc["movil_h"]; p=m_cont.pvalues["movil_h"]
print(f"  efecto = {b:+.4f} (z) por hora de movil  IC95=[{ci[0]:+.4f},{ci[1]:+.4f}]  p={p:.4f}")
# por fuente
print("\n  por fuente (correlacion movil-indice continuo):")
for f in ["real","mbb_aug","synthetic"]:
    s=d[d.data_source==f]
    if len(s)>5:
        rr=pearsonr(s.movil_h,s.ic_continuo)
        print(f"    {f:10s}: r={rr[0]:+.3f} (p={rr[1]:.4f}, n={len(s)})")

import json
open(f"{_RES}/a9_resumen.json","w").write(json.dumps({
 "real_continuo_r":r_cont[0],"real_umbral_r":r_umb[0],
 "aum_efecto_movil_z_por_hora":float(b),"aum_p":float(p)},indent=2))
print("\nOK indice continuo")
