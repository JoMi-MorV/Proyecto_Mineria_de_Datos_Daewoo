"""Resultados de clasificacion del informe, guardados en CSV (trazabilidad).

Reproduce SIN modificar los modulos de las Tareas 4 y 5 (solo los importa):
  modelos_loadtype.csv     Tabla 6  modelos de Load_Type a 1 h y lineas base
  ablacion_rf.csv          Tabla 7  ablacion del Random Forest por grupo de variables
  validacion_kernels.csv   Tabla 8  F1 de los kernels de SVM (CV estratificada, CV temporal, prueba)

Hiperparametros fijos: son los que eligio la busqueda con validacion cruzada temporal
de las Tareas 4 y 5 (celdas 6.1 y 7.1 de Tarea_4_MD.ipynb). Dejarlos fijos evita repetir
la busqueda y hace el resultado reproducible.

Uso:  from proyecto_final.analisis import resultados_clasificacion as rc
      rc.main()                 # todo (la CV de los SVM tarda unos minutos)
      rc.main(con_svm=False)    # solo Tablas 6 y 7
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
from modelos_aprendizaje import (adaboost as ab, arbol_decision as ad,  # noqa: E402
                                 preparacion as prep, pronostico as pr,
                                 random_forest as rf, redes_bayesianas as rb)
from SVM_CV import datos as sv_datos, modelos_svm as ms, validacion_cruzada as vc  # noqa: E402

OUT = Path(__file__).resolve().parents[3] / "informe_figuras"
HORIZONTE = 4  # 4 pasos de 15 min = 1 hora
PARAMS_RF = {"max_depth": None, "max_features": 0.5, "min_samples_leaf": 5, "n_estimators": 200}
PARAMS_AB = {"max_depth": 3, "learning_rate": 0.5, "n_estimators": 200}
K_FOLDS = 5


def tablas_6_y_7():
    df = prep.cargar_dataset_limpio()
    X_tr, X_te, y_tr, y_te, info = pr.preparar_pronostico(df, horizonte=HORIZONTE)
    modelos = {
        "Árbol (Gini, prof. 5)": ad.entrenar_arbol("gini", X_tr, y_tr, max_depth=5),
        "Random Forest": rf.entrenar_random_forest(X_tr, y_tr, **PARAMS_RF),
        "AdaBoost": ab.entrenar_adaboost(X_tr, y_tr, **PARAMS_AB),
        "Red bayesiana": rb.RedBayesiana("aprendida", n_bins=3, max_indegree=4,
                                         alpha=1.0).fit(X_tr, y_tr),
        **pr.lineas_base(X_tr, y_tr),
    }
    tabla6, _ = pr.comparar_modelos(modelos, X_tr, X_te, y_tr, y_te)
    tabla6.round(6).to_csv(OUT / "modelos_loadtype.csv")
    tabla7 = pr.ablacion_grupos(X_tr, X_te, y_tr, y_te, info["grupos"], params_rf=PARAMS_RF)
    tabla7.round(6).to_csv(OUT / "ablacion_rf.csv")
    return tabla6, tabla7


def tabla_8():
    df = sv_datos.cargar_dataset_limpio()
    X_tr, X_te, y_tr, y_te, _ = sv_datos.construir_problema(df, horizonte=HORIZONTE)
    tabla_ho, _, _ = ms.comparar_kernels_holdout(X_tr, X_te, y_tr, y_te)
    med_e, des_e, _ = vc.comparar_kernels_cv(X_tr, y_tr, esquema="estratificado", k=K_FOLDS)
    med_t, des_t, _ = vc.comparar_kernels_cv(X_tr, y_tr, esquema="temporal", k=K_FOLDS)
    t = pd.DataFrame({
        "F1_CV_estratificada": med_e["F1"], "F1_CV_estratificada_desv": des_e["F1"],
        "F1_CV_temporal": med_t["F1"], "F1_CV_temporal_desv": des_t["F1"],
        "F1_prueba": tabla_ho["F1"], "AUC_prueba": tabla_ho["AUC"],
        "Recall_prueba": tabla_ho["Recall"], "Precision_prueba": tabla_ho["Precision"],
    })
    t.index.name = "Kernel"
    t.round(6).to_csv(OUT / "validacion_kernels.csv")
    return t


def main(con_svm: bool = True):
    warnings.filterwarnings("ignore")
    t6, t7 = tablas_6_y_7()
    print(t6.round(3)); print(t7.round(3))
    if con_svm:
        print(tabla_8().round(3))


if __name__ == "__main__":
    main()
