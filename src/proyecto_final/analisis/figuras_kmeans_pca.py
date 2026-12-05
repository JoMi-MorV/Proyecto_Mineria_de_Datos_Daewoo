"""Figuras de K-Means, correlaciones y PCA para el informe."""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
from clustering.preparacion import cargar_dataset_limpio, preparar_clasificacion  # noqa: E402
from clustering import jerarquico  # noqa: E402  (agrupación jerárquica de la Tarea 3)
from . import factorial, kmeans  # noqa: E402

OUT = Path(__file__).resolve().parents[3] / "informe_figuras"
COLS = ["Usage_kWh", "Lagging_Current_Reactive.Power_kVarh", "Leading_Current_Reactive_Power_kVarh",
        "Lagging_Current_Power_Factor", "Leading_Current_Power_Factor", "NSM"]
CORTO = ["Usage_kWh", "kVarh_lag", "kVarh_lead", "FP_lag", "FP_lead", "NSM"]
AZ, NA = "#0072b2", "#d55e00"


def main():
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": .25, "figure.dpi": 150})
    df = cargar_dataset_limpio()
    X, y, f = preparar_clasificacion(df)
    sc = StandardScaler().fit(X[(f < "2018-10-01").to_numpy()])
    Xs = pd.DataFrame(sc.transform(X), index=X.index, columns=X.columns)
    mu = jerarquico.tomar_muestra(df, 4000, 42)
    Xm = Xs.loc[mu.index].to_numpy()

    # --- K-Means: codo y silueta
    b = kmeans.barrido_k(Xm)
    b.to_csv(OUT / "kmeans_barrido.csv", index=False)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot(b.k, b.inercia, marker="o", color=AZ); ax[0].set_title("Método del codo (inercia)", fontsize=10)
    ax[1].plot(b.k, b.silueta, marker="o", color=AZ)
    kb = b.loc[b.silueta.idxmax()]
    ax[1].annotate(f"máx. k={int(kb.k)} ({kb.silueta:.3f})", (kb.k, kb.silueta),
                   textcoords="offset points", xytext=(12, 6), fontsize=8.5)
    ax[1].set_title("Coeficiente de silueta", fontsize=10)
    for a in ax: a.set_xlabel("k (número de clusters)")
    fig.tight_layout(); fig.savefig(OUT / "fig_kmeans_codo_silueta.png"); plt.close(fig)

    # --- K-Means vs Ward (tabla ARI) + perfil k=3
    w = jerarquico.ejecutar_jerarquico(Xm, "ward", 4)
    filas = []
    for k in (3, 4):
        km, l = kmeans.ajustar(Xm, k)
        filas.append({"k": k, "silueta": round(float(b.set_index("k").loc[k, "silueta"]), 4),
                      "ARI_vs_Ward(k=4)": round(kmeans.comparar_con(l, w["etiquetas"]), 3),
                      "tamaños": [int(v) for v in sorted(np.bincount(l), reverse=True)]})
        if k == 3:
            perfil = jerarquico.perfil_clusters(mu, l, COLS); perfil.to_csv(OUT / "kmeans_perfil_k3.csv")
            cruce = jerarquico.cruzar_con_categoria(mu, l); cruce.to_csv(OUT / "kmeans_cruce_loadtype_k3.csv")
    pd.DataFrame(filas).to_csv(OUT / "kmeans_vs_ward.csv", index=False)

    # --- Correlaciones Pearson y Spearman
    d = df[COLS]; d.columns = CORTO
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    for a, met in zip(ax, ["pearson", "spearman"]):
        c = d.corr(method=met)
        im = a.imshow(c, cmap="RdBu_r", vmin=-1, vmax=1); a.grid(False)
        a.set_xticks(range(6), CORTO, rotation=45, ha="right"); a.set_yticks(range(6), CORTO)
        for i in range(6):
            for j in range(6):
                a.text(j, i, f"{c.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7.5,
                       color="white" if abs(c.iloc[i, j]) > .6 else "black")
        a.set_title(met.capitalize(), fontsize=10)
        c.round(3).to_csv(OUT / f"correlacion_{met}.csv")
    fig.colorbar(im, ax=ax, shrink=.8); fig.savefig(OUT / "fig_correlaciones.png", bbox_inches="tight"); plt.close(fig)

    # --- PCA: scree y círculo de correlaciones
    dd = df[COLS]
    chi2, gl, p = factorial.bartlett(dd); kmo = factorial.kmo(dd)
    m, cargas = factorial.pca(dd); cargas.index = CORTO
    var = m.explained_variance_ratio_
    pd.DataFrame({"KMO": [kmo], "Bartlett_chi2": [chi2], "gl": [gl], "p": [p]}).to_csv(OUT / "pca_kmo_bartlett.csv", index=False)
    cargas.round(3).to_csv(OUT / "pca_cargas.csv"); pd.Series(var, name="var_explicada").to_csv(OUT / "pca_varianza.csv")
    # --- Niveles adicionales del análisis factorial (determinante, autovalores, comunalidades, varimax)
    pd.DataFrame({"determinante": [factorial.determinante(dd)], "KMO": [kmo],
                  "criterio_KMO": ["aceptable (>= 0,5)" if kmo >= 0.5 else "inaceptable (< 0,5)"]}
                 ).to_csv(OUT / "pca_determinante.csv", index=False)
    pd.Series(factorial.autovalores(dd), index=[f"PC{i+1}" for i in range(6)], name="autovalor"
              ).round(3).to_csv(OUT / "pca_autovalores.csv")
    pd.DataFrame({"2 componentes": factorial.comunalidades(cargas, 2),
                  "3 componentes": factorial.comunalidades(cargas, 3)}).round(3).to_csv(OUT / "pca_comunalidades.csv")
    factorial.varimax(cargas.iloc[:, :3]).round(3).to_csv(OUT / "pca_cargas_varimax.csv")
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].bar(range(1, 7), var * 100, color=AZ); ax[0].plot(range(1, 7), np.cumsum(var) * 100, marker="o", color=NA)
    for i, v in enumerate(np.cumsum(var) * 100): ax[0].text(i + 1, v + 2, f"{v:.0f}%", ha="center", fontsize=8)
    ax[0].set_xlabel("Componente"); ax[0].set_ylabel("% varianza (barras) / acumulada (línea)")
    ax[0].set_title("Scree plot", fontsize=10); ax[0].set_ylim(0, 112)
    t = np.linspace(0, 2 * np.pi, 200); ax[1].plot(np.cos(t), np.sin(t), color="#bbb", lw=.8)
    for n, r in cargas.iterrows():
        ax[1].annotate("", (r.PC1, r.PC2), (0, 0), arrowprops=dict(arrowstyle="->", color=AZ))
        ax[1].text(r.PC1 * 1.08, r.PC2 * 1.08, n, fontsize=8, ha="center")
    ax[1].set_xlim(-1.2, 1.2); ax[1].set_ylim(-1.2, 1.2); ax[1].set_aspect("equal")
    ax[1].set_xlabel(f"PC1 ({var[0]*100:.1f}%)"); ax[1].set_ylabel(f"PC2 ({var[1]*100:.1f}%)")
    ax[1].set_title("Círculo de correlaciones", fontsize=10)
    fig.tight_layout(); fig.savefig(OUT / "fig_pca.png"); plt.close(fig)
    print(pd.read_csv(OUT / "kmeans_vs_ward.csv")); print(perfil); print(cruce)
    from . import figuras_perfiles  # figuras de perfiles K-Means y cargas varimax (a partir de los CSV)
    figuras_perfiles.fig_kmeans_perfiles(); figuras_perfiles.fig_pca_varimax()


if __name__ == "__main__":
    main()
