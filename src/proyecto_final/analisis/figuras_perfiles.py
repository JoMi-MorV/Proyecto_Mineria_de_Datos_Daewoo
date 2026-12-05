"""Figuras 'de resultados' construidas solo a partir de los CSV de informe_figuras/.

Genera:
  fig_kmeans_perfiles.png   perfil de los 3 grupos de K-Means + composicion de Load_Type
  fig_pca_varimax.png       cargas de los 3 factores tras la rotacion varimax
Requiere haber corrido antes figuras_kmeans_pca.py (produce los CSV).
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[3] / "informe_figuras"
AZUL = ["#cfe3f3", "#4c96cc", "#0b4f8a"]


def fig_kmeans_perfiles():
    p = pd.read_csv(OUT / "kmeans_perfil_k3.csv").set_index("cluster")
    cr = pd.read_csv(OUT / "kmeans_cruce_loadtype_k3.csv", index_col=0)
    cols = {"Usage_kWh": "Consumo (kWh)",
            "Lagging_Current_Reactive.Power_kVarh": "Reactiva\ninductiva\n(kVarh)",
            "Leading_Current_Reactive_Power_kVarh": "Reactiva\ncapacitiva\n(kVarh)",
            "Lagging_Current_Power_Factor": "FP inductivo (%)",
            "Leading_Current_Power_Factor": "FP capacitivo (%)"}
    t = p[list(cols)].rename(columns=cols)
    t["Hora media (h)"] = p["NSM"] / 3600
    z = (t - t.min()) / (t.max() - t.min())
    nombres = [f"Grupo {i}\n({p.loc[i, '%'] + 1e-9:.1f} %)" for i in t.index]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.6), gridspec_kw={"width_ratios": [1.5, 1]})
    a.imshow(z.values, cmap="Blues", vmin=0, vmax=1.15, aspect="auto")
    a.set_xticks(range(t.shape[1]), [c.replace(" (", "\n(") if "\n" not in c else c for c in t.columns], fontsize=7.5)
    a.set_yticks(range(3), nombres, fontsize=8.5)
    for i in range(3):
        for j in range(t.shape[1]):
            v = t.values[i, j]
            a.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=9,
                   color="white" if z.values[i, j] > .6 else "#222")
    a.set_title("Perfil medio de cada grupo (color = nivel relativo por variable)", fontsize=9)
    a.tick_params(length=0)
    for s in a.spines.values():
        s.set_visible(False)
    orden = [("Light_Load", "Liviana"), ("Medium_Load", "Media"), ("Maximum_Load", "Máxima")]
    izq = np.zeros(3)
    for (c, lab), col in zip(orden, AZUL):
        v = cr[c].values
        b.barh(range(3), v, left=izq, color=col, label=lab, edgecolor="white", height=.6)
        for i in range(3):
            if v[i] >= 6:
                b.text(izq[i] + v[i] / 2, i, f"{v[i]:.0f}%", ha="center", va="center", fontsize=8.5,
                       color="white" if col != AZUL[0] else "#222")
        izq += v
    b.set_yticks(range(3), [f"Grupo {i}" for i in cr.index], fontsize=8.5)
    b.invert_yaxis(); b.set_xlim(0, 100)
    b.set_xlabel("% de registros del grupo", fontsize=8)
    b.set_title("Composición según Load_Type", fontsize=9)
    b.legend(ncol=3, fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.2))
    for s in ("top", "right"):
        b.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "fig_kmeans_perfiles.png", dpi=170)
    plt.close(fig)


def fig_pca_varimax():
    c = pd.read_csv(OUT / "pca_cargas_varimax.csv", index_col=0)
    nom = {"Usage_kWh": "Consumo", "kVarh_lag": "Reactiva inductiva", "kVarh_lead": "Reactiva capacitiva",
           "FP_lag": "FP inductivo", "FP_lead": "FP capacitivo", "NSM": "NSM (hora)"}
    c = c.rename(index=nom)
    eti = ["F1\nbalance reactivo\ncapacitivo", "F2\nnivel de\nactividad", "F3\nreloj"]
    fig, ax = plt.subplots(figsize=(6.3, 3.4))
    im = ax.imshow(c.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(3), eti, fontsize=8)
    ax.set_yticks(range(len(c)), c.index, fontsize=8.5)
    for i in range(c.shape[0]):
        for j in range(3):
            v = c.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9,
                    fontweight="bold" if abs(v) >= .6 else "normal",
                    color="white" if abs(v) > .6 else "#222")
    fig.colorbar(im, ax=ax, fraction=.04, pad=.03, label="carga")
    ax.set_title("Cargas tras rotación varimax (negrita: |carga| ≥ 0,6)", fontsize=9)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "fig_pca_varimax.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    fig_kmeans_perfiles()
    fig_pca_varimax()
    print("figuras de perfiles y varimax generadas en", OUT)
