"""Figuras de la regresión (se guardan en informe_figuras/)."""
import pickle
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[3] / "informe_figuras"
COL = {"Persistencia": "#8a8a8a", "Estacional 24 h": "#bdbdbd", "Ridge": "#e69f00",
       "Lasso": "#f0c36b", "KNN": "#009e73", "SVR (RBF)": "#cc79a7", "Random Forest": "#0072b2"}
HNOM = {1: "15 min", 4: "1 h", 16: "4 h", 96: "24 h"}


def estilo():
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": .25, "figure.dpi": 150})


def fig_error_por_horizonte(t):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for a, met, tit in zip(ax, ["WAPE", "MAE"], ["WAPE (error relativo al consumo total)", "MAE (kWh)"]):
        for m, g in t.groupby("modelo"):
            lw = 2.6 if m == "Random Forest" else 1.4
            a.plot([HNOM[h] for h in g.horizonte], g[met] * (100 if met == "WAPE" else 1),
                   marker="o", ms=4, lw=lw, color=COL[m], label=m)
        a.set_title(tit, fontsize=10); a.set_xlabel("Horizonte de pronóstico")
        a.set_ylabel("%" if met == "WAPE" else "kWh")
    ax[1].legend(fontsize=7.5, frameon=False, loc="upper left")
    fig.suptitle("Error de pronóstico de Usage_kWh según horizonte (test: oct–dic 2018)", fontsize=11)
    fig.tight_layout(); fig.savefig(OUT / "fig_regresion_error_horizonte.png"); plt.close(fig)


def fig_real_vs_pred(p, h=4):
    d = p[h]; f = pd.to_datetime(d["fecha"])
    ini = pd.Timestamp("2018-11-05"); m = (f >= ini) & (f < ini + pd.Timedelta(days=7))
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot(f[m], d["real"][m], color="#333", lw=1.4, label="Real")
    ax.plot(f[m], d["Random Forest"][m], color=COL["Random Forest"], lw=1.4, label="Random Forest")
    ax.plot(f[m], d["Estacional 24 h"][m], color="#bdbdbd", lw=1.0, ls="--", label="Estacional 24 h")
    ax.set_ylabel("Usage_kWh"); ax.legend(frameon=False, ncol=3, loc="upper right")
    ax.set_title(f"Real vs predicho a {HNOM[h]} — semana del 5 al 11 de noviembre 2018")
    fig.tight_layout(); fig.savefig(OUT / "fig_regresion_real_vs_pred.png"); plt.close(fig)


def fig_mape_problema(df):
    y = df["Usage_kWh"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].hist(y[y < 60], bins=60, color="#0072b2"); ax[0].axvline(y.median(), color="#d55e00", lw=1.5)
    ax[0].set_title(f"Usage_kWh: mediana {y.median():.2f}; {100*(y<10).mean():.1f}% bajo 10 kWh", fontsize=10)
    ax[0].set_xlabel("kWh"); ax[0].set_ylabel("Frecuencia")
    cortes = [0.001, 1, 5, 10, 25, 50, 200]
    return fig, ax, cortes


def fig_mape_por_nivel(p, h=4):
    d = p[h]; y = d["real"]; e = np.abs(y - d["Random Forest"])
    bins = [0, 2, 5, 10, 25, 50, 200]; lab = ["0–2", "2–5", "5–10", "10–25", "25–50", ">50"]
    cat = pd.cut(y, bins, labels=lab, include_lowest=True)
    g = pd.DataFrame({"y": y, "e": e, "c": cat})
    mape = g[g.y > 0].groupby("c", observed=True).apply(lambda x: (x.e / x.y).mean() * 100)
    n = g.groupby("c", observed=True).size()
    return mape, n


def fig_mape_completa(df, p, h=4):
    mape, n = fig_mape_por_nivel(p, h)
    y = df["Usage_kWh"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].hist(y[y < 60], bins=60, color="#0072b2"); ax[0].axvline(y.median(), color="#d55e00", lw=1.5)
    ax[0].set_title(f"Distribución: mediana {y.median():.2f} kWh; {100*(y<10).mean():.1f}% bajo 10 kWh", fontsize=10)
    ax[0].set_xlabel("Usage_kWh"); ax[0].set_ylabel("Frecuencia")
    ax[1].bar(mape.index.astype(str), mape.values, color="#0072b2")
    for i, (v, k) in enumerate(zip(mape.values, n.values)):
        ax[1].text(i, v + 2, f"{v:.0f}%\nn={k}", ha="center", fontsize=7.5)
    ax[1].set_title(f"MAPE del Random Forest ({HNOM[h]}) según nivel real de consumo", fontsize=10)
    ax[1].set_xlabel("Consumo real (kWh)"); ax[1].set_ylabel("MAPE %"); ax[1].set_ylim(0, mape.max() * 1.25)
    fig.tight_layout(); fig.savefig(OUT / "fig_regresion_problema_mape.png"); plt.close(fig)
    pd.DataFrame({"MAPE_pct": mape, "n": n}).rename_axis("tramo_kWh").round(2).to_csv(OUT / "mape_por_tramo.csv")
    return mape, n


def fig_importancias(p, h=4):
    imp = pd.Series(p[h]["_importancias"]).sort_values()
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.barh(imp.index, imp.values, color="#0072b2"); ax.set_xlabel("Importancia (Random Forest)")
    ax.set_title(f"Variables más relevantes — pronóstico a {HNOM[h]}", fontsize=10)
    fig.tight_layout(); fig.savefig(OUT / "fig_regresion_importancias.png"); plt.close(fig)
    return imp.sort_values(ascending=False)


if __name__ == "__main__":
    from clustering.preparacion import cargar_dataset_limpio
    estilo()
    t = pd.read_csv(OUT / "regresion_resultados.csv"); p = pickle.load(open(OUT / "_preds.pkl", "rb"))
    df = cargar_dataset_limpio()
    fig_error_por_horizonte(t); fig_real_vs_pred(p)
    print(fig_mape_completa(df, p)); print(fig_importancias(p).round(3))
