# Bloco 3 - Agrupar sem rótulos
# Etapa 6: K-Means em cada vista, para vários k, avaliado com silhouette
# Etapa 7: HDBSCAN em cada vista, com vários parâmetros
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.metrics import silhouette_score

from features import load_view
from preprocessing import OUT_DIR

CLUSTER_DIR = OUT_DIR / "clusters"
FAMILIES = ("pixels", "pca", "hog", "resnet", "tcvae")
VIEWS = [f"{f}_{m}" for f in FAMILIES for m in ("gray", "color")]
K_VALUES = [50, 100, 135, 150]

# HDBSCAN: tamanho mínimo de grupo e forma de escolher os grupos
MIN_CLUSTER_SIZES = [3, 5, 7, 10]
SELECTION_METHODS = ["eom", "leaf"]


def save_labels(name, labels):
    np.save(CLUSTER_DIR / f"{name}.npy", labels)


def load_labels(name):
    # Grupo de cada foto (ex.: "kmeans_resnet_color_k135"); -1 = ruído
    return np.load(CLUSTER_DIR / f"{name}.npy")


def view_style(view):
    # Cor por família de vista; cinzento a cheio, cores a tracejado
    colors = dict(zip(FAMILIES, plt.cm.tab10.colors))
    family, mode = view.split("_")
    return dict(color=colors[family], ls="-" if mode == "gray" else "--", marker="o")


# ---------- Etapa 6: K-Means ----------

def run_kmeans(X, k):
    km = KMeans(n_clusters=k, n_init=10, random_state=0)
    labels = km.fit_predict(X)
    return labels, km.inertia_


def plot_silhouette(df):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for view in VIEWS:
        d = df[df["view"] == view]
        ax.plot(d["k"], d["silhouette"], label=view, **view_style(view))
    ax.set_xlabel("k (número de grupos)")
    ax.set_ylabel("silhouette")
    ax.set_xticks(K_VALUES)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "kmeans_silhouette.png", dpi=100)
    plt.close(fig)
    print(f"Figura guardada em {OUT_DIR / 'kmeans_silhouette.png'}")


def run_step6():
    rows = []
    for view in VIEWS:
        X = load_view(view, "clean")
        for k in K_VALUES:
            start = time.time()
            labels, inertia = run_kmeans(X, k)
            sil = silhouette_score(X, labels)
            save_labels(f"kmeans_{view}_k{k}", labels)
            sizes = np.bincount(labels)
            rows.append(dict(view=view, k=k, silhouette=sil, inertia=inertia,
                             min_size=sizes.min(), max_size=sizes.max()))
            print(f"{view:13s} k={k:3d} | silhouette {sil:6.3f} | grupos de "
                  f"{sizes.min():3d} a {sizes.max():3d} fotos | {time.time() - start:4.0f}s")

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "kmeans_results.csv", index=False)
    print("\nSilhouette (linhas = vista, colunas = k):")
    print(df.pivot(index="view", columns="k", values="silhouette")
            .loc[VIEWS].round(3).to_string())
    plot_silhouette(df)


# ---------- Etapa 7: HDBSCAN ----------

def run_hdbscan(X, min_cluster_size, method):
    model = HDBSCAN(min_cluster_size=min_cluster_size,
                    cluster_selection_method=method, copy=True)
    return model.fit_predict(X)


def summarize(X, labels):
    # Nº de grupos, fração de ruído, maior grupo e silhouette (sem o ruído)
    mask = labels >= 0
    n_clusters = len(np.unique(labels[mask]))
    noise = 1 - mask.mean()
    biggest = np.bincount(labels[mask]).max() if n_clusters else 0
    sil = silhouette_score(X[mask], labels[mask]) if n_clusters >= 2 else np.nan
    return n_clusters, noise, biggest, sil


def plot_hdbscan(df):
    # Linha de cima: nº de grupos | linha de baixo: % de ruído
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    for col, method in enumerate(SELECTION_METHODS):
        for view in VIEWS:
            d = df[(df["view"] == view) & (df["method"] == method)]
            axes[0, col].plot(d["min_cluster_size"], d["n_clusters"],
                              label=view, **view_style(view))
            axes[1, col].plot(d["min_cluster_size"], 100 * d["noise"],
                              **view_style(view))
        axes[0, col].set_title(f"método '{method}'")
        axes[0, col].axhline(135, color="gray", ls=":")   # nº de pessoas (referência)
        axes[1, col].set_xlabel("min_cluster_size")
        axes[1, col].set_xticks(MIN_CLUSTER_SIZES)
    axes[0, 0].set_ylabel("número de grupos")
    axes[1, 0].set_ylabel("% de fotos como ruído")
    axes[0, 1].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "hdbscan_params.png", dpi=100)
    plt.close(fig)
    print(f"Figura guardada em {OUT_DIR / 'hdbscan_params.png'}")


def run_step7():
    rows = []
    for view in VIEWS:
        X = load_view(view, "clean")
        for method in SELECTION_METHODS:
            for mcs in MIN_CLUSTER_SIZES:
                labels = run_hdbscan(X, mcs, method)
                save_labels(f"hdbscan_{view}_{method}_mcs{mcs}", labels)
                n, noise, biggest, sil = summarize(X, labels)
                rows.append(dict(view=view, method=method, min_cluster_size=mcs,
                                 n_clusters=n, noise=noise, max_size=biggest,
                                 silhouette=sil))
                print(f"{view:13s} {method:4s} mcs={mcs:2d} | {n:3d} grupos | "
                      f"ruído {100 * noise:5.1f}% | maior grupo {biggest:4d} | "
                      f"silhouette {sil:6.3f}")

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "hdbscan_results.csv", index=False)
    for value, label in [("n_clusters", "Número de grupos"), ("noise", "Fração de ruído")]:
        table = df.pivot(index="view", columns=["method", "min_cluster_size"], values=value)
        print(f"\n{label} (colunas = método, min_cluster_size):")
        print(table.loc[VIEWS].round(2).to_string())
    plot_hdbscan(df)


STEPS = {"kmeans": run_step6, "hdbscan": run_step7}

if __name__ == "__main__":
    CLUSTER_DIR.mkdir(parents=True, exist_ok=True)
    # Ex.: "python src\clustering.py hdbscan"; sem nada corre tudo
    chosen = sys.argv[1:] or list(STEPS)
    for step in chosen:
        print(f"\n=== {step} ===")
        STEPS[step]()