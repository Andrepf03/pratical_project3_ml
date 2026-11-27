# Bloco 4 - Procurar sósias
# Etapa 8: dada uma cara, devolve as top-k mais parecidas em cada vista
import sys
from functools import lru_cache

import matplotlib.pyplot as plt
import numpy as np
from sklearn.neighbors import NearestNeighbors

from clustering import VIEWS
from features import load_view
from preprocessing import OUT_DIR, load_faces

TOP_K = 5
PANEL_DIR = OUT_DIR / "lookalikes"


@lru_cache(maxsize=None)
def get_index(view):
    # Galeria = imagens limpas; distância euclidiana (a mesma do K-Means)
    return NearestNeighbors().fit(load_view(view, "clean"))


@lru_cache(maxsize=None)
def get_matrix(view, split):
    return load_view(view, split)


@lru_cache(maxsize=None)
def get_faces(split):
    return load_faces(split)


def search(query_idx, view, split="clean", k=TOP_K):
    # Devolve os índices (na galeria limpa) e as distâncias das k caras mais parecidas
    q = get_matrix(view, split)[query_idx:query_idx + 1]
    extra = 1 if split == "clean" else 0          # a consulta está na galeria
    dist, idx = get_index(view).kneighbors(q, n_neighbors=k + extra)
    dist, idx = dist[0], idx[0]
    if split == "clean":                          # retirar a própria consulta
        keep = idx != query_idx
        dist, idx = dist[keep][:k], idx[keep][:k]
    return idx, dist


def search_all_views(query_idx, split="clean", k=TOP_K, views=VIEWS):
    return {view: search(query_idx, view, split, k) for view in views}


def plot_panel(query_idx, split="clean", k=TOP_K, views=VIEWS, out_path=None):
    # Uma linha por vista: consulta + k vizinhos (com condição e distância)
    results = search_all_views(query_idx, split, k, views)
    query = get_faces(split)
    gallery = get_faces("clean")
    fig, axes = plt.subplots(len(views), k + 1, figsize=(1.6 * (k + 1), 1.75 * len(views)))
    for row, view in enumerate(views):
        idx, dist = results[view]
        axes[row, 0].imshow(query["images_color"][query_idx])
        axes[row, 0].set_title(f"consulta (cond {query['condition'][query_idx]})", fontsize=7)
        axes[row, 0].text(-12, 64, view, ha="right", va="center", fontsize=8)
        for col, (i, d) in enumerate(zip(idx, dist), start=1):
            axes[row, col].imshow(gallery["images_color"][i])
            axes[row, col].set_title(f"cond {gallery['condition'][i]} | d={d:.2f}", fontsize=7)
    for ax in axes.flat:
        ax.axis("off")
    fig.tight_layout()
    out_path = out_path or PANEL_DIR / f"lookalike_{split}_q{query_idx}.png"
    fig.savefig(out_path, dpi=100)
    plt.close(fig)
    print(f"Painel guardado em {out_path}")
    return results


if __name__ == "__main__":
    PANEL_DIR.mkdir(parents=True, exist_ok=True)
    # Ex.: "python src\lookalike_search.py 10 500" usa as consultas 10 e 500;
    # sem nada, escolhe 3 caras limpas ao acaso (semente fixa)
    n_clean = len(get_faces("clean")["condition"])
    if sys.argv[1:]:
        queries = [int(a) for a in sys.argv[1:]]
    else:
        queries = np.random.default_rng(1).choice(n_clean, 3, replace=False).tolist()
    for q in queries:
        results = plot_panel(q)
        print(f"Consulta {q}:")
        for view, (idx, dist) in results.items():
            print(f"  {view:13s} -> {idx.tolist()}")