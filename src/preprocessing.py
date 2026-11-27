# Bloco 1 - Preparar as imagens
# Etapa 1: ler imagens, separar limpas/tapadas, detetar e recortar a cara
# Etapa 2: redimensionar, normalizar, criar cinzento/cores e guardar matrizes
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "AR_jpg"
OUT_DIR = ROOT / "outputs"
HIDDEN_DIR = OUT_DIR / "hidden"   # rótulos: só se abrem no Bloco 5

# Condições com óculos de sol (8-10, 21-23) ou cachecol (11-13, 24-26)
OCCLUDED_CONDITIONS = set(range(8, 14)) | set(range(21, 27))
EXCLUDED_PREFIXES = ("w-006-",)  # só tem 1 foto
MARGIN = 0.10        # margem à volta da caixa do detetor (10% de cada lado)
DETECT_SCALE = 0.5   # deteta numa imagem reduzida a metade (mais rápido)
IMG_SIZE = 128       # tamanho das caras guardadas (HOG e ResNet)
PIXEL_SIZE = 64      # tamanho usado para os píxeis brutos / PCA


# ---------- Etapa 1: ler, separar e recortar ----------

def get_condition(filename):
    # "m-001-12.raw.jpg" -> 12 (só a condição, nunca a identidade)
    return int(Path(filename).name.split("-")[2].split(".")[0])


def list_images(data_dir=DATA_DIR):
    paths = [p for p in data_dir.rglob("*.jpg")
             if "__MACOSX" not in p.parts
             and not p.name.startswith("._")
             and not p.name.startswith(EXCLUDED_PREFIXES)]
    return sorted(paths)

def relink_files(index):
    # O CSV pode ter caminhos de outra estrutura de pastas: procurar cada foto pelo nome
    found = {p.name: p.relative_to(DATA_DIR).as_posix() for p in list_images()}
    index = index.copy()
    index["file"] = index["file"].map(lambda f: found[Path(f).name])
    return index


def build_index(paths):
    # Tabela com uma linha por imagem: ficheiro, condição e se está tapada
    rows = []
    for p in paths:
        cond = get_condition(p.name)
        rows.append({"file": p.relative_to(DATA_DIR).as_posix(),
                     "condition": cond,
                     "occluded": cond in OCCLUDED_CONDITIONS})
    return pd.DataFrame(rows)


def load_detector():
    haar = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(str(haar))
    if detector.empty():
        raise RuntimeError("Detetor Haar não carregou (usa opencv-python<5)")
    return detector


def detect_face(img_bgr, detector):
    # Devolve a maior cara encontrada (x, y, w, h) ou None se falhar
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, None, fx=DETECT_SCALE, fy=DETECT_SCALE)
    faces = detector.detectMultiScale(small, scaleFactor=1.1,
                                      minNeighbors=5, minSize=(60, 60))
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    return tuple(int(v / DETECT_SCALE) for v in (x, y, w, h))


def find_faces(index, detector):
    # Passo 1: tentar detetar a cara em todas as imagens
    boxes, detected = [], []
    for i, file in enumerate(index["file"]):
        img = cv2.imread(str(DATA_DIR / file))
        box = detect_face(img, detector)
        detected.append(box is not None)
        boxes.append(box if box is not None else (np.nan,) * 4)
        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{len(index)} imagens processadas")

    index = index.copy()
    index[["x", "y", "w", "h"]] = boxes
    index["detected"] = detected

    # Passo 2: nas falhas, usar a caixa mediana das deteções (recorte fixo)
    fallback = index.loc[index["detected"], ["x", "y", "w", "h"]].median().round()
    index.loc[~index["detected"], ["x", "y", "w", "h"]] = fallback.values
    index[["x", "y", "w", "h"]] = index[["x", "y", "w", "h"]].astype(int)
    return index, fallback.astype(int).tolist()


def load_face(file, box, margin=MARGIN):
    # Lê a imagem e recorta a cara com uma pequena margem (devolve BGR)
    img = cv2.imread(str(DATA_DIR / file))
    x, y, w, h = box
    dx, dy = int(w * margin), int(h * margin)
    H, W = img.shape[:2]
    x0, y0 = max(0, x - dx), max(0, y - dy)
    x1, y1 = min(W, x + w + dx), min(H, y + h + dy)
    return img[y0:y1, x0:x1]


def save_grid(rows, title, out_path, n=24, seed=42):
    # Grelha de recortes para confirmar visualmente (sem mostrar identidades)
    if len(rows) == 0:
        print(f"Sem imagens para: {title}")
        return
    rows = rows.sample(min(n, len(rows)), random_state=seed)
    fig, axes = plt.subplots(4, 6, figsize=(12, 8.5))
    for ax in axes.flat:
        ax.axis("off")
    for ax, (_, r) in zip(axes.flat, rows.iterrows()):
        face = load_face(r["file"], (r["x"], r["y"], r["w"], r["h"]))
        ax.imshow(cv2.cvtColor(cv2.resize(face, (128, 128)), cv2.COLOR_BGR2RGB))
        label = f"cond {r['condition']}" + ("" if r["detected"] else " (recurso)")
        ax.set_title(label, fontsize=9, color="black" if r["detected"] else "red")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=100)
    plt.close(fig)
    print(f"Grelha guardada em {out_path}")


def run_step1():
    index = build_index(list_images())
    print(f"Imagens: {len(index)} | limpas: {(~index['occluded']).sum()} "
          f"| tapadas: {index['occluded'].sum()}")

    print("A detetar caras (demora alguns minutos)...")
    index, fallback = find_faces(index, load_detector())
    print(f"Caixa de recurso (x, y, w, h): {fallback}")

    # Guardar as caixas de todas as imagens e a lista de falhas
    index.to_csv(OUT_DIR / "face_boxes.csv", index=False)
    failures = index[~index["detected"]]
    failures[["file", "condition", "occluded"]].to_csv(
        OUT_DIR / "detection_failures.csv", index=False)

    print(f"\nFalhas: {len(failures)} de {len(index)} "
          f"({100 * len(failures) / len(index):.1f}%)")
    print(f"  em limpas: {(~failures['occluded']).sum()} "
          f"| em tapadas: {failures['occluded'].sum()}")
    print("Falhas por condição:")
    print(failures["condition"].value_counts().sort_index().to_string())

    save_grid(index, "Amostra de recortes", OUT_DIR / "crops_sample.png")
    save_grid(failures, "Imagens onde o detetor falhou (recorte de recurso)",
              OUT_DIR / "crops_failures.png")
    return index


# ---------- Etapa 2: tamanho, intensidade, cinzento/cores ----------

def get_person(filename):
    # "m-001-12.raw.jpg" -> "m-001" (identidade: só para a avaliação final)
    parts = Path(filename).name.split("-")
    return f"{parts[0]}-{int(parts[1]):03d}"


def normalize_intensity(images):
    # Cada imagem passa a vetor com média 0 e desvio 1 (corrige brilho/contraste)
    X = images.reshape(len(images), -1).astype(np.float32) / 255.0
    X -= X.mean(axis=1, keepdims=True)
    X /= X.std(axis=1, keepdims=True) + 1e-8
    return X


def build_arrays(index):
    # Recorta todas as caras, redimensiona e cria a versão a cores e a cinzento
    color, gray = [], []
    for r in index.itertuples():
        face = load_face(r.file, (r.x, r.y, r.w, r.h))
        face = cv2.resize(face, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
        color.append(cv2.cvtColor(face, cv2.COLOR_BGR2RGB))
        gray.append(cv2.cvtColor(face, cv2.COLOR_BGR2GRAY))
    return np.stack(color), np.stack(gray)


def make_pixel_features(images, size=PIXEL_SIZE):
    # Matriz de píxeis brutos: reduz para 64x64, normaliza e "achata" em linhas
    small = np.stack([cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)
                      for im in images])
    return normalize_intensity(small)


def save_split(index, name):
    color, gray = build_arrays(index)
    X_color, X_gray = make_pixel_features(color), make_pixel_features(gray)

    # Ficheiro de trabalho: imagens e matrizes, SEM nomes de ficheiro
    np.savez(OUT_DIR / f"faces_{name}.npz",
             images_color=color, images_gray=gray,
             X_color=X_color, X_gray=X_gray,
             condition=index["condition"].to_numpy(),
             detected=index["detected"].to_numpy())

    # Rótulos à parte (mesma ordem das linhas), só para o Bloco 5
    labels = pd.DataFrame({"file": index["file"],
                           "person": index["file"].map(get_person)})
    labels.to_csv(HIDDEN_DIR / f"labels_{name}.csv", index=False)

    print(f"faces_{name}.npz: images_color {color.shape}, images_gray {gray.shape}, "
          f"X_color {X_color.shape}, X_gray {X_gray.shape}")
    print(f"  verificação: média {X_gray.mean():.3f}, "
          f"desvio {X_gray.std(axis=1).mean():.3f}")


def run_step2(index):
    HIDDEN_DIR.mkdir(exist_ok=True)
    clean = index[~index["occluded"]].reset_index(drop=True)
    occluded = index[index["occluded"]].reset_index(drop=True)
    print("A criar matrizes das imagens limpas...")
    save_split(clean, "clean")
    print("A criar matrizes das imagens tapadas...")
    save_split(occluded, "occluded")


def load_faces(name="clean"):
    # Usado nos outros módulos: devolve as imagens e matrizes (sem rótulos)
    return dict(np.load(OUT_DIR / f"faces_{name}.npz"))


if __name__ == "__main__":
    OUT_DIR.mkdir(exist_ok=True)
    boxes_csv = OUT_DIR / "face_boxes.csv"
    if boxes_csv.exists():
        print("Etapa 1 já feita: a ler outputs/face_boxes.csv")
        index = relink_files(pd.read_csv(boxes_csv))
    else:
        index = run_step1()
    run_step2(index)