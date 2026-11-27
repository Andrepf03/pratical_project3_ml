# Bloco 2 - Extrair as "vistas" das caras
# Etapa 3: píxeis brutos e PCA/eigenfaces
# Etapa 4: HOG (arestas/textura)
# Etapa 5: ResNet-50 pré-treinada (representação latente)
# Etapa 5b: beta-TCVAE (representação desentrelaçada, treinada sem rótulos)
import math
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from skimage.feature import hog
from sklearn.decomposition import PCA
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision.models import ResNet50_Weights, resnet50

from preprocessing import OUT_DIR, PIXEL_SIZE, load_faces

FEAT_DIR = OUT_DIR / "features"
PCA_VARIANCE = 0.95   # guardar componentes que explicam 95% da variação

# Parâmetros clássicos do HOG
HOG_PARAMS = dict(orientations=9, pixels_per_cell=(16, 16),
                  cells_per_block=(2, 2), block_norm="L2-Hys")

# Formato de entrada da ResNet (igual ao do treino no ImageNet)
RESNET_SIZE = 224
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

# Parâmetros do beta-TCVAE
TCVAE_SIZE = 64        # caras de 64x64
TCVAE_LATENT = 32      # tamanho do vetor latente
TCVAE_BETA = 6.0       # peso da total correlation (valor do artigo original)
TCVAE_EPOCHS = 200
TCVAE_BATCH = 128
TCVAE_LR = 5e-4
ACTIVE_KL = 0.1        # abaixo disto, um número latente "não guarda nada"
LOG_2PI = math.log(2 * math.pi)


def save_view(name, split, X):
    np.save(FEAT_DIR / f"{name}_{split}.npy", X.astype(np.float32))


def load_view(name, split="clean"):
    # Devolve a matriz de uma vista (uma linha por imagem)
    if name.startswith("pixels_"):            # pixels_gray / pixels_color
        return load_faces(split)["X_" + name.split("_")[1]]
    return np.load(FEAT_DIR / f"{name}_{split}.npy")


def get_device():
    # GPU se existir, senão CPU
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------- Etapa 3: PCA / eigenfaces ----------

def to_image(vec, color):
    # Converte um vetor numa imagem visível (escala entre 0 e 1)
    shape = (PIXEL_SIZE, PIXEL_SIZE, 3) if color else (PIXEL_SIZE, PIXEL_SIZE)
    img = vec.reshape(shape)
    return (img - img.min()) / (img.max() - img.min() + 1e-8)


def run_pca(mode, clean, occluded):
    # Aprende o PCA só nas limpas; as tapadas são apenas projetadas
    pca = PCA(n_components=PCA_VARIANCE, svd_solver="full", random_state=0)
    Z_clean = pca.fit_transform(clean[f"X_{mode}"])
    Z_occ = pca.transform(occluded[f"X_{mode}"])
    save_view(f"pca_{mode}", "clean", Z_clean)
    save_view(f"pca_{mode}", "occluded", Z_occ)

    first3 = pca.explained_variance_ratio_[:3]
    print(f"PCA {mode}: {clean[f'X_{mode}'].shape[1]} -> {pca.n_components_} "
          f"componentes (95% da variação)")
    print(f"  variação das 3 primeiras: "
          + ", ".join(f"{100 * v:.1f}%" for v in first3))
    return pca


def plot_eigenfaces(pcas, n=8):
    # Linha 1: cinzento | Linha 2: cores. Cara média + primeiras eigenfaces
    fig, axes = plt.subplots(len(pcas), n + 1, figsize=(2 * (n + 1), 2.3 * len(pcas)))
    for row, (mode, pca) in enumerate(pcas.items()):
        color = mode == "color"
        vectors = [pca.mean_] + list(pca.components_[:n])
        titles = [f"cara média ({mode})"] + [f"eigenface {i + 1}" for i in range(n)]
        for ax, v, t in zip(axes[row], vectors, titles):
            ax.imshow(to_image(v, color), cmap=None if color else "gray")
            ax.set_title(t, fontsize=9)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "eigenfaces.png", dpi=100)
    plt.close(fig)
    print(f"Figura guardada em {OUT_DIR / 'eigenfaces.png'}")


def plot_variance(pcas):
    # Variação acumulada: justifica o número de componentes escolhido
    fig, ax = plt.subplots(figsize=(6, 4))
    for mode, pca in pcas.items():
        cum = np.cumsum(pca.explained_variance_ratio_)
        ax.plot(range(1, len(cum) + 1), cum, label=f"{mode} ({pca.n_components_} comp.)")
    ax.axhline(PCA_VARIANCE, ls="--", color="gray")
    ax.set_xlabel("número de componentes")
    ax.set_ylabel("variação explicada (acumulada)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "pca_variance.png", dpi=100)
    plt.close(fig)
    print(f"Figura guardada em {OUT_DIR / 'pca_variance.png'}")


def run_step3():
    clean, occluded = load_faces("clean"), load_faces("occluded")
    print(f"Píxeis cinzento: {clean['X_gray'].shape} | "
          f"píxeis cores: {clean['X_color'].shape}")
    pcas = {mode: run_pca(mode, clean, occluded) for mode in ("gray", "color")}
    plot_eigenfaces(pcas)
    plot_variance(pcas)


# ---------- Etapa 4: HOG ----------

def hog_features(images, color):
    # Um vetor HOG por imagem (a cores: usa o canal com a aresta mais forte)
    axis = -1 if color else None
    return np.stack([hog(im, channel_axis=axis, **HOG_PARAMS) for im in images])


def plot_hog_examples(images_gray, n=4, seed=0):
    # Mostra algumas caras ao lado do desenho das suas arestas (HOG)
    idx = np.random.default_rng(seed).choice(len(images_gray), n, replace=False)
    fig, axes = plt.subplots(2, n, figsize=(2.5 * n, 5))
    for col, i in enumerate(idx):
        _, hog_img = hog(images_gray[i], visualize=True, **HOG_PARAMS)
        axes[0, col].imshow(images_gray[i], cmap="gray")
        axes[1, col].imshow(hog_img, cmap="gray")
        axes[0, col].set_title("cara", fontsize=9)
        axes[1, col].set_title("HOG", fontsize=9)
    for ax in axes.flat:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "hog_examples.png", dpi=100)
    plt.close(fig)
    print(f"Figura guardada em {OUT_DIR / 'hog_examples.png'}")


def run_step4():
    for split in ("clean", "occluded"):
        faces = load_faces(split)
        for mode in ("gray", "color"):
            X = hog_features(faces[f"images_{mode}"], color=(mode == "color"))
            save_view(f"hog_{mode}", split, X)
            print(f"HOG {mode} ({split}): {X.shape}")
    plot_hog_examples(load_faces("clean")["images_gray"])


# ---------- Etapa 5: ResNet-50 ----------

def load_resnet(device):
    # ResNet-50 treinada no ImageNet, sem a última camada (a que classifica)
    model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    model.fc = torch.nn.Identity()
    return model.eval().to(device)


@torch.no_grad()
def resnet_features(model, images, device, batch_size=64):
    # Passa as caras pela rede, aos grupos, e devolve um vetor de 2048 por cara
    feats = []
    for start in range(0, len(images), batch_size):
        x = torch.from_numpy(images[start:start + batch_size]).float() / 255.0
        if x.ndim == 3:                       # cinzento: copia para 3 canais
            x = x.unsqueeze(1).repeat(1, 3, 1, 1)
        else:                                 # cores: (N, H, W, 3) -> (N, 3, H, W)
            x = x.permute(0, 3, 1, 2)
        x = F.interpolate(x, size=RESNET_SIZE, mode="bilinear", align_corners=False)
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
        f = model(x.to(device))
        feats.append(F.normalize(f, dim=1).cpu().numpy())   # vetor com tamanho 1
    return np.concatenate(feats)


def run_step5():
    device = get_device()
    print(f"Dispositivo: {device}")
    model = load_resnet(device)
    for split in ("clean", "occluded"):
        faces = load_faces(split)
        for mode in ("gray", "color"):
            X = resnet_features(model, faces[f"images_{mode}"], device)
            save_view(f"resnet_{mode}", split, X)
            print(f"ResNet {mode} ({split}): {X.shape}")


# ---------- Etapa 5b: beta-TCVAE ----------

class TCVAE(nn.Module):
    # Codificador: cara 64x64 -> 32 médias + 32 variâncias
    # Descodificador: 32 números -> cara 64x64
    def __init__(self, channels, latent=TCVAE_LATENT):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(channels, 32, 4, 2, 1), nn.ReLU(),   # 32x32
            nn.Conv2d(32, 32, 4, 2, 1), nn.ReLU(),         # 16x16
            nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(),         # 8x8
            nn.Conv2d(64, 64, 4, 2, 1), nn.ReLU(),         # 4x4
            nn.Flatten(), nn.Linear(64 * 4 * 4, 256), nn.ReLU(),
            nn.Linear(256, 2 * latent))
        self.decoder = nn.Sequential(
            nn.Linear(latent, 256), nn.ReLU(),
            nn.Linear(256, 64 * 4 * 4), nn.ReLU(),
            nn.Unflatten(1, (64, 4, 4)),
            nn.ConvTranspose2d(64, 64, 4, 2, 1), nn.ReLU(),   # 8x8
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(),   # 16x16
            nn.ConvTranspose2d(32, 32, 4, 2, 1), nn.ReLU(),   # 32x32
            nn.ConvTranspose2d(32, channels, 4, 2, 1))        # 64x64

    def encode(self, x):
        mu, logvar = self.encoder(x).chunk(2, dim=1)
        return mu, logvar

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)   # amostra
        return self.decoder(z), mu, logvar, z


def log_normal(z, mu, logvar):
    # Log da densidade de uma normal, número a número
    return -0.5 * (LOG_2PI + logvar + (z - mu) ** 2 / logvar.exp())


def log_importance_weights(B, n_data, device):
    # Peso de cada cara do grupo na estimativa de q(z):
    # a própria cara conta 1/N; as outras representam o resto da base de dados
    W = torch.full((B, B), (n_data - 1) / (n_data * (B - 1)), device=device)
    W.fill_diagonal_(1.0 / n_data)
    return W.log()


def tcvae_loss(x, logits, mu, logvar, z, n_data, beta=TCVAE_BETA):
    # Erro = reconstrução + MI + beta * TC + KL por dimensão (Chen et al., 2018)
    B = x.shape[0]
    recon = F.binary_cross_entropy_with_logits(logits, x, reduction="sum") / B

    log_qz_x = log_normal(z, mu, logvar).sum(1)                       # log q(z|x)
    log_pz = log_normal(z, torch.zeros_like(z), torch.zeros_like(z)).sum(1)

    # Matriz (B, B, D): densidade de cada z_i segundo cada cara x_j do grupo
    mat = log_normal(z.unsqueeze(1), mu.unsqueeze(0), logvar.unsqueeze(0))
    logw = log_importance_weights(B, n_data, z.device)
    log_qz = torch.logsumexp(logw + mat.sum(2), dim=1)                 # log q(z)
    log_prod_qz = torch.logsumexp(logw.unsqueeze(2) + mat, dim=1).sum(1)  # log prod q(z_d)

    mi = (log_qz_x - log_qz).mean()          # informação mútua cara <-> vetor
    tc = (log_qz - log_prod_qz).mean()       # total correlation (dependência)
    dwkl = (log_prod_qz - log_pz).mean()     # afastamento de cada número da N(0,1)
    loss = recon + mi + beta * tc + dwkl
    parts = dict(recon=recon.item(), mi=mi.item(), tc=tc.item(), dwkl=dwkl.item())
    return loss, parts


def to_tcvae_input(images):
    # uint8 (N,H,W) ou (N,H,W,3) -> tensor (N,C,64,64) com valores entre 0 e 1
    x = torch.from_numpy(images).float() / 255.0
    x = x.unsqueeze(1) if x.ndim == 3 else x.permute(0, 3, 1, 2)
    return F.interpolate(x, size=TCVAE_SIZE, mode="area")


def train_tcvae(x, device):
    torch.manual_seed(0)
    model = TCVAE(x.shape[1]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=TCVAE_LR)
    loader = DataLoader(TensorDataset(x), batch_size=TCVAE_BATCH,
                        shuffle=True, drop_last=True)
    history = []
    for epoch in range(1, TCVAE_EPOCHS + 1):
        model.train()
        sums = dict(recon=0.0, mi=0.0, tc=0.0, dwkl=0.0)
        for (xb,) in loader:
            xb = xb.to(device)
            logits, mu, logvar, z = model(xb)
            loss, parts = tcvae_loss(xb, logits, mu, logvar, z, len(x))
            opt.zero_grad()
            loss.backward()
            opt.step()
            for k in sums:
                sums[k] += parts[k]
        avg = {k: v / len(loader) for k, v in sums.items()}
        history.append(avg)
        if epoch == 1 or epoch % 20 == 0:
            print(f"  época {epoch:3d} | recon {avg['recon']:8.1f} | MI {avg['mi']:6.2f}"
                  f" | TC {avg['tc']:6.2f} | KL dim {avg['dwkl']:6.2f}")
    return model.eval(), history


@torch.no_grad()
def tcvae_encode(model, x, device, batch_size=256):
    # Devolve as médias (mu) e log-variâncias de todas as caras
    mus, logvars = [], []
    for start in range(0, len(x), batch_size):
        mu, logvar = model.encode(x[start:start + batch_size].to(device))
        mus.append(mu.cpu())
        logvars.append(logvar.cpu())
    return torch.cat(mus), torch.cat(logvars)


def kl_per_dim(mu, logvar):
    # Quanta informação guarda cada número latente (perto de 0 = desligado)
    return (0.5 * (mu ** 2 + logvar.exp() - logvar - 1)).mean(0).numpy()


def show(ax, img, gray):
    # img: tensor (C,H,W) entre 0 e 1
    img = img.clamp(0, 1)
    if gray:
        ax.imshow(img[0], cmap="gray", vmin=0, vmax=1)
    else:
        ax.imshow(img.permute(1, 2, 0))
    ax.axis("off")


def plot_tcvae_loss(history, mode):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    epochs = range(1, len(history) + 1)
    axes[0].plot(epochs, [h["recon"] for h in history])
    axes[0].set_title("reconstrução")
    for k, label in [("mi", "MI"), ("tc", "TC"), ("dwkl", "KL por dimensão")]:
        axes[1].plot(epochs, [h[k] for h in history], label=label)
    axes[1].set_title("termos de regularização")
    axes[1].legend()
    for ax in axes:
        ax.set_xlabel("época")
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"tcvae_loss_{mode}.png", dpi=100)
    plt.close(fig)


@torch.no_grad()
def plot_reconstructions(model, x, device, mode, n=8, seed=0):
    # Linha de cima: original | linha de baixo: redesenhada pelo modelo
    idx = np.random.default_rng(seed).choice(len(x), n, replace=False)
    xb = x[idx]
    mu, _ = model.encode(xb.to(device))
    rec = torch.sigmoid(model.decoder(mu)).cpu()
    fig, axes = plt.subplots(2, n, figsize=(1.6 * n, 3.4))
    for col in range(n):
        show(axes[0, col], xb[col], mode == "gray")
        show(axes[1, col], rec[col], mode == "gray")
    axes[0, 0].set_title("original", fontsize=9, loc="left")
    axes[1, 0].set_title("reconstrução", fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"tcvae_recon_{mode}.png", dpi=100)
    plt.close(fig)


@torch.no_grad()
def plot_traversals(model, x, kl, device, mode, n_dims=10, steps=7, seed=0):
    # Mexe num número latente de cada vez (de -3 a +3) e mostra a cara a mudar
    i = int(np.random.default_rng(seed).integers(len(x)))
    base, _ = model.encode(x[i:i + 1].to(device))
    dims = np.argsort(kl)[::-1][:n_dims]          # os números mais "ativos"
    values = torch.linspace(-3, 3, steps)
    fig, axes = plt.subplots(len(dims), steps, figsize=(1.3 * steps, 1.3 * len(dims)))
    for row, d in enumerate(dims):
        z = base.repeat(steps, 1)
        z[:, d] = values.to(device)
        imgs = torch.sigmoid(model.decoder(z)).cpu()
        for col in range(steps):
            show(axes[row, col], imgs[col], mode == "gray")
        axes[row, 0].text(-8, 32, f"z{d}", ha="right", va="center", fontsize=9)
    for col, v in enumerate(values):
        axes[0, col].set_title(f"{v:+.0f}", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"tcvae_traversals_{mode}.png", dpi=100)
    plt.close(fig)


def run_step5b():
    device = get_device()
    print(f"Dispositivo: {device}")
    clean, occluded = load_faces("clean"), load_faces("occluded")
    for mode in ("gray", "color"):
        print(f"\nA treinar beta-TCVAE ({mode}) nas imagens limpas...")
        x_clean = to_tcvae_input(clean[f"images_{mode}"])
        x_occ = to_tcvae_input(occluded[f"images_{mode}"])
        model, history = train_tcvae(x_clean, device)
        torch.save(model.state_dict(), OUT_DIR / f"tcvae_{mode}.pt")

        # O vetor de cada cara é a média (mu) do codificador
        mu_clean, logvar_clean = tcvae_encode(model, x_clean, device)
        mu_occ, _ = tcvae_encode(model, x_occ, device)
        save_view(f"tcvae_{mode}", "clean", mu_clean.numpy())
        save_view(f"tcvae_{mode}", "occluded", mu_occ.numpy())
        print(f"tcvae {mode}: clean {tuple(mu_clean.shape)} | "
              f"occluded {tuple(mu_occ.shape)}")

        kl = kl_per_dim(mu_clean, logvar_clean)
        print(f"  números ativos (KL > {ACTIVE_KL}): {(kl > ACTIVE_KL).sum()} "
              f"de {TCVAE_LATENT}")

        plot_tcvae_loss(history, mode)
        plot_reconstructions(model, x_clean, device, mode)
        plot_traversals(model, x_clean, kl, device, mode)
        print(f"  figuras: tcvae_loss_{mode}.png, tcvae_recon_{mode}.png, "
              f"tcvae_traversals_{mode}.png")


STEPS = {"pca": run_step3, "hog": run_step4, "resnet": run_step5,
         "tcvae": run_step5b}

if __name__ == "__main__":
    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    # Ex.: "python src\features.py tcvae" corre só o beta-TCVAE; sem nada corre tudo
    chosen = sys.argv[1:] or list(STEPS)
    for step in chosen:
        print(f"\n=== {step} ===")
        STEPS[step]()