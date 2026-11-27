# Verifica se o ambiente está pronto: GPU, OpenCV (detetor Haar) e dados
from pathlib import Path

import cv2
import torch

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "AR_jpg"

# Condições com óculos de sol ou cachecol (cara tapada)
OCCLUDED_CONDITIONS = set(range(8, 14)) | set(range(21, 27))


def check_gpu():
    print(f"PyTorch: {torch.__version__}")
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"GPU disponível: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("GPU não encontrada -> vai usar CPU (funciona, mas mais lento)")
    # Pequena conta para confirmar que o dispositivo funciona mesmo
    x = torch.rand(1000, 1000, device=device)
    print(f"Teste de cálculo em {device}: OK (soma = {(x @ x).sum().item():.1f})")


def check_opencv():
    print(f"\nOpenCV: {cv2.__version__}")
    haar_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(str(haar_path))
    if detector.empty():
        print("ERRO: detetor Haar não carregou (confirma que tens opencv-python<5)")
    else:
        print("Detetor Haar de caras: OK")


def get_condition(filename):
    # "m-004-12.raw.jpg" -> 12 (só lê a condição, não usa a identidade)
    return int(filename.split("-")[2].split(".")[0])


def check_data():
    print(f"\nPasta de dados: {DATA_DIR}")
    if not DATA_DIR.exists():
        print("ERRO: pasta data/AR_jpg não encontrada")
        return
    # Ignora a pasta __MACOSX e ficheiros escondidos
    images = [p for p in DATA_DIR.rglob("*.jpg")
              if "__MACOSX" not in p.parts and not p.name.startswith("._")]
    print(f"Imagens encontradas: {len(images)}")
    if not images:
        return
    print(f"Exemplo: {images[0].name}")

    # Excluir w-006 (só tem 1 foto)
    images = [p for p in images if not p.name.startswith("w-006-")]
    occluded = [p for p in images if get_condition(p.name) in OCCLUDED_CONDITIONS]
    clean = [p for p in images if get_condition(p.name) not in OCCLUDED_CONDITIONS]
    print(f"Sem w-006: {len(images)}")
    print(f"  Limpas (condições 1-7 e 14-20): {len(clean)}")
    print(f"  Tapadas (condições 8-13 e 21-26): {len(occluded)}")


if __name__ == "__main__":
    check_gpu()
    check_opencv()
    check_data()