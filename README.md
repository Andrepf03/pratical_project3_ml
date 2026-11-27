# Projeto Prático 3 — Aprendizagem Não Supervisionada

**Machine Learning, Universidade da Beira Interior, 2026/27**
André Fazendeiro (n.º 48191)

Pergunta do projeto: conseguem modelos não supervisionados descobrir grupos de identidade e pessoas parecidas **sem usar rótulos no treino**? Os rótulos (quem é quem) só são usados no fim, para avaliar.

Todas as figuras e resultados já estão no repositório (pasta `outputs/` e notebook `notebooks/evaluation.ipynb`), por isso não é preciso correr o código para os ver.

---

## Dados

- **AR Face Database**, fornecida pelo professor: <https://www.di.ubi.pt/~hugomcp/ml/AR_jpg.zip>
- 3315 fotos a cores (768×576) de 136 pessoas, em 26 condições: 1–13 na sessão 1 e 14–26 na sessão 2, pela mesma ordem (neutra, sorriso, zangado, grito, luz esquerda, luz direita, luz dos dois lados, óculos de sol ×3, cachecol ×3).
- **Excluída a pessoa `w-006`**, que só tem 1 foto. Ficam 3314.
- **Fotos limpas vs. tapadas:** as condições 8–13 e 21–26 têm óculos de sol ou cachecol.
  - **Conjunto principal = fotos limpas** (condições 1–7 e 14–20): **1784 fotos, 135 pessoas**. É o que se usa no clustering, na pesquisa de sósias e na avaliação.
  - **Fotos tapadas (1530)**: usadas só no estudo de robustez, como consultas na pesquisa de sósias.
  - A separação faz-se pelo **número da condição** no nome do ficheiro, que diz *como* a foto foi tirada e não *quem* lá está.

A base de dados **não** está no repositório. Os scripts e o Colab descarregam-na.

---

## Decisões de pré-processamento

| Decisão | Porquê |
|---|---|
| Recortar só a cara (detetor Haar do OpenCV, margem de 10%) | Cada pessoa usa a mesma roupa em todas as fotos; sem recorte, o clustering agrupava pela roupa |
| Quando o detetor falha, usar a **caixa mediana** das deteções | O detetor falhou em 123 fotos (3,7%), 113 delas tapadas (sobretudo cachecol). A lista está em `outputs/detection_failures.csv` |
| Caras a 128×128, em cinzento e a cores | Tamanho comum a todas as vistas; o enunciado pede a comparação cinzento vs. cores |
| Píxeis a 64×64, cada foto com média 0 e desvio 1 | Corrige diferenças gerais de brilho e contraste e mantém as matrizes leves |
| Rótulos num ficheiro à parte (`outputs/hidden/`) | Só são abertos no notebook de avaliação. As matrizes usadas pelos modelos não têm nomes de ficheiro |
| `opencv-python<5` | A versão 5 não traz os ficheiros do detetor Haar |

---

## O que faz cada ficheiro

```
src/
├── check_env.py         # verifica GPU, OpenCV e dados
├── preprocessing.py     # Bloco 1: ler, separar limpas/tapadas, recortar, normalizar, guardar matrizes
├── features.py          # Bloco 2: vistas — píxeis, PCA/eigenfaces, HOG, ResNet-50, β-TCVAE
├── clustering.py        # Bloco 3: K-Means (k = 50, 100, 135, 150) e HDBSCAN, avaliados com silhouette
└── lookalike_search.py  # Bloco 4: top-k caras mais parecidas em cada vista + painéis
notebooks/
├── evaluation.ipynb     # Bloco 5: rótulos, ARI/NMI, identidade vs sósias, robustez, t-SNE, erros
└── colab.ipynb          # corre o projeto todo no Google Colab
outputs/                 # figuras (.png) e resultados (.csv)
```

**Vistas usadas** (todas em cinzento e a cores):

| Vista | Números por cara | Notas |
|---|---|---|
| Píxeis | 4096 / 12 288 | — |
| PCA | 181 / 217 | 95% da variação; aprendido só com as fotos limpas |
| HOG | 1764 | 9 direções, quadrados de 16×16, blocos de 2×2 |
| ResNet-50 | 2048 | pré-treinada no ImageNet, sem a última camada |
| β-TCVAE | 32 | treinado por nós (β = 6, 200 épocas), só com as fotos limpas |

**HDBSCAN:** a configuração principal é `cluster_selection_method="leaf"` com `min_cluster_size=3`, escolhida **sem rótulos**. As outras configurações (`eom`, e `min_cluster_size` = 5, 7, 10) deixam 2–3 grupos gigantes ou mais de 40% das fotos como ruído. Ver `outputs/hdbscan_params.png`.

---

## Como reproduzir

### No Google Colab (recomendado)

[![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Andrepf03/pratical_project3_ml/blob/main/notebooks/colab.ipynb)

Abrir `notebooks/colab.ipynb` no Colab (botão acima), escolher um ambiente com GPU (*Runtime → Change runtime type → GPU*) e correr todas as células. O notebook clona este repositório, instala as bibliotecas, descarrega a base de dados e corre os passos todos por ordem.

### No computador (Windows)

```powershell
git clone https://github.com/Andrepf03/pratical_project3_ml.git
cd pratical_project3_ml

py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

Descarregar o `AR_jpg.zip` (link acima) e descomprimir para `data/AR_jpg/`. A pasta `__MACOSX` é ignorada.

Correr por esta ordem:

```powershell
python src\check_env.py          # deve mostrar 3315 imagens, 1784 limpas, 1530 tapadas
python src\preprocessing.py      # recortes e matrizes
python src\features.py           # PCA, HOG, ResNet-50 e β-TCVAE (alguns minutos com GPU)
python src\clustering.py         # K-Means e HDBSCAN (~15-20 minutos, sobretudo os píxeis)
python src\lookalike_search.py   # painéis de sósias (sem rótulos)
```

Por fim, abrir `notebooks/evaluation.ipynb` e correr todas as células.

Notas:
- Como o `outputs/face_boxes.csv` já está no repositório, a deteção de caras não volta a correr. Para a repetir, basta apagar esse ficheiro.
- Também se pode correr só uma parte do `features.py` ou do `clustering.py`, por exemplo `python src\features.py hog` ou `python src\clustering.py hdbscan`.
- Sem GPU tudo funciona, mas a ResNet e o β-TCVAE demoram mais.

---

## Resultados principais

| Vista | Melhor ARI | Precisão@1 |
|---|---|---|
| **HOG** | **0,61** (cores, HDBSCAN) | **0,98** |
| ResNet-50 | 0,40 (cinzento, HDBSCAN) | 0,95 |
| β-TCVAE | 0,27 (cores, K-Means k=150) | 0,72 |
| PCA | 0,22 | 0,80 |
| Píxeis | 0,23 | 0,81 |

- O **HOG** é a vista que melhor recupera a identidade; a **ResNet** (cinzento) é a que encontra os sósias mais convincentes.
- Píxeis, PCA e β-TCVAE agrupam sobretudo pela **luz**; a ResNet também pela **expressão** e pelos **acessórios** (com óculos de sol a precisão@1 cai para 0,04–0,09).
- A medida sem rótulos (silhouette) tem pouca relação com o ARI (Spearman = 0,40): sem rótulos, não se consegue saber que vista agrupa as pessoas certas.

Os detalhes estão no relatório e no `notebooks/evaluation.ipynb`.

---

## Sobre os rótulos escondidos

- Nenhum modelo recebeu rótulos. O PCA, o β-TCVAE, o K-Means e o HDBSCAN só viram as imagens ou os vetores, e a ResNet já vinha treinada.
- Os rótulos estão em `outputs/hidden/` e só são abertos no notebook de avaliação.
- A comparação K-Means vs. HDBSCAN faz-se em duas fases: **sem rótulos** em `clustering.py` (silhouette) e **com rótulos** no notebook (ARI/NMI).
- A separação limpas/tapadas usa o **número da condição**, não a identidade.
- O número de pessoas (135, usado como um dos valores de k) e o número de fotos por pessoa (usado para escolher o `min_cluster_size`) vêm da **descrição da base de dados**, não dos rótulos de cada foto.
- As linhas das matrizes seguem a ordem dos nomes dos ficheiros, mas nenhum método usa essa ordem.
- `face_boxes.csv` e `detection_failures.csv` têm nomes de ficheiros só para ler as imagens e documentar as falhas; não entram em nenhum modelo.

---

## Nota ética

As caras são dados biométricos e, pelo RGPD, dados sensíveis. Usámos a AR Face Database, recolhida com voluntários para investigação. O repositório não inclui a base original, mas tem figuras com recortes de caras para se poderem ver os resultados; nelas as pessoas aparecem só como letras ou números de grupo. Uma ferramenta que procura caras parecidas pode servir para identificar alguém a partir de uma foto, e isso não deve ser feito sem consentimento.

A base tem pouca variedade de pessoas, quase todas adultos jovens, e mais homens do que mulheres. Nos erros que analisámos, os grupos mal formados e os sósias mais convincentes apareciam precisamente entre pessoas com o mesmo perfil.

Por fim, as fotos são de estúdio, de frente e com luz controlada. Mesmo assim, o melhor método falhou a pessoa em cerca de metade das fotos com óculos de sol ou cachecol. Com fotos reais seria pior. Este trabalho serve para perceber como os modelos veem as caras, não para reconhecer pessoas.
