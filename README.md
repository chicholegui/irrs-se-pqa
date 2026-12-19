# Proyecto IRRS – Recuperación personalizada de respuestas en SE-PQA

Proyecto de la materia *Information Retrieval and Recommender Systems* (Univ. Milano-Bicocca, prof. Marco Braga, 2026-2027).
Los notebooks, el informe y las slides están en **inglés**; este README está en español para el equipo.

## ¿De qué se trata?

Alguien publica una pregunta en StackExchange (comunidades **gaming**, **movies** y **scifi**). Entre ~300.000 respuestas
anteriores, el sistema tiene que encontrar la que esa persona aceptó como la mejor.

1. Primero lo hacemos **sin personalizar**, con varios buscadores: BM25, SPLADE, Doc2Query, bi-encoders densos y
   cross-encoders.
2. Después lo **personalizamos** con el historial de quien pregunta (sus preguntas y respuestas anteriores, sus tags)
   y mostramos que la versión personalizada funciona mejor.

Entregables: código, un informe de máximo 4 páginas (formato ACL) y una presentación de máximo 12 minutos.
Las reglas completas y el plan están en [`CLAUDE.md`](CLAUDE.md), y el avance en [`PROGRESS.md`](PROGRESS.md).

## Estructura

```
project/
├── notebooks/            # un notebook por paso del plan
├── data/                 # el dataset (NO está en git)
├── indexes/              # índices de Terrier, se generan solos (NO está en git)
├── results/
│   ├── results.csv       # una fila por sistema, métricas en test
│   └── runs/             # rankings top-100 de cada sistema (NO están en git)
├── report/               # informe ACL
├── slides/               # presentación
├── professor_material/   # material del profesor (dataset builder, Lab 4)
└── requirements.txt      # librerías del entorno local
```

## 1. Instalar el entorno (en la compu, para TF-IDF / BM25)

Hace falta **Python 3.12** y **Java 17 o más nuevo** (PyTerrier usa Terrier, que está escrito en Java).
Para comprobarlo: `python3 --version` y `java -version`.

```bash
cd project
python3 -m venv .venv
source .venv/bin/activate          # en Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m ipykernel install --user --name irrs-project --display-name "IRRS project (.venv)"
```

Después, en VS Code o Jupyter, abran el notebook y elijan el kernel **"IRRS project (.venv)"**.

**Mac con el Python de python.org:** si al arrancar PyTerrier aparece `CERTIFICATE_VERIFY_FAILED`, instalen el
kernel así (los notebooks igual lo arreglan solos con `certifi`):

```bash
python -m ipykernel install --user --name irrs-project --display-name "IRRS project (.venv)" \
  --env SSL_CERT_FILE "$(python -c 'import certifi; print(certifi.where())')"
```

La primera vez que se inicia PyTerrier, descarga los archivos de Terrier (unos 100 MB) a `~/.pyterrier`.

## 2. Poner el dataset

1. Bajen `gaming_movies_scifi_q5.zip` del Google Drive del equipo.
2. Pónganlo en `project/data/` y descomprímanlo ahí:

```bash
cd project/data
unzip gaming_movies_scifi_q5.zip
```

Tiene que quedar así: `project/data/gaming_movies_scifi_q5/answer_collection.json`, `.../train/`, `.../val/`, `.../test/`.

El zip pesa 289 MB (944 MB descomprimido). Para comprobar que se descargó completo:
`shasum -a 256 gaming_movies_scifi_q5.zip` (Mac/Linux) tiene que dar
`0ac9316a375b63a037eef59e07f63f8a1db8b88eeb76c5fd6130ca545044d878`.

El zip **no se sube a git** porque es muy pesado. Lo generamos nosotros a partir de la versión personalizada de SE-PQA
([Zenodo 10679181](https://zenodo.org/records/10679181)) con `professor_material/pers_community.py`, usando las
comunidades gaming, movies y scifi y un mínimo de 5 preguntas previas por usuario:

```bash
# answer_retrieval/ = answer_collection.json, question_collection.json y {train,val,test}/queries_pers.jsonl,
# extraídos de SE-PQA.zip (Zenodo)
python professor_material/pers_community.py --source data/raw/answer_retrieval \
  --output data/gaming_movies_scifi_q5 --communities gaming movies scifi --min-user-questions 5
```

Da 303.800 respuestas, 190.406 preguntas, 3.690 usuarios y 55.617 / 2.153 / 2.492 consultas (train / val / test).

**Google Colab** (para los notebooks que necesitan GPU): suban el zip y descomprímanlo en `/content/project/data/`:

```python
!mkdir -p /content/project/data
!unzip -q gaming_movies_scifi_q5.zip -d /content/project/data/
```

## 3. Los notebooks

Hay que correrlos en orden, porque los notebooks posteriores usan los índices y los runs de los anteriores.

| Notebook | Qué hace | Dónde se corre |
|---|---|---|
| `00_tfidf_baseline.ipynb` | Notebook original del profesor: indexa las respuestas con PyTerrier y evalúa TF-IDF. Es solo referencia. | Colab o compu |
| `00_data_analysis.ipynb` | Analiza el dataset: qué campos hay, si hay tags, fechas e historiales, y estadísticas básicas. | Compu (CPU) |
| `01_bm25.ipynb` | TF-IDF y BM25 sobre el mismo índice. Ajusta BM25 en val, evalúa en test y guarda los rankings top-100 que usarán los re-rankers. | Compu (CPU) |
| `02_learned_sparse.ipynb` | SPLADE (recuperación "sparse" aprendida). *Pendiente.* | Colab (GPU) |
| `03_doc2query.ipynb` | Expande cada respuesta con preguntas generadas por un modelo T5 y vuelve a correr BM25. *Pendiente.* | Colab (GPU) |
| `04_dense.ipynb` | Dos bi-encoders densos con FAISS, y uno usado como re-ranker de BM25. *Pendiente.* | Colab (GPU) |
| `05_cross_encoders.ipynb` | Dos cross-encoders que reordenan el top-100 de BM25. *Pendiente.* | Colab (GPU) |
| `06_personalisation.ipynb` | Baseline de tags del paper y nuestro enfoque neuronal (perfil del usuario con embeddings). *Pendiente.* | Colab (GPU) |

**Protocolo de evaluación (igual para todos):** las 2.492 consultas de test. Los pesos y parámetros se ajustan **solo en
val**. Las métricas son P@1, nDCG@3, nDCG@10, Recall@100 y MAP@100. La significancia se mide con un t-test pareado.
Cada notebook agrega su fila a `results/results.csv`.

## Reglas del equipo

- En las tablas y el informe van solo números que salieron de los notebooks. No se redondea a mano.
- Nada de ajustar con test.
- No se suben a git los datos, los índices, los embeddings ni los runs.
