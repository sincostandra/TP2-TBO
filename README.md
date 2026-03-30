# Search Engine from Scratch

A search engine built from scratch in Python using only standard libraries and NLTK. Implements blocked sort-based indexing (BSBI), multiple scoring methods, index compression, and retrieval evaluation.

## Features

- **Text Preprocessing**: Tokenization via regex, lowercasing, stopword removal, and Porter stemming (NLTK)
- **BSBI Indexing**: Blocked sort-based indexing with external merge sort
- **Index Compression**:
  - Variable Byte Encoding (VBE)
  - Elias-Gamma bit-level encoding with gap-based compression
- **Scoring Methods**:
  - TF-IDF with logarithmic term frequency weighting
  - BM25 with document length normalization (k1=1.2, b=0.75)
- **WAND Top-K Retrieval**: Skips documents that cannot enter the top-K results using per-term upper-bound scores
- **Evaluation Metrics**: RBP, DCG, NDCG, and Average Precision (AP), evaluated over 30 queries

## Project Structure

```
TP2/
├── bsbi.py           # BSBI indexing, TF-IDF/BM25/WAND retrieval
├── index.py          # Inverted index reader/writer
├── compression.py    # VBE and Elias-Gamma compression
├── evaluation.py     # RBP, DCG, NDCG, AP metrics
├── search.py         # Demo search queries
├── util.py           # IdMap and merge utilities
├── queries.txt       # 30 evaluation queries
├── qrels.txt         # Query relevance judgments
├── collection/       # Document collection (1033 docs)
├── index/            # Generated index files
└── tmp/              # Temporary intermediate indices
```

## Requirements

- Python 3.10+
- NLTK (`pip install nltk`)
- tqdm (`pip install tqdm`)

After installing NLTK, download the required data:

```python
import nltk
nltk.download('stopwords')
```

## Usage

### 1. Build the Index

```bash
python bsbi.py
```

This parses all documents in `collection/`, applies stemming and stopword removal, and writes the inverted index to `index/`.

### 2. Run Search Queries

```bash
python search.py
```

Displays top-10 results for sample queries using TF-IDF, BM25, and WAND.

### 3. Evaluate

```bash
python evaluation.py
```

Evaluates all three retrieval methods over 30 queries using RBP, DCG, NDCG, and AP.

Example output:

```
Hasil evaluasi terhadap 30 queries
TF-IDF RBP  score = 0.6495
TF-IDF DCG  score = 5.8226
TF-IDF NDCG score = 0.8151
TF-IDF AP   score = 0.5445
BM25   RBP  score = 0.6761
BM25   DCG  score = 5.9494
BM25   NDCG score = 0.8334
BM25   AP   score = 0.5788
WAND   RBP  score = 0.6761
WAND   DCG  score = 5.9494
WAND   NDCG score = 0.8334
WAND   AP   score = 0.5788
```

### 4. Test Compression

```bash
python compression.py
```

Runs encoding/decoding tests for Standard, VBE, and Elias-Gamma postings.
