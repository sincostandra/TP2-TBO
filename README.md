# Search Engine from Scratch

A search engine built from scratch in Python using only standard libraries and NLTK. Implements blocked sort-based indexing (BSBI), multiple scoring methods, index compression, and retrieval evaluation.

## Features

### Core Features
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

### Bonus Features
- **SPIMI Indexing**: Alternative indexing mode (Single-Pass In-Memory Indexing). Unlike BSBI which requires a global term-to-ID mapping during block processing, SPIMI processes raw term strings per block and builds the global dictionary only at merge time. Run with `python bsbi.py --spimi`.
- **Trie Dictionary**: Terms are organized in a Trie data structure enabling prefix-based autocomplete and wildcard queries (e.g., `lipid*` matches all terms starting with "lipid").
- **Pseudo-Relevance Feedback (Rocchio)**: Query expansion using top-K retrieved documents. First retrieves top documents with BM25, extracts highest-weighted terms from those documents, expands the original query, and re-retrieves. Improves recall and DCG scores.
- **Interactive CLI**: A full-featured interactive search shell with configurable retrieval methods, wildcard search, PRF toggle, and document snippet display.

## Project Structure

```
TP2/
├── bsbi.py           # BSBI/SPIMI indexing, TF-IDF/BM25/WAND/PRF retrieval
├── index.py          # Inverted index reader/writer
├── compression.py    # VBE and Elias-Gamma compression
├── evaluation.py     # RBP, DCG, NDCG, AP metrics
├── search.py         # Demo search queries
├── interactive.py    # Interactive CLI search shell
├── trie.py           # Trie data structure for prefix/wildcard search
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
# Default BSBI indexing
python bsbi.py

# Alternative: SPIMI indexing
python bsbi.py --spimi
```

Both methods produce identical indices. SPIMI demonstrates the single-pass in-memory approach where term strings are processed directly per block without a pre-built global term-to-ID map.

### 2. Run Search Queries

```bash
python search.py
```

Displays top-10 results for sample queries using TF-IDF, BM25, WAND, and BM25+PRF. Also demonstrates wildcard search with prefix patterns like `lipid*`, `psycho*`, `radioact*`.

### 3. Evaluate

```bash
python evaluation.py
```

Evaluates all retrieval methods over 30 queries using RBP, DCG, NDCG, and AP.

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
PRF    RBP  score = 0.6671
PRF    DCG  score = 6.1667
PRF    NDCG score = 0.8223
PRF    AP   score = 0.5715
```

### 4. Interactive Search

```bash
python interactive.py
```

Interactive shell commands:
- `:method [tfidf|bm25|wand]` — switch scoring method
- `:k <number>` — set number of results
- `:snippets` — toggle document snippets
- `:prf` — toggle pseudo-relevance feedback
- `:wildcard <pattern*>` — wildcard/prefix search
- `:status` — show current settings
- `:quit` — exit

### 5. Test Compression

```bash
python compression.py
```

Runs encoding/decoding tests for Standard, VBE, and Elias-Gamma postings.
