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
- **Spell Correction**: Edit-distance-based spell correction on the Trie. When a query term is not found in the index vocabulary, the system finds the closest matching term using a fuzzy search with configurable maximum edit distance. Corrects typos like "rdioactive" → "radioact".
- **Boolean Retrieval**: Supports AND, OR, and NOT operators for set-based document retrieval. Example: `radioactive AND iodoacetate` returns intersection of posting lists.
- **Cosine-Normalized TF-IDF**: An alternative TF-IDF scoring that applies cosine normalization — divides each document's accumulated score by the L2-norm of its weight vector, preventing bias toward longer documents.
- **Latent Semantic Indexing (LSI)**: Builds a term-document matrix weighted by TF-IDF, applies Singular Value Decomposition (SVD) to reduce dimensionality, then projects queries into the latent semantic space and ranks documents by cosine similarity. Captures latent topic structure beyond exact term matching. Caches the SVD decomposition for fast subsequent queries.
- **Compression Benchmark**: A benchmark script (`benchmark.py`) comparing Standard, Variable Byte Encoding, and Elias-Gamma compression in terms of index size, indexing time, and read speed.

## Project Structure

```
TP2/
├── bsbi.py           # BSBI/SPIMI indexing, all retrieval methods
├── index.py          # Inverted index reader/writer
├── compression.py    # VBE and Elias-Gamma compression
├── evaluation.py     # RBP, DCG, NDCG, AP metrics
├── search.py         # Demo search queries
├── interactive.py    # Interactive CLI search shell
├── trie.py           # Trie data structure for prefix/wildcard/spell correction
├── benchmark.py      # Compression benchmark (Standard vs VBE vs Elias-Gamma)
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
- numpy (`pip install numpy`) — for LSI/SVD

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

Displays top-10 results for sample queries using TF-IDF, BM25, WAND, and BM25+PRF. Also demonstrates wildcard search, spell correction, boolean retrieval, cosine TF-IDF, and LSI.

### 3. Evaluate

```bash
python evaluation.py
```

Evaluates all retrieval methods over 30 queries using RBP, DCG, NDCG, and AP. Includes TF-IDF, BM25, WAND, PRF, Cosine TF-IDF, and LSI.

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
COS-TF RBP  score = 0.5610
COS-TF DCG  score = 5.5392
COS-TF NDCG score = 0.7742
COS-TF AP   score = 0.4975
LSI    RBP  score = 0.7736
LSI    DCG  score = 6.8236
LSI    NDCG score = 0.8874
LSI    AP   score = 0.6991
```

### 4. Interactive Search

```bash
python interactive.py
```

Interactive shell commands:
- `:method [tfidf|bm25|wand|cosine|lsi]` — switch scoring method
- `:k <number>` — set number of results
- `:snippets` — toggle document snippets
- `:prf` — toggle pseudo-relevance feedback
- `:wildcard <pattern*>` — wildcard/prefix search
- `:spell <query>` — spell-corrected search
- `:bool <query>` — boolean search (AND/OR/NOT)
- `:status` — show current settings
- `:quit` — exit

### 5. Test Compression

```bash
python compression.py
```

Runs encoding/decoding tests for Standard, VBE, and Elias-Gamma postings.

### 6. Compression Benchmark

```bash
python benchmark.py
```

Compares all three compression methods on index size, indexing time, and read speed:

```
Standard (no compression):  496,456 bytes index
Variable Byte Encoding:     136,287 bytes index (73% smaller)
Elias-Gamma Encoding:       123,793 bytes index (75% smaller)
```
