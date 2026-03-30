import os
import re
import pickle
import contextlib
import heapq
import time
import math

from index import InvertedIndexReader, InvertedIndexWriter
from util import IdMap, sorted_merge_posts_and_tfs
from compression import StandardPostings, VBEPostings
from trie import Trie
from tqdm import tqdm

from nltk.stem import PorterStemmer
from nltk.corpus import stopwords

stemmer = PorterStemmer()
stop_words = set(stopwords.words('english'))

class BSBIIndex:
    """
    Attributes
    ----------
    term_id_map(IdMap): Untuk mapping terms ke termIDs
    doc_id_map(IdMap): Untuk mapping relative paths dari dokumen (misal,
                    /collection/0/gamma.txt) to docIDs
    data_dir(str): Path ke data
    output_dir(str): Path ke output index files
    postings_encoding: Lihat di compression.py, kandidatnya adalah StandardPostings,
                    VBEPostings, dsb.
    index_name(str): Nama dari file yang berisi inverted index
    """
    def __init__(self, data_dir, output_dir, postings_encoding, index_name = "main_index"):
        self.term_id_map = IdMap()
        self.doc_id_map = IdMap()
        self.data_dir = data_dir
        self.output_dir = output_dir
        self.index_name = index_name
        self.postings_encoding = postings_encoding

        # Untuk menyimpan nama-nama file dari semua intermediate inverted index
        self.intermediate_indices = []

    def save(self):
        """Menyimpan doc_id_map and term_id_map ke output directory via pickle"""

        with open(os.path.join(self.output_dir, 'terms.dict'), 'wb') as f:
            pickle.dump(self.term_id_map, f)
        with open(os.path.join(self.output_dir, 'docs.dict'), 'wb') as f:
            pickle.dump(self.doc_id_map, f)

    def load(self):
        """Memuat doc_id_map and term_id_map dari output directory"""

        with open(os.path.join(self.output_dir, 'terms.dict'), 'rb') as f:
            self.term_id_map = pickle.load(f)
        with open(os.path.join(self.output_dir, 'docs.dict'), 'rb') as f:
            self.doc_id_map = pickle.load(f)

    def parse_block(self, block_dir_relative):
        """
        Lakukan parsing terhadap text file sehingga menjadi sequence of
        <termID, docID> pairs.

        Gunakan tools available untuk Stemming Bahasa Inggris

        JANGAN LUPA BUANG STOPWORDS!

        Untuk "sentence segmentation" dan "tokenization", bisa menggunakan
        regex atau boleh juga menggunakan tools lain yang berbasis machine
        learning.

        Parameters
        ----------
        block_dir_relative : str
            Relative Path ke directory yang mengandung text files untuk sebuah block.

            CATAT bahwa satu folder di collection dianggap merepresentasikan satu block.
            Konsep block di soal tugas ini berbeda dengan konsep block yang terkait
            dengan operating systems.

        Returns
        -------
        List[Tuple[Int, Int]]
            Returns all the td_pairs extracted from the block
            Mengembalikan semua pasangan <termID, docID> dari sebuah block (dalam hal
            ini sebuah sub-direktori di dalam folder collection)

        Harus menggunakan self.term_id_map dan self.doc_id_map untuk mendapatkan
        termIDs dan docIDs. Dua variable ini harus 'persist' untuk semua pemanggilan
        parse_block(...).
        """
        block_path = os.path.join(self.data_dir, block_dir_relative)
        td_pairs = []
        for filename in next(os.walk(block_path))[2]:
            filepath = os.path.join(block_path, filename)
            with open(filepath, "r", encoding="utf8", errors="surrogateescape") as f:
                text = f.read().lower()
                tokens = re.findall(r'[a-z]+', text)
                for token in tokens:
                    if token not in stop_words:
                        stemmed = stemmer.stem(token)
                        td_pairs.append((self.term_id_map[stemmed], self.doc_id_map[filepath]))
        return td_pairs

    def invert_write(self, td_pairs, index):
        """
        Melakukan inversion td_pairs (list of <termID, docID> pairs) dan
        menyimpan mereka ke index. Disini diterapkan konsep BSBI dimana 
        hanya di-mantain satu dictionary besar untuk keseluruhan block.
        Namun dalam teknik penyimpanannya digunakan srategi dari SPIMI
        yaitu penggunaan struktur data hashtable (dalam Python bisa
        berupa Dictionary)

        ASUMSI: td_pairs CUKUP di memori

        Di Tugas Pemrograman 1, kita hanya menambahkan term dan
        juga list of sorted Doc IDs. Sekarang di Tugas Pemrograman 2,
        kita juga perlu tambahkan list of TF.

        Parameters
        ----------
        td_pairs: List[Tuple[Int, Int]]
            List of termID-docID pairs
        index: InvertedIndexWriter
            Inverted index pada disk (file) yang terkait dengan suatu "block"
        """
        term_dict = {}
        term_tf = {}
        for term_id, doc_id in td_pairs:
            if term_id not in term_dict:
                term_dict[term_id] = set()
                term_tf[term_id] = {}
            term_dict[term_id].add(doc_id)
            if doc_id not in term_tf[term_id]:
                term_tf[term_id][doc_id] = 0
            term_tf[term_id][doc_id] += 1
        for term_id in sorted(term_dict.keys()):
            sorted_doc_id = sorted(list(term_dict[term_id]))
            assoc_tf = [term_tf[term_id][doc_id] for doc_id in sorted_doc_id]
            index.append(term_id, sorted_doc_id, assoc_tf)

    def merge(self, indices, merged_index):
        """
        Lakukan merging ke semua intermediate inverted indices menjadi
        sebuah single index.

        Ini adalah bagian yang melakukan EXTERNAL MERGE SORT

        Gunakan fungsi orted_merge_posts_and_tfs(..) di modul util

        Parameters
        ----------
        indices: List[InvertedIndexReader]
            A list of intermediate InvertedIndexReader objects, masing-masing
            merepresentasikan sebuah intermediate inveted index yang iterable
            di sebuah block.

        merged_index: InvertedIndexWriter
            Instance InvertedIndexWriter object yang merupakan hasil merging dari
            semua intermediate InvertedIndexWriter objects.
        """
        # kode berikut mengasumsikan minimal ada 1 term
        merged_iter = heapq.merge(*indices, key = lambda x: x[0])
        curr, postings, tf_list = next(merged_iter) # first item
        for t, postings_, tf_list_ in merged_iter: # from the second item
            if t == curr:
                zip_p_tf = sorted_merge_posts_and_tfs(list(zip(postings, tf_list)), \
                                                      list(zip(postings_, tf_list_)))
                postings = [doc_id for (doc_id, _) in zip_p_tf]
                tf_list = [tf for (_, tf) in zip_p_tf]
            else:
                merged_index.append(curr, postings, tf_list)
                curr, postings, tf_list = t, postings_, tf_list_
        merged_index.append(curr, postings, tf_list)

    def retrieve_tfidf(self, query, k = 10):
        """
        Melakukan Ranked Retrieval dengan skema TaaT (Term-at-a-Time).
        Method akan mengembalikan top-K retrieval results.

        w(t, D) = (1 + log tf(t, D))       jika tf(t, D) > 0
                = 0                        jika sebaliknya

        w(t, Q) = IDF = log (N / df(t))

        Score = untuk setiap term di query, akumulasikan w(t, Q) * w(t, D).
                (tidak perlu dinormalisasi dengan panjang dokumen)

        catatan: 
            1. informasi DF(t) ada di dictionary postings_dict pada merged index
            2. informasi TF(t, D) ada di tf_li
            3. informasi N bisa didapat dari doc_length pada merged index, len(doc_length)

        Parameters
        ----------
        query: str
            Query tokens yang dipisahkan oleh spasi

            contoh: Query "universitas indonesia depok" artinya ada
            tiga terms: universitas, indonesia, dan depok

        Result
        ------
        List[(int, str)]
            List of tuple: elemen pertama adalah score similarity, dan yang
            kedua adalah nama dokumen.
            Daftar Top-K dokumen terurut mengecil BERDASARKAN SKOR.

        JANGAN LEMPAR ERROR/EXCEPTION untuk terms yang TIDAK ADA di collection.

        """
        if len(self.term_id_map) == 0 or len(self.doc_id_map) == 0:
            self.load()

        query_terms = []
        for word in re.findall(r'[a-z]+', query.lower()):
            if word not in stop_words:
                query_terms.append(stemmer.stem(word))

        terms = [self.term_id_map[t] for t in query_terms]
        with InvertedIndexReader(self.index_name, self.postings_encoding, directory=self.output_dir) as merged_index:

            scores = {}
            for term in terms:
                if term in merged_index.postings_dict:
                    df = merged_index.postings_dict[term][1]
                    N = len(merged_index.doc_length)
                    postings, tf_list = merged_index.get_postings_list(term)
                    for i in range(len(postings)):
                        doc_id, tf = postings[i], tf_list[i]
                        if doc_id not in scores:
                            scores[doc_id] = 0
                        if tf > 0:
                            scores[doc_id] += math.log(N / df) * (1 + math.log(tf))

            # Top-K
            docs = [(score, self.doc_id_map[doc_id]) for (doc_id, score) in scores.items()]
            return sorted(docs, key = lambda x: x[0], reverse = True)[:k]

    def retrieve_bm25(self, query, k=10, k1=1.2, b=0.75):
        if len(self.term_id_map) == 0 or len(self.doc_id_map) == 0:
            self.load()

        query_terms = []
        for word in re.findall(r'[a-z]+', query.lower()):
            if word not in stop_words:
                query_terms.append(stemmer.stem(word))

        terms = [self.term_id_map[t] for t in query_terms]
        with InvertedIndexReader(self.index_name, self.postings_encoding, directory=self.output_dir) as merged_index:
            doc_len = merged_index.doc_length
            N = len(doc_len)
            avgdl = sum(doc_len.values()) / N if N > 0 else 0

            scores = {}
            for term in terms:
                if term not in merged_index.postings_dict:
                    continue
                df = merged_index.postings_dict[term][1]
                idf = math.log((N - df + 0.5) / (df + 0.5))
                postings, tf_list = merged_index.get_postings_list(term)
                for i in range(len(postings)):
                    doc_id = postings[i]
                    tf = tf_list[i]
                    dl = doc_len.get(doc_id, 0)
                    numerator = tf * (k1 + 1)
                    denominator = tf + k1 * (1 - b + b * dl / avgdl)
                    if doc_id not in scores:
                        scores[doc_id] = 0
                    scores[doc_id] += idf * (numerator / denominator)

            docs = [(score, self.doc_id_map[doc_id]) for doc_id, score in scores.items()]
            return sorted(docs, key=lambda x: x[0], reverse=True)[:k]

    def retrieve_wand(self, query, k=10, k1=1.2, b=0.75):
        if len(self.term_id_map) == 0 or len(self.doc_id_map) == 0:
            self.load()

        query_terms = []
        for word in re.findall(r'[a-z]+', query.lower()):
            if word not in stop_words:
                query_terms.append(stemmer.stem(word))

        terms = [self.term_id_map[t] for t in query_terms]
        with InvertedIndexReader(self.index_name, self.postings_encoding, directory=self.output_dir) as merged_index:
            doc_len = merged_index.doc_length
            N = len(doc_len)
            avgdl = sum(doc_len.values()) / N if N > 0 else 0

            term_data = []
            for term in terms:
                if term not in merged_index.postings_dict:
                    continue
                df = merged_index.postings_dict[term][1]
                idf = math.log((N - df + 0.5) / (df + 0.5))
                postings, tf_list = merged_index.get_postings_list(term)

                max_score = 0
                for i in range(len(postings)):
                    tf = tf_list[i]
                    dl = doc_len.get(postings[i], 0)
                    s = idf * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * dl / avgdl))
                    if s > max_score:
                        max_score = s

                term_data.append({
                    'idf': idf,
                    'postings': postings,
                    'tf_list': tf_list,
                    'upper_bound': max_score,
                    'cursor': 0,
                })

            if not term_data:
                return []

            threshold = 0
            top_k = []

            while True:
                term_data = [td for td in term_data if td['cursor'] < len(td['postings'])]
                if not term_data:
                    break

                term_data.sort(key=lambda td: td['postings'][td['cursor']])

                cumsum = 0
                pivot_idx = -1
                for i in range(len(term_data)):
                    cumsum += term_data[i]['upper_bound']
                    if cumsum >= threshold:
                        pivot_idx = i
                        break

                if pivot_idx == -1:
                    break

                pivot_doc = term_data[pivot_idx]['postings'][term_data[pivot_idx]['cursor']]

                if term_data[0]['postings'][term_data[0]['cursor']] == pivot_doc:
                    score = 0
                    for td in term_data:
                        c = td['cursor']
                        if c < len(td['postings']) and td['postings'][c] == pivot_doc:
                            tf = td['tf_list'][c]
                            dl = doc_len.get(pivot_doc, 0)
                            score += td['idf'] * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * dl / avgdl))
                            td['cursor'] += 1

                    if len(top_k) < k:
                        heapq.heappush(top_k, (score, pivot_doc))
                        if len(top_k) == k:
                            threshold = top_k[0][0]
                    elif score > threshold:
                        heapq.heapreplace(top_k, (score, pivot_doc))
                        threshold = top_k[0][0]
                else:
                    td = term_data[0]
                    posts = td['postings']
                    lo, hi = td['cursor'], len(posts)
                    while lo < hi:
                        mid = (lo + hi) // 2
                        if posts[mid] < pivot_doc:
                            lo = mid + 1
                        else:
                            hi = mid
                    td['cursor'] = lo

            docs = [(score, self.doc_id_map[doc_id]) for score, doc_id in top_k]
            return sorted(docs, key=lambda x: x[0], reverse=True)

    def build_trie(self):
        if len(self.term_id_map) == 0:
            self.load()
        trie = Trie()
        for i in range(len(self.term_id_map)):
            word = self.term_id_map[i]
            trie.insert(word, i)
        self.trie = trie
        return trie

    def retrieve_wildcard(self, pattern, k=10, k1=1.2, b=0.75):
        if len(self.term_id_map) == 0 or len(self.doc_id_map) == 0:
            self.load()
        if not hasattr(self, 'trie'):
            self.build_trie()

        matches = self.trie.wildcard(pattern.lower())
        if not matches:
            return []

        with InvertedIndexReader(self.index_name, self.postings_encoding, directory=self.output_dir) as merged_index:
            doc_len = merged_index.doc_length
            N = len(doc_len)
            avgdl = sum(doc_len.values()) / N if N > 0 else 0

            scores = {}
            for word, term_id in matches:
                if term_id not in merged_index.postings_dict:
                    continue
                df = merged_index.postings_dict[term_id][1]
                idf = math.log((N - df + 0.5) / (df + 0.5))
                postings, tf_list = merged_index.get_postings_list(term_id)
                for i in range(len(postings)):
                    doc_id = postings[i]
                    tf = tf_list[i]
                    dl = doc_len.get(doc_id, 0)
                    num = tf * (k1 + 1)
                    den = tf + k1 * (1 - b + b * dl / avgdl)
                    if doc_id not in scores:
                        scores[doc_id] = 0
                    scores[doc_id] += idf * (num / den)

            docs = [(score, self.doc_id_map[doc_id]) for doc_id, score in scores.items()]
            return sorted(docs, key=lambda x: x[0], reverse=True)[:k]

    def retrieve_bm25_prf(self, query, k=10, num_fb_docs=5, num_fb_terms=10, k1=1.2, b=0.75):
        if len(self.term_id_map) == 0 or len(self.doc_id_map) == 0:
            self.load()

        first_pass = self.retrieve_bm25(query, k=num_fb_docs, k1=k1, b=b)
        if not first_pass:
            return []

        doc_term_scores = {}
        with InvertedIndexReader(self.index_name, self.postings_encoding, directory=self.output_dir) as merged_index:
            N = len(merged_index.doc_length)
            fb_doc_ids = set()
            for _, doc_path in first_pass:
                fb_doc_ids.add(self.doc_id_map[doc_path])

            for term_id in merged_index.postings_dict:
                df = merged_index.postings_dict[term_id][1]
                idf = math.log((N - df + 0.5) / (df + 0.5))
                if idf <= 0:
                    continue
                postings, tf_list = merged_index.get_postings_list(term_id)
                for i in range(len(postings)):
                    if postings[i] in fb_doc_ids:
                        if term_id not in doc_term_scores:
                            doc_term_scores[term_id] = 0
                        doc_term_scores[term_id] += tf_list[i] * idf

        query_terms = []
        for word in re.findall(r'[a-z]+', query.lower()):
            if word not in stop_words:
                query_terms.append(stemmer.stem(word))

        existing_term_ids = set(self.term_id_map[t] for t in query_terms)

        top_expansion = sorted(doc_term_scores.items(), key=lambda x: x[1], reverse=True)
        expanded_terms = list(query_terms)
        added = 0
        for term_id, score in top_expansion:
            if term_id not in existing_term_ids:
                expanded_terms.append(self.term_id_map[term_id])
                existing_term_ids.add(term_id)
                added += 1
                if added >= num_fb_terms:
                    break

        expanded_query = " ".join(expanded_terms)
        return self.retrieve_bm25(expanded_query, k=k, k1=k1, b=b)

    def retrieve_spell_corrected(self, query, k=10, max_dist=2, k1=1.2, b=0.75):
        if len(self.term_id_map) == 0 or len(self.doc_id_map) == 0:
            self.load()
        if not hasattr(self, 'trie'):
            self.build_trie()

        corrected_terms = []
        for word in re.findall(r'[a-z]+', query.lower()):
            if word in stop_words:
                continue
            stemmed = stemmer.stem(word)
            if self.trie.search(stemmed) is not None:
                corrected_terms.append(stemmed)
            else:
                corrections = self.trie.spell_correct(stemmed, max_dist=max_dist)
                if corrections:
                    corrected_terms.append(corrections[0][0])

        if not corrected_terms:
            return []
        corrected_query = " ".join(corrected_terms)
        return self.retrieve_bm25(corrected_query, k=k, k1=k1, b=b)

    def retrieve_boolean(self, query, k=1000):
        if len(self.term_id_map) == 0 or len(self.doc_id_map) == 0:
            self.load()

        tokens = query.lower().split()
        terms = []
        operators = []
        i = 0
        while i < len(tokens):
            token = tokens[i]
            if token in ('and', 'or', 'not'):
                operators.append(token)
            else:
                if token not in stop_words:
                    terms.append(stemmer.stem(token))
                else:
                    terms.append(None)
            i += 1

        with InvertedIndexReader(self.index_name, self.postings_encoding, directory=self.output_dir) as merged_index:
            all_docs = set(merged_index.doc_length.keys())
            term_sets = []
            for t in terms:
                if t is None:
                    term_sets.append(set())
                    continue
                term_id = self.term_id_map[t]
                if term_id in merged_index.postings_dict:
                    postings, _ = merged_index.get_postings_list(term_id)
                    term_sets.append(set(postings))
                else:
                    term_sets.append(set())

            if not term_sets:
                return []

            result = term_sets[0] if term_sets else set()
            op_idx = 0
            for j in range(1, len(term_sets)):
                if op_idx < len(operators):
                    op = operators[op_idx]
                    op_idx += 1
                else:
                    op = 'and'

                if op == 'and':
                    result = result & term_sets[j]
                elif op == 'or':
                    result = result | term_sets[j]
                elif op == 'not':
                    result = result - term_sets[j]

            docs = [(1.0, self.doc_id_map[doc_id]) for doc_id in sorted(result)]
            return docs[:k]

    def retrieve_tfidf_cosine(self, query, k=10):
        if len(self.term_id_map) == 0 or len(self.doc_id_map) == 0:
            self.load()

        query_terms = []
        for word in re.findall(r'[a-z]+', query.lower()):
            if word not in stop_words:
                query_terms.append(stemmer.stem(word))

        terms = [self.term_id_map[t] for t in query_terms]
        with InvertedIndexReader(self.index_name, self.postings_encoding, directory=self.output_dir) as merged_index:
            N = len(merged_index.doc_length)
            scores = {}
            doc_norms = {}

            for term in terms:
                if term not in merged_index.postings_dict:
                    continue
                df = merged_index.postings_dict[term][1]
                idf = math.log(N / df)
                postings, tf_list = merged_index.get_postings_list(term)
                for i in range(len(postings)):
                    doc_id = postings[i]
                    tf = tf_list[i]
                    if tf > 0:
                        w = (1 + math.log(tf)) * idf
                        if doc_id not in scores:
                            scores[doc_id] = 0
                            doc_norms[doc_id] = 0
                        scores[doc_id] += w * idf
                        doc_norms[doc_id] += w * w

            for doc_id in scores:
                norm = math.sqrt(doc_norms[doc_id]) if doc_norms[doc_id] > 0 else 1
                scores[doc_id] /= norm

            docs = [(score, self.doc_id_map[doc_id]) for doc_id, score in scores.items()]
            return sorted(docs, key=lambda x: x[0], reverse=True)[:k]

    def retrieve_lsi(self, query, k=10, num_dims=100):
        if len(self.term_id_map) == 0 or len(self.doc_id_map) == 0:
            self.load()

        import numpy as np

        lsi_path = os.path.join(self.output_dir, f'lsi_{num_dims}.pkl')
        if os.path.exists(lsi_path):
            with open(lsi_path, 'rb') as f:
                lsi_data = pickle.load(f)
            doc_vecs = lsi_data['doc_vecs']
            term_vecs = lsi_data['term_vecs']
            doc_ids_list = lsi_data['doc_ids']
            idf_vec = lsi_data['idf_vec']
        else:
            with InvertedIndexReader(self.index_name, self.postings_encoding, directory=self.output_dir) as merged_index:
                N = len(merged_index.doc_length)
                doc_ids_list = sorted(merged_index.doc_length.keys())
                doc_id_to_col = {d: i for i, d in enumerate(doc_ids_list)}
                num_terms = len(merged_index.postings_dict)
                num_docs = len(doc_ids_list)

                idf_vec = np.zeros(num_terms)
                term_ids_sorted = sorted(merged_index.postings_dict.keys())
                term_to_row = {t: i for i, t in enumerate(term_ids_sorted)}

                rows = []
                cols = []
                vals = []
                for term_id in term_ids_sorted:
                    row = term_to_row[term_id]
                    df = merged_index.postings_dict[term_id][1]
                    idf_val = math.log(N / df) if df > 0 else 0
                    idf_vec[row] = idf_val
                    postings, tf_list = merged_index.get_postings_list(term_id)
                    for i in range(len(postings)):
                        if tf_list[i] > 0:
                            rows.append(row)
                            cols.append(doc_id_to_col[postings[i]])
                            vals.append((1 + math.log(tf_list[i])) * idf_val)

            td_matrix = np.zeros((num_terms, num_docs))
            for r, c, v in zip(rows, cols, vals):
                td_matrix[r, c] = v

            actual_dims = min(num_dims, min(num_terms, num_docs) - 1)
            U, S, Vt = np.linalg.svd(td_matrix, full_matrices=False)
            U_k = U[:, :actual_dims]
            S_k = np.diag(S[:actual_dims])
            Vt_k = Vt[:actual_dims, :]

            term_vecs = U_k @ S_k
            doc_vecs = Vt_k.T

            lsi_data = {
                'doc_vecs': doc_vecs,
                'term_vecs': term_vecs,
                'doc_ids': doc_ids_list,
                'idf_vec': idf_vec,
                'term_to_row': term_to_row
            }
            with open(lsi_path, 'wb') as f:
                pickle.dump(lsi_data, f)

        if 'term_to_row' not in dir():
            with open(lsi_path, 'rb') as f:
                lsi_data = pickle.load(f)
            term_to_row = lsi_data.get('term_to_row', {})

        query_terms = []
        for word in re.findall(r'[a-z]+', query.lower()):
            if word not in stop_words:
                query_terms.append(stemmer.stem(word))

        query_vec = np.zeros(term_vecs.shape[0])
        for t in query_terms:
            term_id = self.term_id_map[t]
            if term_id in term_to_row:
                row = term_to_row[term_id]
                query_vec[row] = idf_vec[row]

        q_latent = query_vec @ term_vecs
        q_norm = np.linalg.norm(q_latent)
        if q_norm == 0:
            return []

        doc_norms = np.linalg.norm(doc_vecs, axis=1)
        doc_norms[doc_norms == 0] = 1
        cosines = doc_vecs @ q_latent / (doc_norms * q_norm)

        top_indices = np.argsort(cosines)[::-1][:k]
        results = []
        for idx in top_indices:
            if cosines[idx] > 0:
                results.append((float(cosines[idx]), self.doc_id_map[doc_ids_list[idx]]))
        return results

    def spimi_parse_block(self, block_dir_relative):
        block_path = os.path.join(self.data_dir, block_dir_relative)
        td_pairs = []
        for filename in next(os.walk(block_path))[2]:
            filepath = os.path.join(block_path, filename)
            doc_id = self.doc_id_map[filepath]
            with open(filepath, "r", encoding="utf8", errors="surrogateescape") as f:
                text = f.read().lower()
                tokens = re.findall(r'[a-z]+', text)
                for token in tokens:
                    if token not in stop_words:
                        stemmed = stemmer.stem(token)
                        td_pairs.append((stemmed, doc_id))
        return td_pairs

    def spimi_invert_write(self, td_pairs, index):
        term_dict = {}
        for term_str, doc_id in td_pairs:
            if term_str not in term_dict:
                term_dict[term_str] = {}
            if doc_id not in term_dict[term_str]:
                term_dict[term_str][doc_id] = 0
            term_dict[term_str][doc_id] += 1

        term_id_entries = []
        for term_str in term_dict:
            term_id = self.term_id_map[term_str]
            sorted_doc_ids = sorted(term_dict[term_str].keys())
            tf_list = [term_dict[term_str][d] for d in sorted_doc_ids]
            term_id_entries.append((term_id, sorted_doc_ids, tf_list))

        for term_id, sorted_doc_ids, tf_list in sorted(term_id_entries, key=lambda x: x[0]):
            index.append(term_id, sorted_doc_ids, tf_list)

    def index_spimi(self):
        print("Indexing with SPIMI...")
        for block_dir_relative in tqdm(sorted(next(os.walk(self.data_dir))[1])):
            td_pairs = self.spimi_parse_block(block_dir_relative)
            index_id = 'intermediate_index_' + block_dir_relative
            self.intermediate_indices.append(index_id)
            with InvertedIndexWriter(index_id, self.postings_encoding, directory=self.output_dir) as index:
                self.spimi_invert_write(td_pairs, index)
                td_pairs = None

        self.save()

        with InvertedIndexWriter(self.index_name, self.postings_encoding, directory=self.output_dir) as merged_index:
            with contextlib.ExitStack() as stack:
                indices = [stack.enter_context(InvertedIndexReader(index_id, self.postings_encoding, directory=self.output_dir))
                               for index_id in self.intermediate_indices]
                self.merge(indices, merged_index)
        print("SPIMI indexing complete!")

    def index(self):
        """
        Base indexing code
        BAGIAN UTAMA untuk melakukan Indexing dengan skema BSBI (blocked-sort
        based indexing)

        Method ini scan terhadap semua data di collection, memanggil parse_block
        untuk parsing dokumen dan memanggil invert_write yang melakukan inversion
        di setiap block dan menyimpannya ke index yang baru.
        """
        # loop untuk setiap sub-directory di dalam folder collection (setiap block)
        for block_dir_relative in tqdm(sorted(next(os.walk(self.data_dir))[1])):
            td_pairs = self.parse_block(block_dir_relative)
            index_id = 'intermediate_index_'+block_dir_relative
            self.intermediate_indices.append(index_id)
            with InvertedIndexWriter(index_id, self.postings_encoding, directory = self.output_dir) as index:
                self.invert_write(td_pairs, index)
                td_pairs = None
    
        self.save()

        with InvertedIndexWriter(self.index_name, self.postings_encoding, directory = self.output_dir) as merged_index:
            with contextlib.ExitStack() as stack:
                indices = [stack.enter_context(InvertedIndexReader(index_id, self.postings_encoding, directory=self.output_dir))
                               for index_id in self.intermediate_indices]
                self.merge(indices, merged_index)


if __name__ == "__main__":

    import sys
    BSBI_instance = BSBIIndex(data_dir = 'collection', \
                              postings_encoding = VBEPostings, \
                              output_dir = 'index')
    if len(sys.argv) > 1 and sys.argv[1] == '--spimi':
        BSBI_instance.index_spimi()
    else:
        BSBI_instance.index()
