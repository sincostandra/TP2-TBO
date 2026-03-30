import re
import math
from bsbi import BSBIIndex
from compression import VBEPostings

######## >>>>> sebuah IR metric: RBP p = 0.8

def rbp(ranking, p = 0.8):
  """ menghitung search effectiveness metric score dengan 
      Rank Biased Precision (RBP)

      Parameters
      ----------
      ranking: List[int]
         vektor biner seperti [1, 0, 1, 1, 1, 0]
         gold standard relevansi dari dokumen di rank 1, 2, 3, dst.
         Contoh: [1, 0, 1, 1, 1, 0] berarti dokumen di rank-1 relevan,
                 di rank-2 tidak relevan, di rank-3,4,5 relevan, dan
                 di rank-6 tidak relevan
        
      Returns
      -------
      Float
        score RBP
  """
  score = 0.
  for i in range(1, len(ranking)):
    pos = i - 1
    score += ranking[pos] * (p ** (i - 1))
  return (1 - p) * score


######## >>>>> DCG, NDCG, AP

def dcg(ranking):
  score = 0.
  for i in range(len(ranking)):
    score += ranking[i] / math.log2(i + 2)
  return score

def ndcg(ranking):
  dcg_val = dcg(ranking)
  ideal = sorted(ranking, reverse=True)
  idcg_val = dcg(ideal)
  if idcg_val == 0:
    return 0.
  return dcg_val / idcg_val

def ap(ranking):
  relevant = sum(ranking)
  if relevant == 0:
    return 0.
  score = 0.
  hits = 0
  for i in range(len(ranking)):
    if ranking[i] == 1:
      hits += 1
      score += hits / (i + 1)
  return score / relevant

######## >>>>> memuat qrels

def load_qrels(qrel_file = "qrels.txt", max_q_id = 30, max_doc_id = 1033):
  """ memuat query relevance judgment (qrels) 
      dalam format dictionary of dictionary
      qrels[query id][document id]

      dimana, misal, qrels["Q3"][12] = 1 artinya Doc 12
      relevan dengan Q3; dan qrels["Q3"][10] = 0 artinya
      Doc 10 tidak relevan dengan Q3.

  """
  qrels = {"Q" + str(i) : {i:0 for i in range(1, max_doc_id + 1)} \
                 for i in range(1, max_q_id + 1)}
  with open(qrel_file) as file:
    for line in file:
      parts = line.strip().split()
      qid = parts[0]
      did = int(parts[1])
      qrels[qid][did] = 1
  return qrels

######## >>>>> EVALUASI !

def eval(qrels, query_file="queries.txt", k=1000):
  BSBI_instance = BSBIIndex(data_dir='collection',
                            postings_encoding=VBEPostings,
                            output_dir='index')

  with open(query_file) as file:
    metrics = {
      'tfidf': {'rbp': [], 'dcg': [], 'ndcg': [], 'ap': []},
      'bm25':  {'rbp': [], 'dcg': [], 'ndcg': [], 'ap': []},
      'wand':  {'rbp': [], 'dcg': [], 'ndcg': [], 'ap': []},
      'prf':   {'rbp': [], 'dcg': [], 'ndcg': [], 'ap': []},
      'cosine': {'rbp': [], 'dcg': [], 'ndcg': [], 'ap': []},
      'lsi':   {'rbp': [], 'dcg': [], 'ndcg': [], 'ap': []},
    }
    for qline in file:
      parts = qline.strip().split()
      qid = parts[0]
      query = " ".join(parts[1:])

      for method, retrieve_fn in [('tfidf', BSBI_instance.retrieve_tfidf),
                                   ('bm25', BSBI_instance.retrieve_bm25),
                                   ('wand', BSBI_instance.retrieve_wand),
                                   ('prf', BSBI_instance.retrieve_bm25_prf),
                                   ('cosine', BSBI_instance.retrieve_tfidf_cosine),
                                   ('lsi', BSBI_instance.retrieve_lsi)]:
        ranking = []
        for (score, doc) in retrieve_fn(query, k=k):
            did = int(re.search(r'[/\\](\d+)\.txt', doc).group(1))
            ranking.append(qrels[qid][did])
        metrics[method]['rbp'].append(rbp(ranking))
        metrics[method]['dcg'].append(dcg(ranking))
        metrics[method]['ndcg'].append(ndcg(ranking))
        metrics[method]['ap'].append(ap(ranking))

  print("Hasil evaluasi terhadap 30 queries")
  for method in ['tfidf', 'bm25', 'wand', 'prf', 'cosine', 'lsi']:
    label = {'tfidf': 'TF-IDF', 'bm25': 'BM25', 'wand': 'WAND', 'prf': 'PRF',
             'cosine': 'COS-TF', 'lsi': 'LSI'}[method]
    m = metrics[method]
    print(f"{label:6s} RBP  score = {sum(m['rbp'])  / len(m['rbp']):.4f}")
    print(f"{label:6s} DCG  score = {sum(m['dcg'])  / len(m['dcg']):.4f}")
    print(f"{label:6s} NDCG score = {sum(m['ndcg']) / len(m['ndcg']):.4f}")
    print(f"{label:6s} AP   score = {sum(m['ap'])   / len(m['ap']):.4f}")

if __name__ == '__main__':
  qrels = load_qrels()

  assert qrels["Q1"][166] == 1, "qrels salah"
  assert qrels["Q1"][300] == 0, "qrels salah"

  eval(qrels)