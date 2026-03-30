from bsbi import BSBIIndex
from compression import VBEPostings

BSBI_instance = BSBIIndex(data_dir='collection',
                          postings_encoding=VBEPostings,
                          output_dir='index')

queries = ["alkylated with radioactive iodoacetate",
           "psychodrama for disturbed children",
           "lipid metabolism in toxemia and normal pregnancy"]

for query in queries:
    print("Query  :", query)
    print("TF-IDF Results:")
    for (score, doc) in BSBI_instance.retrieve_tfidf(query, k=10):
        print(f"  {doc:30} {score:>.3f}")
    print("BM25 Results:")
    for (score, doc) in BSBI_instance.retrieve_bm25(query, k=10):
        print(f"  {doc:30} {score:>.3f}")
    print("WAND Results:")
    for (score, doc) in BSBI_instance.retrieve_wand(query, k=10):
        print(f"  {doc:30} {score:>.3f}")
    print("BM25+PRF Results:")
    for (score, doc) in BSBI_instance.retrieve_bm25_prf(query, k=10):
        print(f"  {doc:30} {score:>.3f}")
    print()

print("=" * 60)
print("Wildcard Search Demo")
print("=" * 60)
wildcard_queries = ["lipid*", "psycho*", "radioact*"]
for pattern in wildcard_queries:
    print(f"Pattern: {pattern}")
    results = BSBI_instance.retrieve_wildcard(pattern, k=5)
    for (score, doc) in results:
        print(f"  {doc:30} {score:>.3f}")
    print()