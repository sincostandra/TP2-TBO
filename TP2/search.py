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

print("=" * 60)
print("Spell Correction Demo")
print("=" * 60)
misspelled_queries = ["alkylted with rdioactive iodoacetate",
                      "psychodrama for distrbed children"]
for query in misspelled_queries:
    print(f"Query (misspelled): {query}")
    for (score, doc) in BSBI_instance.retrieve_spell_corrected(query, k=5):
        print(f"  {doc:30} {score:>.3f}")
    print()

print("=" * 60)
print("Boolean Retrieval Demo")
print("=" * 60)
bool_queries = ["radioactive and iodoacetate",
                "lipid or metabolism",
                "radioactive not iodoacetate"]
for query in bool_queries:
    print(f"Query: {query}")
    for (score, doc) in BSBI_instance.retrieve_boolean(query, k=5):
        print(f"  {doc:30} {score:>.3f}")
    print()

print("=" * 60)
print("Cosine TF-IDF Demo")
print("=" * 60)
for query in queries:
    print("Query  :", query)
    for (score, doc) in BSBI_instance.retrieve_tfidf_cosine(query, k=5):
        print(f"  {doc:30} {score:>.3f}")
    print()

print("=" * 60)
print("LSI Demo")
print("=" * 60)
for query in queries:
    print("Query  :", query)
    for (score, doc) in BSBI_instance.retrieve_lsi(query, k=5):
        print(f"  {doc:30} {score:>.3f}")
    print()