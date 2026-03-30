import os
import time
from bsbi import BSBIIndex
from compression import StandardPostings, VBEPostings, EliasGammaPostings
from index import InvertedIndexReader

def benchmark():
    encodings = [
        ("Standard (no compression)", StandardPostings),
        ("Variable Byte Encoding", VBEPostings),
        ("Elias-Gamma Encoding", EliasGammaPostings),
    ]

    print("=" * 65)
    print("  Index Compression Benchmark")
    print("=" * 65)
    print()

    for name, encoding in encodings:
        print(f"--- {name} ---")

        instance = BSBIIndex(data_dir='collection',
                             postings_encoding=encoding,
                             output_dir='index')
        start = time.time()
        instance.index()
        index_time = time.time() - start

        index_file = os.path.join('index', 'main_index.index')
        meta_file = os.path.join('index', 'main_index.dict')
        index_size = os.path.getsize(index_file)
        meta_size = os.path.getsize(meta_file)

        start = time.time()
        with InvertedIndexReader('main_index', encoding, directory='index') as reader:
            num_terms = len(reader.postings_dict)
            num_docs = len(reader.doc_length)
            total_postings = sum(v[1] for v in reader.postings_dict.values())
            for term_id in list(reader.postings_dict.keys())[:100]:
                reader.get_postings_list(term_id)
        read_time = time.time() - start

        print(f"  Index file size:   {index_size:>10,} bytes")
        print(f"  Metadata size:     {meta_size:>10,} bytes")
        print(f"  Total size:        {index_size + meta_size:>10,} bytes")
        print(f"  Vocab size:        {num_terms:>10,} terms")
        print(f"  Num documents:     {num_docs:>10,}")
        print(f"  Total postings:    {total_postings:>10,}")
        print(f"  Indexing time:     {index_time:>10.3f} s")
        print(f"  Read 100 terms:    {read_time:>10.3f} s")
        print()

    print("Restoring index with VBE encoding...")
    instance = BSBIIndex(data_dir='collection',
                         postings_encoding=VBEPostings,
                         output_dir='index')
    instance.index()
    print("Done!")

if __name__ == "__main__":
    benchmark()
