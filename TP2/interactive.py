import os
from bsbi import BSBIIndex
from compression import VBEPostings

BSBI_instance = BSBIIndex(data_dir='collection',
                          postings_encoding=VBEPostings,
                          output_dir='index')

def show_snippet(doc_path, max_chars=200):
    try:
        with open(doc_path, "r", encoding="utf8", errors="surrogateescape") as f:
            text = f.read().strip()
            if len(text) > max_chars:
                text = text[:max_chars] + "..."
            print(f"    {text}")
    except FileNotFoundError:
        print("    [file not found]")

def do_search(query, method, k, show_snippets, use_prf):
    if method == "tfidf":
        results = BSBI_instance.retrieve_tfidf(query, k=k)
    elif method == "bm25":
        if use_prf:
            results = BSBI_instance.retrieve_bm25_prf(query, k=k)
        else:
            results = BSBI_instance.retrieve_bm25(query, k=k)
    elif method == "wand":
        results = BSBI_instance.retrieve_wand(query, k=k)
    elif method == "cosine":
        results = BSBI_instance.retrieve_tfidf_cosine(query, k=k)
    elif method == "lsi":
        results = BSBI_instance.retrieve_lsi(query, k=k)
    else:
        results = BSBI_instance.retrieve_bm25(query, k=k)

    if not results:
        print("  No results found.")
        return

    for i, (score, doc) in enumerate(results, 1):
        print(f"  {i:2d}. {doc:30s} score={score:.3f}")
        if show_snippets:
            show_snippet(doc)

def main():
    method = "bm25"
    k = 10
    show_snippets = False
    use_prf = False

    print("=" * 60)
    print("  Interactive Search Engine")
    print("=" * 60)
    print()
    print("Commands:")
    print("  :method [tfidf|bm25|wand|cosine|lsi]  - switch scoring")
    print("  :k <number>                - set number of results")
    print("  :snippets                  - toggle document snippets")
    print("  :prf                       - toggle pseudo-relevance feedback")
    print("  :wildcard <pattern*>       - wildcard/prefix search")
    print("  :spell <query>             - spell-corrected search")
    print("  :bool <query>              - boolean search (AND/OR/NOT)")
    print("  :status                    - show current settings")
    print("  :quit                      - exit")
    print("  <anything else>            - search query")
    print()

    while True:
        try:
            user_input = input(f"[{method.upper()}{'|PRF' if use_prf else ''}] > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not user_input:
            continue

        if user_input == ":quit":
            print("Bye!")
            break
        elif user_input.startswith(":method"):
            parts = user_input.split()
            if len(parts) == 2 and parts[1] in ("tfidf", "bm25", "wand", "cosine", "lsi"):
                method = parts[1]
                print(f"  Switched to {method.upper()}")
            else:
                print("  Usage: :method [tfidf|bm25|wand|cosine|lsi]")
        elif user_input.startswith(":k"):
            parts = user_input.split()
            if len(parts) == 2 and parts[1].isdigit():
                k = int(parts[1])
                print(f"  Showing top-{k} results")
            else:
                print("  Usage: :k <number>")
        elif user_input == ":snippets":
            show_snippets = not show_snippets
            print(f"  Snippets {'ON' if show_snippets else 'OFF'}")
        elif user_input == ":prf":
            use_prf = not use_prf
            print(f"  Pseudo-Relevance Feedback {'ON' if use_prf else 'OFF'}")
        elif user_input.startswith(":spell"):
            raw = user_input[len(":spell"):].strip()
            if raw:
                print(f"  Spell-corrected search: {raw}")
                results = BSBI_instance.retrieve_spell_corrected(raw, k=k)
                if not results:
                    print("  No results found.")
                else:
                    for i, (score, doc) in enumerate(results, 1):
                        print(f"  {i:2d}. {doc:30s} score={score:.3f}")
                        if show_snippets:
                            show_snippet(doc)
            else:
                print("  Usage: :spell <query>")
        elif user_input.startswith(":bool"):
            raw = user_input[len(":bool"):].strip()
            if raw:
                print(f"  Boolean search: {raw}")
                results = BSBI_instance.retrieve_boolean(raw, k=k)
                if not results:
                    print("  No results found.")
                else:
                    for i, (score, doc) in enumerate(results, 1):
                        print(f"  {i:2d}. {doc:30s} score={score:.3f}")
                        if show_snippets:
                            show_snippet(doc)
            else:
                print("  Usage: :bool <query with AND/OR/NOT>")
        elif user_input.startswith(":wildcard"):
            parts = user_input.split()
            if len(parts) == 2:
                pattern = parts[1]
                print(f"  Wildcard search: {pattern}")
                results = BSBI_instance.retrieve_wildcard(pattern, k=k)
                if not results:
                    print("  No results found.")
                else:
                    for i, (score, doc) in enumerate(results, 1):
                        print(f"  {i:2d}. {doc:30s} score={score:.3f}")
                        if show_snippets:
                            show_snippet(doc)
            else:
                print("  Usage: :wildcard <pattern*>")
        elif user_input == ":status":
            print(f"  Method: {method.upper()}")
            print(f"  Top-K: {k}")
            print(f"  Snippets: {'ON' if show_snippets else 'OFF'}")
            print(f"  PRF: {'ON' if use_prf else 'OFF'}")
        elif user_input.startswith(":"):
            print("  Unknown command. Type a query or use :quit to exit.")
        else:
            do_search(user_input, method, k, show_snippets, use_prf)

        print()

if __name__ == "__main__":
    main()
