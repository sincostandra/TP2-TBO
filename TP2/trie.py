class TrieNode:
    def __init__(self):
        self.children = {}
        self.term_id = None
        self.word = None

class Trie:
    def __init__(self):
        self.root = TrieNode()

    def insert(self, word, term_id):
        node = self.root
        for ch in word:
            if ch not in node.children:
                node.children[ch] = TrieNode()
            node = node.children[ch]
        node.term_id = term_id
        node.word = word

    def search(self, word):
        node = self.root
        for ch in word:
            if ch not in node.children:
                return None
            node = node.children[ch]
        return node.term_id

    def _collect(self, node, results):
        if node.term_id is not None:
            results.append((node.word, node.term_id))
        for ch in sorted(node.children):
            self._collect(node.children[ch], results)

    def starts_with(self, prefix):
        node = self.root
        for ch in prefix:
            if ch not in node.children:
                return []
            node = node.children[ch]
        results = []
        self._collect(node, results)
        return results

    def wildcard(self, pattern):
        if pattern.endswith('*'):
            return self.starts_with(pattern[:-1])
        return [(pattern, self.search(pattern))] if self.search(pattern) is not None else []

    def _fuzzy_search(self, node, target, idx, max_dist, current_dist, results):
        if current_dist > max_dist:
            return
        if idx == len(target):
            if node.term_id is not None and current_dist <= max_dist:
                results.append((node.word, node.term_id, current_dist))
            for ch in node.children:
                self._fuzzy_search(node.children[ch], target, idx, max_dist, current_dist + 1, results)
            return

        if node.term_id is not None and current_dist + (len(target) - idx) <= max_dist:
            results.append((node.word, node.term_id, current_dist + (len(target) - idx)))

        for ch in node.children:
            if ch == target[idx]:
                self._fuzzy_search(node.children[ch], target, idx + 1, max_dist, current_dist, results)
            else:
                self._fuzzy_search(node.children[ch], target, idx + 1, max_dist, current_dist + 1, results)
                self._fuzzy_search(node.children[ch], target, idx, max_dist, current_dist + 1, results)
        self._fuzzy_search(node, target, idx + 1, max_dist, current_dist + 1, results)

    def spell_correct(self, word, max_dist=2):
        results = []
        self._fuzzy_search(self.root, word, 0, max_dist, 0, results)
        seen = {}
        for w, tid, dist in results:
            if w not in seen or dist < seen[w][1]:
                seen[w] = (tid, dist)
        corrections = [(w, tid, dist) for w, (tid, dist) in seen.items()]
        corrections.sort(key=lambda x: x[2])
        return corrections


if __name__ == "__main__":
    t = Trie()
    t.insert("inform", 1)
    t.insert("information", 2)
    t.insert("informatics", 3)
    t.insert("insert", 4)
    t.insert("hello", 5)

    assert t.search("inform") == 1
    assert t.search("missing") is None

    prefix_results = t.starts_with("inform")
    assert len(prefix_results) == 3
    words = [w for w, _ in prefix_results]
    assert "inform" in words
    assert "information" in words
    assert "informatics" in words

    wild = t.wildcard("in*")
    assert len(wild) == 4

    corrections = t.spell_correct("infrom", max_dist=2)
    assert any(w == "inform" for w, _, _ in corrections)

    print("All Trie tests passed!")
