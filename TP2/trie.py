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

    print("All Trie tests passed!")
