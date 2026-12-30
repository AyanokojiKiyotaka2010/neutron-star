"""Small BM25 index over the training corpus.

Used ONLY while preparing training data, to check that a question the teacher called unanswerable
really has no answer anywhere in the permitted corpus. Never used at inference time.
"""
import math
import re
from collections import Counter

TOKEN = re.compile(r"\w+")


class CorpusIndex:
    def __init__(self, documents, k1=1.5, b=0.75):
        self.ids, self.texts, self.lengths, self.post = [], {}, [], {}
        self.k1, self.b = k1, b
        for number, doc in enumerate(documents):
            tokens = TOKEN.findall(doc["text"].casefold())
            self.ids.append(doc["doc_id"])
            self.texts[doc["doc_id"]] = doc["text"]
            self.lengths.append(len(tokens))
            for token, count in Counter(tokens).items():
                self.post.setdefault(token, []).append((number, count))
        self.average = (sum(self.lengths) / len(self.lengths)) if self.lengths else 1.0

    def search(self, query, k=5):
        """Top-k (doc_id, score), best first. Ties break by document id so results are repeatable."""
        scores, total = {}, len(self.ids)
        for token in set(TOKEN.findall(query.casefold())):
            postings = self.post.get(token)
            if not postings:
                continue
            idf = math.log(1 + (total - len(postings) + 0.5) / (len(postings) + 0.5))
            for number, count in postings:
                norm = count + self.k1 * (1 - self.b + self.b * self.lengths[number] / self.average)
                scores[number] = scores.get(number, 0.0) + idf * count * (self.k1 + 1) / norm
        ranked = sorted(scores.items(), key=lambda item: (-item[1], self.ids[item[0]]))[:k]
        return [(self.ids[number], round(score, 4)) for number, score in ranked]
