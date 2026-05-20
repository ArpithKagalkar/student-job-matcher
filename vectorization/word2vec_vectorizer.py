from typing import Optional

import numpy as np
from utility.utility_functions import safe_str
from vectorization.base_test_vectorizer import BaseTextVectorizer

from gensim.models import Word2Vec
from tqdm import tqdm


class Word2VecVectorizer(BaseTextVectorizer):
    def __init__(self, 
                 size=200, 
                 min_count=5, 
                 workers=4, 
                 window=5, 
                 sg=1,
                 pretrained_model_path: Optional[str] = None,
                 verbose: bool = True
                 ) -> None:
        super().__init__(verbose=verbose)
        self.size = size
        self.min_count = min_count
        self.workers = workers
        self.window = window
        self.sg = sg
        self.pretrained_model_path = pretrained_model_path
        self.model: Optional[Word2Vec] = None

    def fit(self, X, y=None):
        if self.verbose:
            print("[Word2VecVectorizer] Start fit()")
        texts = [safe_str(x) for x in X]
        sentences = [t.split() for t in texts]

        if self.pretrained_model_path:
            if self.verbose:
                print(f"[Word2VecVectorizer] Loading pretrained model from {self.pretrained_model_path}...")
            self.model = Word2Vec.load(self.pretrained_model_path)
        else:
            if self.verbose:
                print(f"[Word2VecVectorizer] Training Word2Vec on {len(sentences)} sentences...")
            self.model = Word2Vec(
                sentences,
                vector_size=self.size,
                min_count=self.min_count,
                workers=self.workers,
                window=self.window,
                sg=self.sg
            )
        if self.verbose:
            print("[Word2VecVectorizer] Finished fit()")
        return self

    def transform(self, X):
        if self.verbose:
            print("[Word2VecVectorizer] Start transform()")
        texts = [safe_str(x) for x in X]

        iterator = texts
        if self.verbose:
            iterator = tqdm(texts, desc="[Word2VecVectorizer] Vectorizing")

        embeddings = np.vstack([self._embed(t) for t in iterator])

        if self.verbose:
            print(f"[Word2VecVectorizer] Output shape: {embeddings.shape}")
            print("[Word2VecVectorizer] Finished transform()")
        return embeddings
    
    def _embed(self, text):
        tokens = text.split()
        vecs = []
        for t in tokens:
            if t in self.model.wv:
                vecs.append(self.model.wv[t])
        if not vecs:
            return np.zeros(self.model.vector_size, dtype=np.float32)
        return np.mean(vecs, axis=0)