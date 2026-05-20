from typing import Optional
from utility.utility_functions import safe_str
from vectorization.base_test_vectorizer import BaseTextVectorizer

from sentence_transformers import SentenceTransformer

class BertSentenceVectorizer(BaseTextVectorizer):
    def __init__(self,
                 model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
                 batch_size: int = 64,
                 device: str = "cpu",
                 verbose: bool = True):
        super().__init__(verbose=verbose)
        self.model_name = model_name
        self.batch_size = batch_size
        self.device = device
        self.model: Optional[SentenceTransformer] = None

    def fit(self, X, y=None):
        if self.verbose:
            print("[BertSentenceVectorizer] Loading model...", self.model_name)
        if self.model is None:
            self.model = SentenceTransformer(self.model_name, device=self.device)
        if self.verbose:
            print("[BertSentenceVectorizer] Model loaded.")
        return self

    def transform(self, X):
        if self.verbose:
            print("[BertSentenceVectorizer] Start transform()")
        texts = [safe_str(x) for x in X]
        if self.verbose:
            print(f"[BertSentenceVectorizer] Encoding {len(texts)} texts with batch_size={self.batch_size}...")
        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=self.verbose,
            convert_to_numpy=True
        )
        if self.verbose:
            print(f"[BertSentenceVectorizer] Output shape: {embeddings.shape}")
            print("[BertSentenceVectorizer] Finished transform()")
        return embeddings