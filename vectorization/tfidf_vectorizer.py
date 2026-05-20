from utility.utility_functions import safe_str
from vectorization.base_test_vectorizer import BaseTextVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD

class TfidfSVDVectorizer(BaseTextVectorizer):
    def __init__(self,
                 max_features: int = 50000,
                 n_components: int = 200,
                 verbose: bool = True
                 ) -> None:
        super().__init__(verbose=verbose)
        self.max_features = max_features
        self.n_components = n_components
        self.tfidf = TfidfVectorizer(
            max_features=max_features,
            ngram_range=(1, 2),
            min_df=5,
            max_df=0.8,
            sublinear_tf=True
        )
        self.svd = TruncatedSVD(n_components=n_components)

    def fit(self, X, y=None):   # trains tfidf and reduces dimensionality
        if self.verbose:
            print("[TfidfSVDVectorizer] Start fit()")
        texts = [safe_str(x) for x in X]

        if self.verbose:
            print(f"[TfidfSVDVectorizer] Fitting TF-IDF on {len(texts)} documents...")
        tfidf_mat = self.tfidf.fit_transform(texts)

        if self.verbose:
            print(f"[TfidfSVDVectorizer] TF-IDF shape: {tfidf_mat.shape}")
            print(f"[TfidfSVDVectorizer] Fitting SVD with {self.n_components} components...")
        self.svd.fit(tfidf_mat)

        if self.verbose:
            print("[TfidfSVDVectorizer] Finished fit()")
        return self

    def transform(self, X):
        if self.verbose:
            print("[TfidfSVDVectorizer] Start transform()")
        texts = [safe_str(x) for x in X]

        if self.verbose:
            print(f"[TfidfSVDVectorizer] Transforming {len(texts)} documents with TF-IDF...")
        tfidf_mat = self.tfidf.transform(texts)

        if self.verbose:
            print(f"[TfidfSVDVectorizer] Applying SVD to matrix of shape {tfidf_mat.shape}...")
        result = self.svd.transform(tfidf_mat)

        if self.verbose:
            print(f"[TfidfSVDVectorizer] Output shape: {result.shape}")
            print("[TfidfSVDVectorizer] Finished transform()")
        return result