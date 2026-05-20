from typing import List, Optional

import numpy as np
from vectorization.base_test_vectorizer import BaseTextVectorizer

from sklearn.preprocessing import StandardScaler, normalize

class CombinedTextVectorizer(BaseTextVectorizer):

    def __init__(
        self,
        vectorizers: List[BaseTextVectorizer],
        with_scaling: bool = True,
        l2_normalize_output: bool = True,
        verbose: bool = False,
        pretrained: bool = False,
    ):
        super().__init__(verbose=verbose)
        self.vectorizers = vectorizers
        self.with_scaling = with_scaling
        self.l2_normalize_output = l2_normalize_output
        self.scalers: List[Optional[StandardScaler]] = []
        self.pretrained = pretrained

    def fit(self, X, y=None):
        if self.verbose:
            print("[CombinedTextVectorizer] Start fit()")
        self.scalers = []
        for i, v in enumerate(self.vectorizers):
            if self.verbose:
                print(
                    f"[CombinedTextVectorizer] Fitting vectorizer "
                    f"{i+1}/{len(self.vectorizers)}: {v.__class__.__name__}"
                )
            if self.pretrained:
                v.fit(X, y)
            # fit scaler on its output
            mat = v.transform(X)
            if self.with_scaling:
                scaler = StandardScaler(with_mean=True, with_std=True)
                scaler.fit(mat)
            else:
                scaler = None
            self.scalers.append(scaler)
        if self.verbose:
            print("[CombinedTextVectorizer] Finished fit()")
        return self

    def transform(self, X):
        if self.verbose:
            print("[CombinedTextVectorizer] Start transform()")
        mats = []
        for i, (v, scaler) in enumerate(zip(self.vectorizers, self.scalers)):
            if self.verbose:
                print(
                    f"[CombinedTextVectorizer] Transforming with "
                    f"{v.__class__.__name__} ({i+1}/{len(self.vectorizers)})"
                )
            block = v.transform(X)
            if scaler is not None:
                block = scaler.transform(block)
            mats.append(block)

        combined = np.hstack(mats)
        if self.l2_normalize_output:
            combined = normalize(combined)  # rowwise L2 normalisation

        if self.verbose:
            print(
                f"[CombinedTextVectorizer] Concatenated shape: {combined.shape}"
            )
            print("[CombinedTextVectorizer] Finished transform()")
        return combined