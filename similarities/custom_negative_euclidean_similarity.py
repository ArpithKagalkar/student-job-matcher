import numpy as np
from similarities.base_similarity import BaseSimilarity


class NegativeEuclideanSimilarity(BaseSimilarity):

    def compute(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        diff = b - a
        dists = np.linalg.norm(diff, axis=1)
        return -dists
