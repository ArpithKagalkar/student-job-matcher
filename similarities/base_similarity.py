from abc import ABC, abstractmethod

import numpy as np


class BaseSimilarity(ABC):
    @abstractmethod
    def compute(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:

        pass