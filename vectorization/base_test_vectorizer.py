from abc import ABC, abstractmethod
from sklearn.base import BaseEstimator, TransformerMixin


class BaseTextVectorizer(BaseEstimator, TransformerMixin, ABC):

    def __init__(self, verbose: bool = True):
        self.verbose = verbose

    @abstractmethod
    def fit(self, X, y=None):
        pass

    @abstractmethod
    def transform(self, X):
        pass