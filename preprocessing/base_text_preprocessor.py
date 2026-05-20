from abc import ABC
import re
from typing import List, Optional

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from nltk.stem.snowball import SnowballStemmer
from nltk.stem import WordNetLemmatizer
import nltk
nltk.download('wordnet')
nltk.download('omw-1.4')

from utility.utility_functions import safe_str


class BaseTextPreprocessor(ABC):

    def __init__(
        self,
        lowercase: bool = True,
        remove_urls: bool = True,
        remove_non_alnum: bool = True,
        remove_stopwords: bool = True,
        extra_stopwords: Optional[List[str]] = None,
        use_stemmer: bool = False,
        use_lemmatizer: bool = False,
        language: str = "english",
        debug: bool = True,
    ):
        self.lowercase = lowercase
        self.remove_urls = remove_urls
        self.remove_non_alnum = remove_non_alnum
        self.remove_stopwords_flag = remove_stopwords

        # stopwords
        base_stop_words = set(ENGLISH_STOP_WORDS)
        if extra_stopwords:
            base_stop_words.update(extra_stopwords)
        self.stopwords = base_stop_words

        
        self.language = language
        self.use_stemmer = use_stemmer
        self.use_lemmatizer = use_lemmatizer
        self._stemmer = None
        self._lemmatizer = None

        self.debug = debug

        if self.use_stemmer:
            try:
                self._stemmer = SnowballStemmer(language.lower())
            except Exception:
                print(
                    "[BaseTextPreprocessor] Could not initialise SnowballStemmer; "
                    "disabling stemming."
                )
                self.use_stemmer = False

        if self.use_lemmatizer:
            try:
                self._lemmatizer = WordNetLemmatizer()
            except Exception:
                print(
                    "[BaseTextPreprocessor] Could not initialise lemmatizer; "
                    "disabling lemmatization."
                )
                self.use_lemmatizer = False

    # 
    # use to execute full preprocessing pipeline
    # 
    def preprocess(self, text: str) -> str:
        original = safe_str(text)
        cleaned = self._clean_text(original)
        tokens = self._tokenize(cleaned)
        tokens = self._normalize_tokens(tokens)
        if self.remove_stopwords_flag:
            tokens = self._remove_stopwords(tokens)
        final = self._postprocess_tokens(tokens)
        return final

    def debug_document(self, text: str):    # just to print all preprocessing steps for one document
        original = safe_str(text)
        print("preprocessing debug")
        print("original:")
        print(original)

        print("\ncleaned:")
        cleaned = self._clean_text(original)
        print(cleaned)

        print("\ntokens:")
        tokens = self._tokenize(cleaned)
        print(tokens)

        print("\nnormalized tokens (stem/lemma):")
        norm_tokens = self._normalize_tokens(tokens)
        print(norm_tokens)

        if self.remove_stopwords_flag:
            print("\ntokens (stopwords removed):")
            tokens_sw = self._remove_stopwords(norm_tokens)
            print(tokens_sw)
        else:
            tokens_sw = norm_tokens

        print("\nfinal string:")
        final = self._postprocess_tokens(tokens_sw)
        print(final)

    def _clean_text(self, text: str) -> str:
        if self.lowercase:
            text = text.lower()
        if self.remove_urls:
            text = re.sub(r"http\S+", " ", text)
        if self.remove_non_alnum:   
            text = re.sub(r"[^a-z0-9äöüß\s]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def _tokenize(self, text: str) -> List[str]:
        return text.split()

    def _normalize_tokens(self, tokens: List[str]) -> List[str]:
        if self.use_lemmatizer and self._lemmatizer is not None:
            tokens = [self._lemmatizer.lemmatize(t) for t in tokens]

        if self.use_stemmer and self._stemmer is not None:
            tokens = [self._stemmer.stem(t) for t in tokens]

        return tokens

    def _remove_stopwords(self, tokens: List[str]) -> List[str]:
        return [t for t in tokens if t not in self.stopwords]

    def _postprocess_tokens(self, tokens: List[str]) -> str:
        return " ".join(tokens)