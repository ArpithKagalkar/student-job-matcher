from collections import Counter
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from preprocessing.base_text_preprocessor import BaseTextPreprocessor
from utility.utility_functions import safe_str
from visualization.pipeline_visualizer import PipelineVisualizer


class ZipfVocabularyBuilder:
    def __init__(
        self,
        preprocessor: BaseTextPreprocessor,
        top_n: int = 5000,
        lower_percent: float = 0.10,
        upper_percent: float = 0.10,
        debug: bool = True
    ) -> None:
        self.preprocessor = preprocessor
        self.top_n = top_n
        self.lower_percent = lower_percent
        self.upper_percent = upper_percent
        self.debug = True

    def _build_raw_text(self, row: pd.Series) -> str:   # tailor made for our data
        title = safe_str(row.get("title"))
        desc = safe_str(row.get("description"))
        #skills = safe_str(row.get("skills"))
        #industry = safe_str(row.get("company_industry"))
        # give title / skills extra weight as before
        # text = (2 * (title + " ")) + (2 * (skills + " ")) + desc + " " + industry
        # maybe not
        text = title + desc
        return text

    def build_vocabulary(self, df: pd.DataFrame) -> Dict[str, object]:
        
        tokens_sw: List[str] = []

        for _, row in df.iterrows():
            raw_text = self._build_raw_text(row)
            toks = self.preprocessor.preprocess(raw_text)
            tokens_sw.extend(toks.split())

        if not tokens_sw:
            print("[ZipfVocabularyBuilder] No tokens found after preprocessing.")
            return {
                "vocabulary": set(),
                "tokens_before_trimming": [],
                "tokens_after_trimming": [],
                "top_removed_tokens": set(),
                "bottom_removed_tokens": set(),
            }

        if self.debug:
            print("Zipf distribution after doc-length filtering and preprocessing:")
            PipelineVisualizer.plot_zipf(tokens_sw, top_n=self.top_n)

        counter = Counter(tokens_sw)
        sorted_items = sorted(counter.items(), key=lambda kv: kv[1], reverse=True)
        n_unique = len(sorted_items)
        if n_unique == 0:   # should not happen, except there is no data, or preprocessing is toooooo strong
            print("[ZipfVocabularyBuilder] No unique tokens in vocabulary.")
            return {
                "vocabulary": set(),
                "tokens_before_trimming": tokens_sw,
                "tokens_after_trimming": [],
                "top_removed_tokens": set(),
                "bottom_removed_tokens": set(),
            }

        # trim by rank: drop top X% and bottom X%
        upper_k = int(np.ceil(self.upper_percent * n_unique))   # most frequent
        lower_k = int(np.floor(self.lower_percent * n_unique))  # rarest

        # ensure we keep at least something
        if upper_k + lower_k >= n_unique:   # should be removed later, cause then preprocessing or data is useless
            print(
                "[ZipfVocabularyBuilder] Warning: upper+lower percent trims "
                "everything, falling back to keeping all tokens."
            )
            trimmed_items = sorted_items
            top_removed: List[Tuple[str, int]] = []
            bottom_removed: List[Tuple[str, int]] = []
        else:
            start_keep = upper_k
            end_keep = n_unique - lower_k
            top_removed = sorted_items[:upper_k]
            bottom_removed = sorted_items[end_keep:]
            trimmed_items = sorted_items[start_keep:end_keep]

        trimmed_vocab = {tok for tok, _ in trimmed_items}
        tokens_after = [t for t in tokens_sw if t in trimmed_vocab]

        if self.debug:
            kept_percent = 100.0 * len(trimmed_vocab) / max(1, n_unique)
            print(f"Total unique tokens after stopword removal: {n_unique}")
            print(
                f"Keeping ranks from {self.upper_percent*100:.0f}% to "
                f"{100 - self.lower_percent*100:.0f}% "
                f"-> {len(trimmed_vocab)} tokens ({kept_percent:.1f}% of unique tokens)."
            )

            # some removed tokens
            if top_removed:
                print("\nExample tokens removed from TOP ranks (most frequent):")
                for tok, freq in top_removed[:20]:
                    print(f"  {tok!r}: {freq}")

            if bottom_removed:
                print("\nExample tokens removed from BOTTOM ranks (rarest):")
                for tok, freq in bottom_removed[:20]:
                    print(f"  {tok!r}: {freq}")

            # second Zipf plot after trimming extremes
            print("\nZipf distribution after removing top/bottom ranked tokens:")
            PipelineVisualizer.plot_zipf(tokens_after, top_n=self.top_n)

        return {
            "vocabulary": trimmed_vocab,
            "tokens_before_trimming": tokens_sw,
            "tokens_after_trimming": tokens_after,
            "top_removed_tokens": {tok for tok, _ in top_removed},
            "bottom_removed_tokens": {tok for tok, _ in bottom_removed},
        }