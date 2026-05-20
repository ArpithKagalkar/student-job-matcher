from typing import Optional, Set

import pandas as pd
from preprocessing.base_text_preprocessor import BaseTextPreprocessor
from utility.utility_functions import safe_str


class JobFeatureEngineer:   # tailor made for our data

    def __init__(self, text_preprocessor: BaseTextPreprocessor):
        self.text_preprocessor = text_preprocessor
        self.vocabulary_filter: Optional[Set[str]] = None

    def set_text_preprocessor(self, text_preprocessor):
        self.text_preprocessor = text_preprocessor

    def set_vocabulary_filter(self, vocabulary: Optional[Set[str]]) -> None:    
        
        self.vocabulary_filter = vocabulary

    def build_main_text(self, df: pd.DataFrame) -> pd.Series:
        texts = []
        for _, row in df.iterrows():    # tailor made, not generic
            title = safe_str(row.get("title"))
            desc = safe_str(row.get("description"))
            # rest is not needed since inconsistent anyways
            #skills = safe_str(row.get("skills"))
            #industry = safe_str(row.get("company_industry"))
            #raw_text = (2 * (title + " ")) + (2 * (skills + " ")) + desc + " " + industry
            raw_text = title + desc     # same as in Zipf
            processed = self.text_preprocessor.preprocess(raw_text)

            if self.vocabulary_filter is not None and len(self.vocabulary_filter) > 0:  # highly unlikely to be used
                tokens = processed.split()
                tokens = [t for t in tokens if t in self.vocabulary_filter]
                processed = " ".join(tokens)

            texts.append(processed)

        return pd.Series(texts, index=df.index)

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        # main_text
        df["main_text"] = self.build_main_text(df)

        # rest is not utilized (probably deprecated too)
        '''
        # salary
        df["min_amount"] = pd.to_numeric(df.get("min_amount", np.nan), errors="coerce")
        df["max_amount"] = pd.to_numeric(df.get("max_amount", np.nan), errors="coerce")
        df["salary_mid"] = (df["min_amount"].fillna(0) + df["max_amount"].fillna(0)) / 2
        df["salary_log"] = np.log1p(df["salary_mid"].clip(lower=0))

        # experience
        exp_series = df.get("experience_range")
        if exp_series is None:
            df["exp_min"] = np.nan
            df["exp_max"] = np.nan
        else:
            exp = exp_series.apply(parse_experience_range)
            df["exp_min"] = exp.apply(lambda t: t[0])
            df["exp_max"] = exp.apply(lambda t: t[1])

        # numerical columns
        numeric_cols = [
            "salary_log", "exp_min", "exp_max",
            "company_rating", "company_reviews_count", "vacancy_count"
        ]
        for col in numeric_cols:
            if col not in df.columns:
                df[col] = np.nan
            df[col] = pd.to_numeric(df[col], errors="coerce")

        # categorical columns
        cat_cols = ["job_type", "job_level", "job_function",
                    "company_industry", "is_remote"]
        for col in cat_cols:
            if col not in df.columns:
                df[col] = ""
            df[col] = df[col].astype(str).fillna("")
        '''
        return df
