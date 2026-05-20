from typing import List, Optional

import pandas as pd

class ColumnCleaner:

    def __init__(self,
                 empty_threshold: float = 0.9,
                 column_to_drop_name: Optional[List[str]] | None = None,
                 debug: bool = True
                 ) -> None:
        self.empty_threshold = empty_threshold
        self.column_to_drop_name = column_to_drop_name
        self.debug = debug

    def _is_column_to_drop(self, name: str) -> bool:
        lower = name.lower()
        if self.column_to_drop_name == None:    #if there are no columns to drop -> return
            return False
        for x in self.column_to_drop_name:
            if x in lower:
                return True
        return False

    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        df_clean = df.copy()

        # drop given columns
        columns_to_drop = [c for c in df_clean.columns if self._is_column_to_drop(c)]
        if columns_to_drop:
            if self.debug: print(f"Dropped columns: {columns_to_drop}")
            df_clean = df_clean.drop(columns=columns_to_drop, errors="ignore")

        # drop sparse columns if less than empty_threshold
        is_empty = df_clean.apply(
            lambda col: col.isna() | (col.astype(str).str.strip() == "")
        )
        frac_empty = is_empty.mean(axis=0)
        sparse_cols = frac_empty[frac_empty > self.empty_threshold].index.tolist()
        if sparse_cols:
            if self.debug:
                print(
                    f"Dropped sparse columns with more than {self.empty_threshold * 100:.0f}% empty: "
                    f"{sparse_cols}"
                )
            df_clean = df_clean.drop(columns=sparse_cols, errors="ignore")

        if self.debug:
            print("\nRemaining columns after cleaning:")
            print(list(df_clean.columns))
        return df_clean