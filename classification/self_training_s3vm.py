
from __future__ import annotations

from typing import Optional, List, Dict, Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.svm import SVC


class SelfTrainingS3VM(BaseEstimator, ClassifierMixin):


    def __init__(
        self,
        base_estimator: Optional[SVC] = None,
        max_iter: int = 20,
        add_per_iter: int = 50,
        min_margin: float = 0.5,
        verbose: bool = True,
        random_state: Optional[int] = None,
    ) -> None:
        self.base_estimator = base_estimator
        self.max_iter = max_iter
        self.add_per_iter = add_per_iter
        self.min_margin = min_margin
        self.verbose = verbose
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray):
        X = np.asarray(X)
        y = np.asarray(y)

        labeled_mask = y != -1
        unlabeled_mask = ~labeled_mask

        X_l = X[labeled_mask]
        y_l = y[labeled_mask]
        X_u = X[unlabeled_mask]

        if X_l.shape[0] == 0:
            raise ValueError("No labeled samples provided (y != -1).")

        if self.base_estimator is None:
            base = SVC(
                kernel="rbf",
                C=1.0,
                class_weight="balanced",
                probability=False,
                random_state=self.random_state,
            )
        else:
            base = clone(self.base_estimator)

        base.fit(X_l, y_l)
        self.estimator_ = base

        n_labeled = X_l.shape[0]
        n_unlabeled = X_u.shape[0]

        self.history_: List[Dict[str, Any]] = []
        if self.verbose:
            print(
                f"[SelfTrainingS3VM] Starting fit(): "
                f"{n_labeled} labeled, {n_unlabeled} unlabeled samples."
            )

        for it in range(self.max_iter):
            if X_u.shape[0] == 0:
                if self.verbose:
                    print(f"[SelfTrainingS3VM] No unlabeled samples left at iter {it}.")
                break

            scores = self.estimator_.decision_function(X_u)
            margins = np.abs(scores)

            order = np.argsort(-margins)
            confident = np.where(margins[order] >= self.min_margin)[0]

            if confident.size == 0:
                if self.verbose:
                    print(
                        f"[SelfTrainingS3VM] Iteration {it}: "
                        f"no unlabeled samples above min_margin={self.min_margin}. Stopping."
                    )
                break

            k = min(self.add_per_iter, confident.size)
            chosen_rel = order[confident[:k]]

            X_new = X_u[chosen_rel]
            y_new = (scores[chosen_rel] >= 0).astype(int)

            pos_added = int((y_new == 1).sum())
            neg_added = int((y_new == 0).sum())

            if self.verbose:
                print(
                    f"[SelfTrainingS3VM] Iteration {it}: adding {k} pseudo-labeled samples "
                    f"(pos={pos_added}, neg={neg_added}). "
                    f"Remaining unlabeled: {X_u.shape[0] - k}"
                )

            X_l = np.vstack([X_l, X_new])
            y_l = np.concatenate([y_l, y_new])

            keep_mask = np.ones(X_u.shape[0], dtype=bool)
            keep_mask[chosen_rel] = False
            X_u = X_u[keep_mask]

            base = clone(base)
            base.fit(X_l, y_l)
            self.estimator_ = base

            self.history_.append(
                {
                    "iter": it,
                    "n_labeled": X_l.shape[0],
                    "n_unlabeled": X_u.shape[0],
                    "added_this_iter": int(k),
                    "pos_added": pos_added,
                    "neg_added": neg_added,
                }
            )

        if self.verbose:
            print(
                f"[SelfTrainingS3VM] Finished self-training: "
                f"total labeled={X_l.shape[0]}, remaining unlabeled={X_u.shape[0]}"
            )

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.estimator_.predict(X)

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        return self.estimator_.decision_function(X)
