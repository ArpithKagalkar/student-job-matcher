from dataclasses import dataclass


@dataclass
class DomainModelConfig:

    label_col: str = "source"
    C_logreg: float = 1.0
    C_svm: float = 1.0
    max_iter: int = 2000
    use_class_weight_balanced: bool = True
    verbose: bool = True
    default_vec_name: str = "tfidf"