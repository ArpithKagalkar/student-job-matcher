from dataclasses import dataclass


@dataclass
class DomainEligibilityConfig:
    label_col: str = "source"
    alpha_semantic: float = 0.7
    beta_domain: float = 0.3
    hard_domain_filter: bool = True
    domain_model_variant: str = "svm"  # or "logreg"
    verbose: bool = True