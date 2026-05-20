from dataclasses import dataclass


@dataclass(frozen=True)
class EligibilitySetting:
    name: str
    alpha_semantic: float
    beta_domain: float