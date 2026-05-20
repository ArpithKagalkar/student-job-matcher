from dataclasses import dataclass
from evaluation.eligibility_setting import EligibilitySetting

@dataclass(frozen=True)
class RunSpec:
    vec_name: str
    setting: EligibilitySetting

    @property
    def run_id(self) -> str:
        return f"{self.vec_name}__{self.setting.name}"