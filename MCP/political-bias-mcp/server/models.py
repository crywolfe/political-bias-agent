from pydantic import BaseModel
from typing import List, Optional

class PoliticalBiasRequest(BaseModel):
    text: str
    config: Optional[dict] = {"thresholds": {"severity": 0.7, "partisan_score": 0.65}}

class BiasIndicator(BaseModel):
    type: str  # "framing", "laden_terms", "context_imbalance"
    examples: List[str]
    severity_score: float

class MitigationRecommendation(BaseModel):
    type: str  # "neutral_terminology", "context_expansion"
    recommendation: str

class PoliticalBiasResponse(BaseModel):
    bias_indicators: List[BiasIndicator]
    mitigations: List[MitigationRecommendation]
    fairness_score: float
