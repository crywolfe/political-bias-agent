from pydantic import BaseModel
from typing import List, Optional

class PoliticalBiasRequest(BaseModel):
    """
    Request model for political bias analysis.

    Attributes:
        text (str): The text to be analyzed for political bias.
        config (Optional[dict]): Configuration parameters for bias analysis.
            Defaults to predefined thresholds and weights.
            Configuration includes:
                thresholds (dict): Threshold values for bias severity and partisan score.
                    severity (float): Threshold for overall bias severity.
                    partisan_score (float): Threshold for partisan bias score (if applicable).
                weights (dict): Weights for different factors in bias calculation.
                    phrase_weight (float): Weight for biased phrases.
                    sentiment_weight (float): Weight for sentiment imbalance.
                    context_weight (float): Weight for context imbalance.
    """
    text: str
    config: Optional[dict] = {
        "thresholds": {"severity": 0.7, "partisan_score": 0.65},
        "weights": {
            "phrase_weight": 0.15,
            "sentiment_weight": 0.4,
            "context_weight": 0.45
        }
    }

class BiasIndicator(BaseModel):
    """
    Model representing an indicator of bias found in the text.

    Attributes:
        type (str): The type of bias indicated (e.g., "framing", "laden_terms", "context_imbalance").
        examples (List[str]): Example phrases from the text that demonstrate the bias.
        severity_score (float): A score indicating the severity of the bias.
    """
    type: str  # "framing", "laden_terms", "context_imbalance"
    examples: List[str]
    severity_score: float


class MitigationRecommendation(BaseModel):
    """
    Model representing a recommendation for mitigating identified bias.

    Attributes:
        type (str): The type of mitigation recommended (e.g., "neutral_terminology", "context_expansion").
        recommendation (str): Text describing the mitigation recommendation.
    """
    type: str  # "neutral_terminology", "context_expansion"
    recommendation: str


class PoliticalBiasResponse(BaseModel):
    """
    Response model for political bias analysis.

    Attributes:
        bias_indicators (List[BiasIndicator]): A list of bias indicators identified in the text.
        mitigations (List[MitigationRecommendation]): A list of mitigation recommendations for the identified biases.
        fairness_score (float): An overall fairness score for the text, based on the bias analysis.
    """
    bias_indicators: List[BiasIndicator]
    mitigations: List[MitigationRecommendation]
    fairness_score: float
