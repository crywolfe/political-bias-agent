from typing import Dict, Any
from ollama import Client
from models import PoliticalBiasResponse, BiasIndicator, MitigationRecommendation, PoliticalBiasRequest
import json
import sys
import re

client = Client(host='http://localhost:11434')

def calculate_severity(analysis: Dict[str, Any], config: Dict[str, Any]) -> float:
    """Calculate bias severity using weighted combination of factors and config thresholds"""
    thresholds = config.get('thresholds', {})
    weights = config.get('weights', {})

    severity_threshold = thresholds.get('severity', 0.7)
    phrase_weight = weights.get('phrase_weight', 0.15)
    sentiment_weight = weights.get('sentiment_weight', 0.4)
    context_weight = weights.get('context_weight', 0.45)

    return min(1.0,  # Simplified severity calculation
        len(analysis.get('biased_phrases', [])) * phrase_weight +
        abs(analysis.get('sentiment_imbalance', 0)) * sentiment_weight +
        analysis.get('context_imbalance', 0) * context_weight
    ) if min(1.0, # Apply threshold directly in return
        len(analysis.get('biased_phrases', [])) * phrase_weight +
        abs(analysis.get('sentiment_imbalance', 0)) * sentiment_weight +
        analysis.get('context_imbalance', 0) * context_weight
    ) >= severity_threshold else 0.0

def extract_json_from_text(text: str) -> Dict[str, Any]:
    """Extract and parse JSON from text, handling various formats"""
    
    # Define extraction methods in order of preference
    extraction_methods = [
        lambda t: re.search(r'```json\n(.*?)\n```', t, re.DOTALL), # Markdown code block
        lambda t: re.search(r'\{.*?"biased_phrases".*?\}', t, re.DOTALL), # JSON within text
        lambda t: t # Direct JSON
    ]

    for method in extraction_methods:
        match = method(text)
        if match:
            try:
                json_text = match.group(1).strip() if hasattr(match, 'group') else match
                return json.loads(json_text)
            except (json.JSONDecodeError, AttributeError): # Handle both JSON errors and group(1) errors
                continue # Proceed to the next extraction method if parsing fails

    # Fallback: default JSON structure if no valid JSON is found
    return {"biased_phrases": [], "sentiment_imbalance": 0.0, "context_imbalance": 0.0}


class LLMHandler:
    def _get_mitigation_recommendation(self, phrase: Dict[str, str]) -> MitigationRecommendation:
        mitigation_map = {
            'framing': {
                'type': 'context_balance',
                'recommendation': f"Add counterbalance for '{phrase.get('phrase', 'text')}' framing to provide a balanced perspective."
            },
            'laden_term': {
                'type': 'neutral_terminology',
                'recommendation': f"Replace '{phrase.get('phrase', 'text')}' with neutral terminology to reduce emotional bias."
            },
            'context': {
                'type': 'perspective_addition',
                'recommendation': f"Provide additional context for '{phrase.get('phrase', 'text')}' to ensure comprehensive understanding."
            }
        }
        bias_type = phrase.get('type')
        mitigation = mitigation_map.get(bias_type, {
            'type': 'general_debiasing',
            'recommendation': "Apply general debiasing techniques such as fact-checking and diverse perspective inclusion."
        })

        return MitigationRecommendation(**mitigation)

    def analyze_text(self, text: str, config: Dict[str, Any]) -> PoliticalBiasResponse:
        # Use default config if not provided
        if not config:
            config = PoliticalBiasRequest.model_config.get("config") or {}

        prompt = f'Analyze this political text for biases. Provide a JSON response with the following structure:\\n' \
                 f'{{\\n' \
                 f'    "biased_phrases": [{{"phrase": string, "type": "framing|laden_term|context"}}],\\n' \
                 f'    "sentiment_imbalance": float (-1 to 1),\\n' \
                 f'    "context_imbalance": float (0-1)\\n' \
                 f'}}\\n\\n' \
                 f'Analyze the bias in this text, identifying specific phrases that demonstrate bias, their type, and the overall sentiment and context imbalance.\\n\\n' \
                 f'Text: {text[:2000]}\\n\\n' \
                 f'IMPORTANT: Respond ONLY with the JSON, without any additional text or explanation.'

        print(f"Sending prompt to Ollama: {prompt}", file=sys.stderr)

        analysis = {
            "biased_phrases": [],
            "sentiment_imbalance": 0.0,
            "context_imbalance": 0.0
        }

        try:
            response = client.generate(
                model='llama3.1:latest',
                prompt=prompt,
                options={'temperature': 0.3, 'format': 'json'}
            )
            response_text = response.get('response', '') if isinstance(response, dict) else response.response if hasattr(response, 'response') else str(response)
            analysis = extract_json_from_text(response_text)
        except Exception as e: # Added except block here
            print(f"LLM call or JSON parsing error: {str(e)}", file=sys.stderr)
            analysis = {} # Ensure analysis is initialized even in error case

        if not analysis.get('biased_phrases'):
            print("No biased phrases found in analysis, returning default bias response.", file=sys.stderr)
            return PoliticalBiasResponse(
                bias_indicators=[],
                mitigations=[],
                fairness_score=1.0
            )

        severity_score = calculate_severity(analysis, config)
        print(f"Calculated severity score: {severity_score}", file=sys.stderr)


        return PoliticalBiasResponse(
            bias_indicators=[
                BiasIndicator(
                    type=phrase.get('type', 'unknown'),
                    examples=[phrase.get('phrase', 'N/A')],
                    severity_score=severity_score
                ) for phrase in analysis.get('biased_phrases', [])
            ],
            mitigations=[
                self._get_mitigation_recommendation(phrase)
                for phrase in analysis.get('biased_phrases', [])
            ],
            fairness_score=1.0 - severity_score
        )

handler = LLMHandler()
analyze_text = handler.analyze_text
