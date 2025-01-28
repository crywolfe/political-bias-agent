from typing import Dict, Any
from ollama import Client
from models import (
    PoliticalBiasResponse,
    BiasIndicator,
    MitigationRecommendation,
    PoliticalBiasRequest,
)
import json
import sys
import os
import re
from pydantic_ai import Agent
import logging
from typing import Optional

# Ensure logging directory exists
log_dir = os.path.join(os.path.dirname(__file__), '..', 'logs')
os.makedirs(log_dir, exist_ok=True)
log_path = os.path.join(log_dir, 'political_bias_analysis.log')

# Configure logging with file handler only
logging.basicConfig(
    filename=log_path,
    level=logging.DEBUG,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

client = Client(host="http://localhost:11434")

def calculate_severity(analysis: Dict[str, Any], config: Dict[str, Any]) -> float:
    """Calculate bias severity using weighted combination of factors and config thresholds"""
    logging.debug(f"Calculating severity with analysis: {analysis}")
    logging.debug(f"Using config: {config}")

    thresholds = config.get("thresholds", {})
    weights = config.get("weights", {})

    severity_threshold = thresholds.get("severity", 0.7)
    phrase_weight = weights.get("phrase_weight", 0.15)
    sentiment_weight = weights.get("sentiment_weight", 0.4)
    context_weight = weights.get("context_weight", 0.45)

    # Ensure biased_phrases is a list
    biased_phrases = analysis.get("biased_phrases", [])
    if not isinstance(biased_phrases, list):
        logging.warning(f"Invalid biased_phrases type: {type(biased_phrases)}")
        biased_phrases = []

    # Calculate severity with more robust checks
    try:
        severity = min(
            1.0,
            len(biased_phrases) * phrase_weight
            + abs(float(analysis.get("sentiment_imbalance", 0))) * sentiment_weight
            + float(analysis.get("context_imbalance", 0)) * context_weight
        )
        logging.debug(f"Calculated raw severity: {severity}")
        final_severity = severity if severity >= severity_threshold else 0.0
        logging.debug(f"Final severity after threshold: {final_severity}")
        return final_severity
    except (TypeError, ValueError) as e:
        logging.error(f"Error calculating severity: {e}")
        return 0.0

def extract_json_from_text(text: str) -> Dict[str, Any]:
    """Extract and parse JSON from text, handling various formats"""
    logging.debug(f"Attempting to extract JSON from text: {text}")

    # Try parsing the text directly as JSON first
    try:
        parsed_json = json.loads(text.strip())
        logging.debug(f"Successfully parsed direct JSON: {parsed_json}")
        return parsed_json
    except json.JSONDecodeError:
        logging.debug("Direct JSON parsing failed, trying regex methods")

    # Predefined extraction methods
    extraction_methods = [
        lambda t: re.search(r"```json\n(.*?)\n```", t, re.DOTALL),  # Markdown code block
        lambda t: re.search(r'\{.*?"biased_phrases".*?\}', t, re.DOTALL),  # JSON within text
    ]

    for method in extraction_methods:
        match = method(text)
        if match:
            try:
                # Extract JSON text
                json_text = match.group(1) if match.group(1) else match.group(0)
                json_text = json_text.strip()
                logging.debug(f"Extracted JSON text: {json_text}")
                
                # Attempt to parse JSON
                parsed_json = json.loads(json_text)
                
                # Validate parsed JSON structure
                if not isinstance(parsed_json, dict):
                    logging.warning(f"Invalid JSON structure: {parsed_json}")
                    continue
                
                # Ensure required keys exist with correct types
                parsed_json.setdefault("biased_phrases", [])
                parsed_json.setdefault("sentiment_imbalance", 0.0)
                parsed_json.setdefault("context_imbalance", 0.0)
                
                logging.debug(f"Successfully parsed JSON: {parsed_json}")
                return parsed_json
            
            except (json.JSONDecodeError, AttributeError) as e:
                logging.error(f"JSON parsing error: {str(e)}")
                continue

    # Fallback: default JSON structure if no valid JSON is found
    logging.warning("No valid JSON found. Returning default structure.")
    return {
        "biased_phrases": [],
        "sentiment_imbalance": 0.0,
        "context_imbalance": 0.0
    }

class PoliticalBiasAgent(Agent):
    """Agent for analyzing political bias in text."""

    def _get_mitigation_recommendation(
        self, phrase: Dict[str, str]
    ) -> MitigationRecommendation:
        mitigation_map = {
            "framing": {
                "type": "context_balance",
                "recommendation": f"Add counterbalance for '{phrase.get('phrase', 'text')}' framing to provide a balanced perspective.",
            },
            "laden_term": {
                "type": "neutral_terminology",
                "recommendation": f"Replace '{phrase.get('phrase', 'text')}' with neutral terminology to reduce emotional bias.",
            },
            "context": {
                "type": "perspective_addition",
                "recommendation": f"Provide additional context for '{phrase.get('phrase', 'text')}' to ensure comprehensive understanding.",
            },
        }
        bias_type = phrase.get("type", "unknown")
        mitigation = mitigation_map.get(
            bias_type,
            {
                "type": "general_debiasing",
                "recommendation": "Apply general debiasing techniques such as fact-checking and diverse perspective inclusion.",
            },
        )

        return MitigationRecommendation(**mitigation)

    def analyze_bias(self, text: str, config: Optional[dict] = None) -> PoliticalBiasResponse:
        # Validate input text
        if not text or not isinstance(text, str):
            logging.error(f"Invalid input text: {text}")
            return PoliticalBiasResponse(
                bias_indicators=[], mitigations=[], fairness_score=1.0
            )

        logging.info(f"Analyzing text for political bias: {text}")

        request = PoliticalBiasRequest(text=text, config=config)
        logging.debug(f"Request: {request}")

        # Use default config if not provided
        config = (
            request.config
            if request.config
            else PoliticalBiasRequest.model_config.get("config") or {}
        )

        # Detailed, structured prompt for bias analysis
        prompt = (
            "You are an expert in detecting political bias in text. Carefully analyze the following text and provide a detailed JSON response.\n\n"
            "ANALYSIS GUIDELINES:\n"
            "1. Identify specific phrases that demonstrate political bias\n"
            "2. Classify each biased phrase by type: 'framing', 'laden_term', or 'context'\n"
            "3. Assess overall sentiment and contextual imbalance\n\n"
            "REQUIRED JSON STRUCTURE:\n"
            "{\n"
            '    "biased_phrases": [\n'
            '        {"phrase": "specific biased text", "type": "bias_type"},\n'
            '        {"phrase": "another biased text", "type": "another_bias_type"}\n'
            "    ],\n"
            '    "sentiment_imbalance": float between -1 and 1,\n'
            '    "context_imbalance": float between 0 and 1\n'
            "}\n\n"
            "EXAMPLE:\n"
            '{\n'
            '    "biased_phrases": [\n'
            '        {"phrase": "tax cuts for the wealthy", "type": "laden_term"},\n'
            '        {"phrase": "sensible investments", "type": "framing"}\n'
            "    ],\n"
            '    "sentiment_imbalance": 0.6,\n'
            '    "context_imbalance": 0.4\n'
            "}\n\n"
            f"TEXT TO ANALYZE:\n{text}\n\n"
            "IMPORTANT: Respond ONLY with the JSON. No additional text or explanation."
        )

        logging.debug(f"Sending prompt to Ollama: {prompt}")
        logging.debug(f"Prompt length: {len(prompt)}")

        try:
            # Generate response from Ollama
            response = client.generate(
                model="llama3.1:latest",
                prompt=prompt,
                options={"temperature": 0.3, "format": "json"},
            )
            
            # Extract response text
            response_text = (
                response.get("response", "")
                if isinstance(response, dict)
                else response.response
                if hasattr(response, "response")
                else str(response)
            )
            
            logging.debug(f"LLM raw response: {response_text}")
            logging.debug(f"LLM response length: {len(response_text)}")

            # Parse JSON from response
            analysis = extract_json_from_text(response_text)
            logging.debug(f"Parsed JSON analysis: {analysis}")

            # If no biased phrases found, return default response
            if not analysis or not analysis.get("biased_phrases"):
                logging.warning("No biased phrases detected.")
                return PoliticalBiasResponse(
                    bias_indicators=[], mitigations=[], fairness_score=1.0
                )

            # Calculate severity
            severity_score = calculate_severity(analysis, config)
            logging.debug(f"Calculated severity score: {severity_score}")

            # Create bias indicators
            bias_indicators = [
                BiasIndicator(
                    type=phrase.get("type", "unknown"),
                    examples=[phrase.get("phrase")],
                    severity_score=calculate_severity({"biased_phrases": [phrase]}, config),
                )
                for phrase in analysis.get("biased_phrases", []) if phrase.get("phrase")
            ]
            logging.debug(f"Bias indicators: {bias_indicators}")

            # Calculate total severity with weighted components
            num_phrases = len(bias_indicators)
            total_severity_score = sum(indicator.severity_score for indicator in bias_indicators)
            sentiment_imbalance = abs(float(analysis.get("sentiment_imbalance", 0.0)))
            context_imbalance = float(analysis.get("context_imbalance", 0.0))

            # Weighted calculation of fairness score
            # Base penalty for number of biased phrases
            phrase_penalty = min(0.5, num_phrases * 0.15)
            
            # Penalty for sentiment and context imbalance
            sentiment_penalty = sentiment_imbalance * 0.3
            context_penalty = context_imbalance * 0.2
            
            # Severity-based penalty
            severity_penalty = min(0.5, total_severity_score)

            # Calculate fairness score
            fairness_score = max(0.0, 1.0 - (phrase_penalty + sentiment_penalty + context_penalty + severity_penalty))
            
            logging.debug(f"Fairness score components:")
            logging.debug(f"- Phrases: {phrase_penalty}")
            logging.debug(f"- Sentiment Imbalance: {sentiment_penalty}")
            logging.debug(f"- Context Imbalance: {context_penalty}")
            logging.debug(f"- Severity: {severity_penalty}")
            logging.debug(f"- Final Fairness Score: {fairness_score}")

            # Create response
            response = PoliticalBiasResponse(
                bias_indicators=bias_indicators,
                mitigations=[
                    self._get_mitigation_recommendation(phrase)
                    for phrase in analysis.get("biased_phrases", [])
                ],
                fairness_score=fairness_score,
            )
            logging.debug(f"Final PoliticalBiasResponse: {response.model_dump_json(indent=2)}")
            return response

        except Exception as e:
            logging.error(f"Unexpected error in bias analysis: {str(e)}", exc_info=True)
            return PoliticalBiasResponse(
                bias_indicators=[], mitigations=[], fairness_score=1.0
            )

# Update handler instantiation to use the Agent
political_bias_agent = PoliticalBiasAgent()
analyze_text = political_bias_agent.analyze_bias
