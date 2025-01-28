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
import math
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
    """
    Calculate bias severity using a more nuanced weighted combination of factors.
    
    Severity increases with:
    - Number of biased phrases
    - Intensity of sentiment imbalance
    - Contextual bias
    
    Returns a score between 0.0 and 1.0, where higher values indicate more significant bias.
    """
    logging.debug(f"Calculating severity with analysis: {analysis}")
    logging.debug(f"Using config: {config}")

    # Ensure biased_phrases is a list
    biased_phrases = analysis.get("biased_phrases", [])
    if not isinstance(biased_phrases, list):
        logging.warning(f"Invalid biased_phrases type: {type(biased_phrases)}")
        biased_phrases = []

    # No bias detected
    if not biased_phrases:
        return 0.0

    # Calculate severity for each biased phrase
    try:
        # Base severity calculation for each phrase
        def calculate_phrase_severity(phrase: Dict[str, str]) -> float:
            # Severity based on bias type
            type_severity_map = {
                "laden_term": 0.5,     # Emotionally charged language
                "framing": 0.4,         # Perspective-skewing language
                "context": 0.6,         # Contextual manipulation
                "unknown": 0.3          # Default for unclassified bias
            }
            
            # Get base severity for the phrase type
            base_severity = type_severity_map.get(phrase.get("type", "unknown"), 0.3)
            
            # Adjust severity based on phrase characteristics
            # For example, more extreme language increases severity
            extreme_keywords = ["always", "never", "worst", "best", "absolutely"]
            if any(keyword in phrase.get("phrase", "").lower() for keyword in extreme_keywords):
                base_severity *= 1.2
            
            return min(1.0, base_severity)

        # Calculate individual phrase severities
        phrase_severities = [calculate_phrase_severity(phrase) for phrase in biased_phrases]
        
        # Overall severity is the maximum of individual phrase severities
        severity = max(phrase_severities)
        
        # Additional context and sentiment adjustments
        sentiment_imbalance = abs(float(analysis.get("sentiment_imbalance", 0)))
        context_imbalance = float(analysis.get("context_imbalance", 0))
        
        # Adjust severity based on sentiment and context
        severity = min(1.0, severity + (sentiment_imbalance * 0.3) + (context_imbalance * 0.2))
        
        logging.debug(f"Severity calculation:")
        logging.debug(f"- Phrase Severities: {phrase_severities}")
        logging.debug(f"- Sentiment Imbalance: {sentiment_imbalance}")
        logging.debug(f"- Context Imbalance: {context_imbalance}")
        logging.debug(f"Final Severity: {severity}")
        
        return round(severity, 2)
    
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

            # Comprehensive fairness score calculation
            # Base fairness starts at 1.0
            fairness_score = 1.0

            # Phrase penalty: Logarithmic scaling with a softer approach
            phrase_penalty = min(0.3, math.log1p(num_phrases) * 0.1)
            fairness_score -= phrase_penalty

            # Sentiment imbalance: Use absolute value and cap
            sentiment_penalty = min(0.3, abs(sentiment_imbalance) * 0.4)
            fairness_score -= sentiment_penalty

            # Context imbalance: Soft penalty
            context_penalty = min(0.2, context_imbalance * 0.3)
            fairness_score -= context_penalty

            # Severity penalty: Scaled root to reduce harshness
            severity_penalty = min(0.3, math.sqrt(total_severity_score * 0.5))
            fairness_score -= severity_penalty

            # Ensure score doesn't go below 0.3 to prevent overly harsh penalties
            fairness_score = max(0.3, fairness_score)
            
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
