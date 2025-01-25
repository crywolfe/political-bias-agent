from typing import Dict, Any
from ollama import Client
from models import PoliticalBiasResponse, BiasIndicator, MitigationRecommendation
import os
import json
import sys
import re

client = Client(host='http://localhost:11434')

def initialize_llm():
    # No initialization needed for Ollama - just ensure service is running
    print("Initializing LLM", file=sys.stderr)

def calculate_severity(analysis: Dict[str, Any], config: Dict[str, Any]) -> float:
    """Calculate bias severity using weighted combination of factors and config thresholds"""
    severity_threshold = config.get('thresholds', {}).get('severity', 0.7)
    
    base_severity = min(1.0,
        # Base weights
        len(analysis.get('biased_phrases', [])) * 0.15 +  # Increased weight for multiple phrases
        abs(analysis.get('sentiment_imbalance', 0)) * 0.4 +  # Higher weight for sentiment polarity
        analysis.get('context_imbalance', 0) * 0.45  # Adjusted context weight
    )
    
    # Apply threshold
    return base_severity if base_severity >= severity_threshold else 0.0

def extract_json_from_text(text: str) -> Dict[str, Any]:
    """Extract and parse JSON from text, handling various formats"""
    print(f"Attempting to extract JSON from text: {text}", file=sys.stderr)
    
    # Try extracting from markdown code block
    code_block_match = re.search(r'```json\n(.*?)```', text, re.DOTALL)
    if code_block_match:
        try:
            json_text = code_block_match.group(1).strip()
            print(f"Extracted JSON from code block: {json_text}", file=sys.stderr)
            return json.loads(json_text)
        except json.JSONDecodeError as e:
            print(f"Code block JSON parsing error: {e}", file=sys.stderr)

    # Try direct JSON parsing
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        print("Direct JSON parsing failed", file=sys.stderr)

    # Try parsing JSON within text
    json_match = re.search(r'\{.*?"biased_phrases".*?\}', text, re.DOTALL)
    if json_match:
        try:
            json_text = json_match.group(0)
            print(f"Extracted JSON from text: {json_text}", file=sys.stderr)
            return json.loads(json_text)
        except json.JSONDecodeError as e:
            print(f"Text JSON parsing error: {e}", file=sys.stderr)

    # Fallback: create a default structure if no valid JSON is found
    print("No valid JSON found. Using default structure.", file=sys.stderr)
    return {
        "biased_phrases": [],
        "sentiment_imbalance": 0.0,
        "context_imbalance": 0.0
    }

def analyze_text(text: str, config: Dict[str, Any]) -> PoliticalBiasResponse:
    initialize_llm()

    prompt = f"""Analyze this political text for biases. Provide a JSON response with the following structure:
    {{
        "biased_phrases": [{{"phrase": string, "type": "framing|laden_term|context"}}],
        "sentiment_imbalance": float (-1 to 1),
        "context_imbalance": float (0-1)
    }}

    Analyze the bias in this text, identifying specific phrases that demonstrate bias, their type, and the overall sentiment and context imbalance.

    Text: {text[:2000]}

    IMPORTANT: Respond ONLY with the JSON, without any additional text or explanation."""

    print(f"Sending prompt to Ollama: {prompt}", file=sys.stderr)

    try:
        response = client.generate(
            model='llama3.1:latest',
            prompt=prompt,
            options={
                'temperature': 0.3,
                'format': 'json'
            }
        )
        print(f"Raw response from Ollama: {response}", file=sys.stderr)
        
        # Try different ways of accessing the response
        if isinstance(response, dict):
            response_text = response.get('response', '')
        elif hasattr(response, 'response'):
            response_text = response.response
        else:
            response_text = str(response)
        
        print(f"Response text: {response_text}", file=sys.stderr)
        
        try:
            # Extract and parse JSON from the response
            analysis = extract_json_from_text(response_text)
            print(f"Parsed analysis: {analysis}", file=sys.stderr)
        except Exception as json_err:
            print(f"JSON Parsing Error: {json_err}", file=sys.stderr)
            analysis = {
                "biased_phrases": [],
                "sentiment_imbalance": 0.0,
                "context_imbalance": 0.0
            }

        # Ensure the analysis has the required structure
        if not analysis.get('biased_phrases'):
            print("No biased phrases found", file=sys.stderr)

        return PoliticalBiasResponse(
            bias_indicators=[
                BiasIndicator(
                    type=phrase.get('type', 'unknown'),
                    examples=[phrase.get('phrase', 'N/A')],
                    severity_score=calculate_severity(analysis, config)
                ) for phrase in analysis.get('biased_phrases', [])
            ],
            mitigations=[
                MitigationRecommendation(
                    type=("context_balance" if phrase.get('type') == 'framing' else
                          "neutral_terminology" if phrase.get('type') == 'laden_term' else
                          "perspective_addition"),
                    recommendation=
                        (f"Add counterbalance for '{phrase.get('phrase', 'text')}' framing" if phrase.get('type') == 'framing' else
                         f"Replace '{phrase.get('phrase', 'text')}' with neutral terminology" if phrase.get('type') == 'laden_term' else
                         f"Provide additional context for '{phrase.get('phrase', 'text')}'")
                ) for phrase in analysis.get('biased_phrases', [])
            ],
            fairness_score=1.0 - calculate_severity(analysis, config)
        )
    except Exception as e:
        print(f"Unexpected Error: {str(e)}", file=sys.stderr)
        return PoliticalBiasResponse(
            bias_indicators=[],
            mitigations=[],
            fairness_score=0.0
        )
