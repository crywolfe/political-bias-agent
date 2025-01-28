# Integration Plan for pydantic-ai Agents in Political Bias Analyzer MCP Server

## 1. Codebase Analysis and Integration Points

The Political Bias Analyzer MCP server is designed to analyze text for political bias. Key components include:

-   `main.py`: Defines the MCP server and tool endpoints using `fastmcp`.
-   `models.py`: Specifies data models using `pydantic` for request and response structures, ensuring type validation.
-   `llm_handler.py`: Contains the core logic for bias analysis, interacting with an LLM (Ollama) to process text and determine bias indicators.

**Ideal Integration Points for pydantic-ai Agents:**

1.  **Encapsulating LLM Interaction in `llm_handler.py`**: The `analyze_text` function in `llm_handler.py` is a prime candidate to be refactored into a `pydantic-ai` agent. This agent would manage the interaction with the Ollama LLM, prompt construction, response parsing, and bias analysis logic.

2.  **Tool Definition in `main.py`**: The `@mcp.tool()` decorator in `main.py` can be adapted to directly utilize a `pydantic-ai` agent. This would streamline the tool definition process and enhance type safety for tool inputs and outputs.

## 2. Proposed Integration Strategy

The strategy is to introduce `pydantic-ai` agents to encapsulate the core bias analysis logic and to formalize the tool definition within the MCP server. This approach aims to:

-   **Improve Code Maintainability**: By structuring the bias analysis logic within a `pydantic-ai` agent, the code becomes more modular, readable, and easier to maintain.
-   **Enhance Type Safety and Validation**: Leverage `pydantic-ai`'s integration with Pydantic to ensure strict type checking and validation for agent inputs and outputs, reducing runtime errors and improving data integrity.
-   **Clarify Agent Interactions**: Define clear interfaces for agent interactions using Pydantic models, making it easier to understand how to interact with the bias analysis agent.

**Steps for Integration:**

1.  **Define `PoliticalBiasAgent`**: Create a new class `PoliticalBiasAgent` in `llm_handler.py` that inherits from `pydantic_ai.BaseAgent`. This agent will encapsulate the `analyze_text` functionality.

2.  **Move Analysis Logic to Agent**: Refactor the `analyze_text` function's logic into a method within `PoliticalBiasAgent`. This method will take `PoliticalBiasRequest` as input and return `PoliticalBiasResponse`, leveraging Pydantic models for type safety.

3.  **Update Tool Definition in `main.py`**: Modify the `analyze_bias` tool in `main.py` to instantiate and use the `PoliticalBiasAgent` to perform bias analysis.

4.  **Refine Input/Output Models**: Ensure that `PoliticalBiasRequest` and `PoliticalBiasResponse` models in `models.py` are fully compatible with `pydantic-ai` for seamless data handling and validation.

## 3. Example Agent Definitions

```python
# Example Agent Definition in llm_handler.py using pydantic-ai

from pydantic_ai import Agent
from models import PoliticalBiasRequest, PoliticalBiasResponse

class PoliticalBiasAgent(BaseAgent):
    \"\"\"Agent for analyzing political bias in text.\"\"\"

    def analyze_bias(self, request: PoliticalBiasRequest) -> PoliticalBiasResponse:
        \"\"\"Analyzes the given text for political bias and returns a structured response.\"\"\"
        # [Implementation of bias analysis logic using Ollama and Pydantic models]
        pass # Implementation to be detailed in code snippets
```

## 4. Illustrative Code Snippets

**Snippet 1: Defining `PoliticalBiasAgent` in `llm_handler.py`**

```python
# llm_handler.py

from pydantic_ai import Agent
from models import PoliticalBiasRequest, PoliticalBiasResponse
from typing import Dict, Any
from ollama import Client
import json
import sys
import re

client = Client(host='http://localhost:11434')

def calculate_severity(analysis: Dict[str, Any], config: Dict[str, Any]) -> float:
    \"\"\"Calculate bias severity using weighted combination of factors and config thresholds\"\"\"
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
    \"\"\"Extract and parse JSON from text, handling various formats\"\"\"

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
    return {\"biased_phrases\": [], \"sentiment_imbalance\": 0.0, \"context_imbalance\": 0.0}


class PoliticalBiasAgent(BaseAgent):
    \"\"\"Agent for analyzing political bias in text.\"\"\"

    def analyze_bias(self, request: PoliticalBiasRequest) -> PoliticalBiasResponse:
        \"\"\"Analyzes the given text for political bias and returns a structured response.\"\"\"
        prompt = f'Analyze this political text for biases. Provide a JSON response with the following structure:\\n' \
                 f'{{\\n' \
                 f'    \"biased_phrases\": [{{\"phrase\": string, \"type\": \"framing|laden_term|context\"}}],\\n' \
                 f'    \"sentiment_imbalance\": float (-1 to 1),\\n' \
                 f'    \"context_imbalance\": float (0-1)\\n' \
                 f'}}\\n\\n' \
                 f'Analyze the bias in this text, identifying specific phrases that demonstrate bias, their type, and the overall sentiment and context imbalance.\\n\\n' \
                 f'Text: {request.text[:2000]}\\n\\n' \
                 f'IMPORTANT: Respond ONLY with the JSON, without any additional text or explanation.'

        analysis = {
            \"biased_phrases\": [],
            \"sentiment_imbalance\": 0.0,
            \"context_imbalance\": 0.0
        }

        try:
            response = client.generate(
                model='llama3.1:latest',
                prompt=prompt,
                options={'temperature': 0.3, 'format': 'json'}
            )
            response_text = response.get('response', '') if isinstance(response, dict) else response.response if hasattr(response, 'response') else str(response)
            analysis = extract_json_from_text(response_text)
        except Exception as e:
            print(f\"LLM call or JSON parsing error: {str(e)}\", file=sys.stderr)
            analysis = {}

        if not analysis.get('biased_phrases'):
            print(\"No biased phrases found in analysis, returning default bias response.\", file=sys.stderr)
            return PoliticalBiasResponse(
                bias_indicators=[],
                mitigations=[],
                fairness_score=1.0
            )

        severity_score = calculate_severity(analysis, request.config)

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


# Update handler instantiation to use the Agent
political_bias_agent = PoliticalBiasAgent()
analyze_text = political_bias_agent.analyze_bias # Assign agent method for use in main.py
```

**Snippet 2: Updating Tool Definition in `main.py`**

```python
# main.py
from mcp.server.fastmcp import FastMCP
from models import PoliticalBiasRequest, PoliticalBiasResponse
from llm_handler import analyze_text # Now refers to the agent's method

mcp = FastMCP(name="political-bias-analyzer")

@mcp.tool()
def analyze_bias(request: PoliticalBiasRequest) -> PoliticalBiasResponse:
    \"\"\"Tool to analyze political bias using the PoliticalBiasAgent.\"\"\"
    return analyze_text(request) # Directly call the agent's analyze_bias method


if __name__ == "__main__":
    mcp.run()
```

## 5. Running the Server in Development Mode

To run the MCP server in development mode, which is ideal for testing and debugging, you can use the `mcp dev` command provided by the MCP CLI. This command simplifies the process of running your server and automatically reloads it on code changes.

1.  **Navigate to the server directory:**

    Open your terminal and navigate to the `MCP/political-bias-mcp/server` directory:

    ```bash
    cd MCP/political-bias-mcp/server
    ```

2.  **Run the server using `mcp dev`:**

    Execute the following command to start the server in development mode:

    ```bash
    mcp dev main.py
    ```

    This command will start the MCP server. The `mcp dev` command automatically handles reloading the server whenever you modify the code, making it convenient for development.

    The server will be accessible for MCP clients to connect and utilize the `analyze_bias` tool.

## 6. Conclusion

Integrating `pydantic-ai` agents into the Political Bias Analyzer MCP server offers a structured approach to managing the bias analysis logic. By encapsulating the LLM interaction and analysis within a `PoliticalBiasAgent`, we can improve code organization, maintainability, and type safety. The use of Pydantic models ensures clear input and output interfaces, enhancing the overall robustness and clarity of the server architecture.

This plan provides a solid foundation for formally introducing `pydantic-ai` agents into the codebase, paving the way for more advanced agent-based features and improvements in the future.