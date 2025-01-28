# Political Bias Analyzer MCP Server

This MCP server provides a tool to analyze the political bias of a given text.

## Installation

1.  **Navigate to the server directory:**

    ```bash
    cd MCP/political-bias-mcp/server
    ```

2.  **Install dependencies:**
    Ensure you have `pip` installed. If not, install it first. Then run:

    ```bash
    pip install -r requirements.txt
    ```
    Create a `requirements.txt` file in the `MCP/political-bias-mcp/server` directory with the following dependencies:

    ```
    fastmcp
    uvicorn
    pandas
    numpy
    ollama
    pydantic
    ```

    *(Note: It's recommended to use a virtual environment to manage dependencies.)*

3.  **Ensure Ollama is running:**
    This server uses the `llama3.1:latest` model from Ollama. Make sure you have Ollama installed and running, and that the `llama3.1:latest` model is available. The server connects to Ollama at `http://localhost:11434`.

## Running the Server

1.  **Navigate to the server directory:**

    ```bash
    cd MCP/political-bias-mcp/server
    ```

2.  **Run the server using uvicorn:**

    ```bash
    uvicorn main:mcp_server --reload
    ```

    This command starts the MCP server. The `--reload` flag is useful for development as it automatically restarts the server when you make code changes.

    The server will be accessible for MCP clients.

## Tools

### `analyze_bias`

This tool analyzes the political bias of the input text.

**Input:**

*   `text` (string, required): The text to be analyzed.
*   `config` (dictionary, optional): Configuration parameters for the analysis.
    *   `thresholds` (dictionary, optional): Thresholds for bias detection.
        *   `severity` (float, optional, default: 0.7): Threshold for overall bias severity.
        *   `partisan_score` (float, optional, default: 0.65): Threshold for partisan score (not currently used).
    *   `weights` (dictionary, optional): Weights for severity calculation factors.
        *   `phrase_weight` (float, optional, default: 0.15): Weight for biased phrases count.
        *   `sentiment_weight` (float, optional, default: 0.4): Weight for sentiment imbalance.
        *   `context_weight` (float, optional, default: 0.45): Weight for context imbalance.

**Output:**

*   `PoliticalBiasResponse`: An object containing the analysis results, with the following structure:

    ```json
    {
      "bias_indicators": [
        {
          "type": "string",  // "framing", "laden_terms", "context_imbalance"
          "examples": ["string"],
          "severity_score": "float"
        }
      ],
      "mitigations": [
        {
          "type": "string",  // "neutral_terminology", "context_expansion", "perspective_addition"
          "recommendation": "string"
        }
      ],
      "fairness_score": "float"
    }
    ```
    *   `bias_indicators`: A list of identified bias indicators.
    *   `mitigations`: A list of recommendations to mitigate the identified biases.
    *   `fairness_score`: A score indicating the fairness of the text (higher is better).

**Fairness Score Calculation:**
The fairness score is calculated using a comprehensive approach that considers:
- Number of biased phrases (with logarithmic scaling)
- Sentiment imbalance
- Context imbalance
- Severity of bias

The calculation ensures a minimum score of 0.3 to prevent overly harsh penalties while providing a nuanced assessment of text bias.

**Example Usage (from an MCP client):**

```json
{
  "server_name": "political-bias-analyzer",
  "tool_name": "analyze_bias",
  "arguments": {
    "text": "This is an example text to analyze for political bias.",
    "config": {
      "thresholds": {
        "severity": 0.8,
        "partisan_score": 0.7
      },
      "weights": {
        "phrase_weight": 0.2,
        "sentiment_weight": 0.5,
        "context_weight": 0.3
      }
    }
  }
}
```

**Notes:**

*   Ensure that Ollama is installed, running, and the `llama3.1:latest` model is available.
*   The `config` parameter is optional. If not provided, default thresholds will be used.
*   For more details, refer to the source code in `llm_handler.py` and `models.py`.

This README provides instructions for basic setup and usage. For advanced configurations or troubleshooting, refer to the MCP documentation and the server's source code.