from mcp.server.fastmcp import FastMCP
from models import PoliticalBiasRequest, PoliticalBiasResponse
from llm_handler import analyze_text

mcp = FastMCP(name="political-bias-analyzer")

@mcp.tool()
def analyze_bias(request: PoliticalBiasRequest) -> PoliticalBiasResponse:
    """Tool to analyze political bias using the PoliticalBiasAgent."""
    # Extract text and config from the request
    text = request.text
    config = request.config if request.config is not None else {}
    return analyze_text(text, config)

if __name__ == "__main__":
    mcp.run()
