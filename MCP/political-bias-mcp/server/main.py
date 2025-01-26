from mcp.server.fastmcp import FastMCP
from models import PoliticalBiasRequest, PoliticalBiasResponse
from llm_handler import analyze_text

mcp = FastMCP(name="political-bias-analyzer")

@mcp.tool()
def analyze_bias(request: PoliticalBiasRequest) -> PoliticalBiasResponse:
    return analyze_text(request.text, request.config)


if __name__ == "__main__":
    mcp.run()

