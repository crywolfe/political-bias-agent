import os
from fastapi import FastAPI
from mcp.server.fastmcp import FastMCP
from models import PoliticalBiasRequest, PoliticalBiasResponse
from llm_handler import analyze_text

app = FastAPI()
mcp_server = FastMCP(
    name="political-bias-analyzer",
    dependencies=["pandas", "numpy"]
)


@app.post("/analyze", response_model=PoliticalBiasResponse)
async def analyze_bias(request: PoliticalBiasRequest):
    return analyze_text(request.text, request.config)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
