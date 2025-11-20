import logging
import os
from typing import Optional

import vertexai
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator
from vertexai.preview.generative_models import GenerativeModel, GenerationResponse
from dotenv import load_dotenv


load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def str_to_bool(value: str, *, default: bool = True) -> bool:
    """Convert truthy strings to booleans."""
    normalized = value.strip().lower()
    if not normalized:
        return default
    return normalized in {"1", "true", "t", "yes", "y", "on"}


USE_VERTEX_AI = str_to_bool(os.getenv("GOOGLE_GENAI_USE_VERTEXAI", "true"))
PROJECT_ID = os.getenv("GOOGLE_CLOUD_PROJECT", "")
LOCATION = os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1")

# CORS configuration - restrict origins in production
ALLOWED_ORIGINS = os.getenv("CORS_ALLOWED_ORIGINS", "*")
if ALLOWED_ORIGINS == "*":
    logger.warning("CORS is configured to allow all origins. Restrict this in production.")
    cors_origins = ["*"]
else:
    cors_origins = [origin.strip() for origin in ALLOWED_ORIGINS.split(",") if origin.strip()]

# Validate required environment variables
if USE_VERTEX_AI and not PROJECT_ID:
    logger.warning("GOOGLE_CLOUD_PROJECT is not set. Vertex AI may not work correctly.")

_vertex_ai_initialized = False
_model: Optional[GenerativeModel] = None


def initialize_vertex_ai() -> Optional[GenerativeModel]:
    """Initialize Vertex AI with project and location (only once)."""
    global _vertex_ai_initialized, _model

    if not USE_VERTEX_AI:
        logger.info("GOOGLE_GENAI_USE_VERTEXAI is disabled; skipping Vertex AI initialization.")
        return None

    if not _vertex_ai_initialized:
        if not PROJECT_ID:
            logger.error("GOOGLE_CLOUD_PROJECT is required but not set.")
            return None
        try:
            vertexai.init(project=PROJECT_ID, location=LOCATION)
            _vertex_ai_initialized = True
            _model = GenerativeModel("gemini-2.0-flash")
            logger.info(f"Vertex AI initialized for project: {PROJECT_ID}, location: {LOCATION}")
        except Exception as exc:
            logger.error(f"Failed to initialize Vertex AI: {exc}", exc_info=True)
            _vertex_ai_initialized = False
            return None

    return _model


def extract_text(response: GenerationResponse) -> str:
    """Extract the text from a `GenerationResponse`."""
    if hasattr(response, "text") and response.text:
        return response.text

    candidates = getattr(response, "candidates", None)
    if not candidates:
        return ""

    # Concatenate all text parts from the first candidate by default.
    parts = getattr(candidates[0], "content", getattr(candidates[0], "contents", []))
    if not parts:
        return ""

    text_chunks = []
    for part in parts.parts if hasattr(parts, "parts") else parts:
        text = getattr(part, "text", None)
        if text:
            text_chunks.append(text)

    return "\n".join(text_chunks).strip()


class ChatRequest(BaseModel):
    message: str
    context: Optional[str] = None

    @field_validator("message")
    @classmethod
    def validate_message(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("Message must not be empty")
        if len(v) > 10000:
            raise ValueError("Message exceeds maximum length of 10000 characters")
        return v.strip()

    @field_validator("context")
    @classmethod
    def validate_context(cls, v: Optional[str]) -> Optional[str]:
        if v is not None:
            if len(v) > 5000:
                raise ValueError("Context exceeds maximum length of 5000 characters")
            return v.strip() if v.strip() else None
        return None


class ChatResponse(BaseModel):
    response: str


class PlaywrightTestAgentRequest(BaseModel):
    prompt: Optional[str] = None

    @field_validator("prompt")
    @classmethod
    def validate_prompt(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and len(v) > 5000:
            raise ValueError("Prompt exceeds maximum length of 5000 characters")
        return v.strip() if v and v.strip() else None


class PlaywrightTestAgentResponse(BaseModel):
    status: str
    summary: str
    steps: list[str] = Field(default_factory=list)
    logs: list[str] = Field(default_factory=list)


class PlaywrightScriptAgentRequest(BaseModel):
    prompt: Optional[str] = None

    @field_validator("prompt")
    @classmethod
    def validate_prompt(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and len(v) > 5000:
            raise ValueError("Prompt exceeds maximum length of 5000 characters")
        return v.strip() if v and v.strip() else None


class PlaywrightScriptAgentResponse(BaseModel):
    status: str
    summary: str
    script: str


app = FastAPI(title="Chatbot Backend", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "Authorization"],
)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Global exception handler to prevent exposing internal errors."""
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": "An internal error occurred. Please try again later."},
    )


@app.on_event("startup")
async def on_startup() -> None:
    """Initialize Vertex AI model when the service starts."""
    logger.info("Starting up backend service...")
    initialize_vertex_ai()
    logger.info("Playwright MCP server configured via mcp.json")


@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(payload: ChatRequest) -> ChatResponse:
    """Generate a response from the Gemini model."""
    if not USE_VERTEX_AI:
        logger.warning("Chat endpoint called but Vertex AI is disabled")
        raise HTTPException(
            status_code=503,
            detail="Service temporarily unavailable. Please try again later.",
        )

    model = initialize_vertex_ai()
    if model is None:
        logger.error("Vertex AI model not initialized")
        raise HTTPException(
            status_code=503,
            detail="Service temporarily unavailable. Please try again later.",
        )

    prompt_parts = []
    if payload.context:
        prompt_parts.append(payload.context)
    prompt_parts.append(payload.message)

    try:
        logger.info(f"Generating response for message (length: {len(payload.message)})")
        response = model.generate_content(prompt_parts)
        text = extract_text(response).strip()
    except Exception as exc:  # noqa: BLE001
        logger.error(f"Error generating content: {exc}", exc_info=True)
        raise HTTPException(
            status_code=502,
            detail="Failed to generate response. Please try again later.",
        ) from exc

    if not text:
        logger.warning("Empty response received from Vertex AI")
        raise HTTPException(
            status_code=502,
            detail="No response generated. Please try again later.",
        )

    logger.info(f"Successfully generated response (length: {len(text)})")
    return ChatResponse(response=text)


@app.post("/playwright/test-agent", response_model=PlaywrightTestAgentResponse)
async def playwright_test_agent(
    payload: PlaywrightTestAgentRequest,
) -> PlaywrightTestAgentResponse:
    """Playwright test execution endpoint.
    
    Note: This endpoint requires MCP client integration to communicate with
    the Playwright MCP server configured in mcp.json.
    """
    prompt = payload.prompt or "Execute smoke test scenario"
    logger.info(f"Playwright test agent requested with prompt: {prompt}")
    
    # Placeholder response - requires MCP client integration
    result = {
        "status": "success",
        "summary": (
            "Playwright MCP server is configured via mcp.json. "
            "Integration with MCP client required for full functionality."
        ),
        "steps": [
            "MCP server configured: @playwright/mcp@latest",
            "Connect via MCP protocol to execute tests",
            "Use MCP client to interact with Playwright server",
        ],
        "logs": [
            "[INFO] Playwright MCP server configured in mcp.json",
            "[INFO] Server command: npx @playwright/mcp@latest",
            "[WARN] MCP client integration needed for full functionality",
        ],
    }
    
    logger.info(f"Playwright test agent response prepared with status: {result.get('status')}")
    return PlaywrightTestAgentResponse(**result)


@app.post("/playwright/script-agent", response_model=PlaywrightScriptAgentResponse)
async def playwright_script_agent(
    payload: PlaywrightScriptAgentRequest,
) -> PlaywrightScriptAgentResponse:
    """Playwright script generation endpoint.
    
    Note: This endpoint requires MCP client integration to communicate with
    the Playwright MCP server configured in mcp.json.
    """
    prompt = payload.prompt or "Generate a smoke test for https://example.com"
    logger.info(f"Playwright script generation requested with prompt: {prompt}")
    
    # Placeholder response - requires MCP client integration
    script = """# Playwright script generation requires MCP client integration
# The Playwright MCP server is configured in mcp.json
# Use an MCP client to interact with @playwright/mcp@latest

from playwright.sync_api import sync_playwright

def run_scenario() -> None:
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=False)
        page = browser.new_page()
        page.goto("https://example.com")
        # Add your test steps here
        browser.close()

if __name__ == "__main__":
    run_scenario()
"""
    
    result = {
        "status": "success",
        "summary": (
            "Playwright MCP server is configured via mcp.json. "
            "Integration with MCP client required for full script generation."
        ),
        "script": script,
    }
    
    logger.info(f"Script generation response prepared with status: {result.get('status')}")
    return PlaywrightScriptAgentResponse(**result)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8090, reload=True)

