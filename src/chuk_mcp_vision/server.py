"""Vision MCP Server - Generic computer vision primitives.

Provides atomic, composable vision tools that can be orchestrated by
chuk-ai-planner to solve complex vision tasks.
"""

import logging
import os
import sys

from chuk_mcp_server import run

# Import all tools (they self-register via @tool decorator)
from chuk_mcp_vision import tools  # noqa: F401

# Configure logging
logging.basicConfig(
    level=logging.WARNING, format="%(levelname)s:%(name)s:%(message)s", stream=sys.stderr
)
logger = logging.getLogger(__name__)


def _check_optional_dependencies():
    """Check for optional dependencies and API keys, log warnings if missing."""
    warnings = []

    # Check OCR backends
    try:
        import paddleocr  # noqa: F401

        logger.info("PaddleOCR available (high-accuracy OCR)")
    except ImportError:
        warnings.append(
            "PaddleOCR not installed. Install with: pip install 'chuk-mcp-vision[ocr-full]' "
            "(Only Tesseract OCR will be available)"
        )

    try:
        import pytesseract  # noqa: F401

        logger.info("Tesseract available (lightweight OCR)")
    except ImportError:
        warnings.append(
            "pytesseract not installed. Install Tesseract: https://github.com/tesseract-ocr/tesseract"
        )

    # Check Vision LLM API keys (optional, but warn if all missing)
    vision_llm_keys = {
        "OPENAI_API_KEY": "OpenAI GPT-4o vision",
        "ANTHROPIC_API_KEY": "Anthropic Claude 3.5 Sonnet vision",
        "GOOGLE_API_KEY": "Google Gemini vision",
    }

    available_llms = []
    for key_name, description in vision_llm_keys.items():
        if os.getenv(key_name):
            available_llms.append(description)
            logger.info(f"✓ {description} available ({key_name} found)")
        else:
            logger.debug(f"  {key_name} not set - {description} unavailable")

    if not available_llms:
        warnings.append(
            "No Vision LLM API keys found. LLM consensus tools will not work. "
            "Set OPENAI_API_KEY, ANTHROPIC_API_KEY, or GOOGLE_API_KEY to enable."
        )
    else:
        logger.info(f"Vision LLMs available: {', '.join(available_llms)}")

    # Log all warnings
    for warning in warnings:
        logger.warning(warning)


def main():
    """Run the Vision MCP server."""
    transport = "stdio"

    if len(sys.argv) > 1 and sys.argv[1] in ["http", "--http"]:
        transport = "http"
        logger.warning("Starting Chuk MCP Vision Server in HTTP mode")

    if transport == "stdio":
        logging.getLogger("chuk_mcp_server").setLevel(logging.ERROR)
        logging.getLogger("chuk_mcp_server.core").setLevel(logging.ERROR)
        logging.getLogger("chuk_mcp_server.stdio_transport").setLevel(logging.ERROR)

    # Check optional dependencies and API keys
    _check_optional_dependencies()

    run(transport=transport)


if __name__ == "__main__":
    main()
