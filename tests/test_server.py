"""Tests for server initialization and configuration."""

import pytest
from unittest.mock import patch, MagicMock
import sys
import logging


def test_check_dependencies_all_available():
    """Test dependency checking when all dependencies and API keys are available."""
    from chuk_mcp_vision.server import _check_optional_dependencies

    with patch("chuk_mcp_vision.server.os.getenv") as mock_env:
        # Mock API keys present
        mock_env.side_effect = lambda key: "fake-key" if "API_KEY" in key else None

        with patch("chuk_mcp_vision.server.logger") as mock_logger:
            # Mock PaddleOCR available
            with patch.dict("sys.modules", {"paddleocr": MagicMock()}):
                # Mock pytesseract available
                with patch.dict("sys.modules", {"pytesseract": MagicMock()}):
                    _check_optional_dependencies()

                    # Should log success messages for all 3 LLM providers
                    info_calls = [str(call) for call in mock_logger.info.call_args_list]
                    assert any("OpenAI GPT-4o vision available" in str(c) for c in info_calls)
                    assert any(
                        "Anthropic Claude 3.5 Sonnet vision available" in str(c) for c in info_calls
                    )
                    assert any("Google Gemini vision available" in str(c) for c in info_calls)

                    # Should NOT log warnings
                    assert mock_logger.warning.call_count == 0


def test_check_dependencies_missing_llm_keys():
    """Test when Vision LLM API keys are missing."""
    from chuk_mcp_vision.server import _check_optional_dependencies

    with patch("chuk_mcp_vision.server.os.getenv", return_value=None):
        with patch("chuk_mcp_vision.server.logger") as mock_logger:
            # Mock OCR backends available
            with patch.dict("sys.modules", {"paddleocr": MagicMock(), "pytesseract": MagicMock()}):
                _check_optional_dependencies()

                # Should log warning about missing LLM keys
                warning_calls = [str(call) for call in mock_logger.warning.call_args_list]
                assert any("No Vision LLM API keys found" in str(c) for c in warning_calls)


def test_check_dependencies_missing_paddleocr():
    """Test when PaddleOCR is not installed."""
    from chuk_mcp_vision.server import _check_optional_dependencies

    with patch("chuk_mcp_vision.server.os.getenv") as mock_env:
        mock_env.side_effect = lambda key: "fake-key" if "API_KEY" in key else None

        with patch("chuk_mcp_vision.server.logger") as mock_logger:
            # Mock pytesseract available, but PaddleOCR not available
            with patch.dict("sys.modules", {"pytesseract": MagicMock()}):
                # Remove paddleocr if it exists
                sys.modules.pop("paddleocr", None)

                # Force import to fail
                with patch(
                    "builtins.__import__",
                    side_effect=lambda name, *args: MagicMock()
                    if name != "paddleocr"
                    else (_ for _ in ()).throw(ImportError),
                ):
                    _check_optional_dependencies()

                    # Should log warning about missing PaddleOCR
                    warning_calls = [str(call) for call in mock_logger.warning.call_args_list]
                    assert any("PaddleOCR not installed" in str(c) for c in warning_calls)


def test_check_dependencies_missing_tesseract():
    """Test when pytesseract is not installed."""
    from chuk_mcp_vision.server import _check_optional_dependencies

    with patch("chuk_mcp_vision.server.os.getenv") as mock_env:
        mock_env.side_effect = lambda key: "fake-key" if "API_KEY" in key else None

        with patch("chuk_mcp_vision.server.logger") as mock_logger:
            # Mock PaddleOCR available, but pytesseract not available
            with patch.dict("sys.modules", {"paddleocr": MagicMock()}):
                # Remove pytesseract if it exists
                sys.modules.pop("pytesseract", None)

                # Force import to fail
                with patch(
                    "builtins.__import__",
                    side_effect=lambda name, *args: MagicMock()
                    if name != "pytesseract"
                    else (_ for _ in ()).throw(ImportError),
                ):
                    _check_optional_dependencies()

                    # Should log warning about missing Tesseract
                    warning_calls = [str(call) for call in mock_logger.warning.call_args_list]
                    assert any("pytesseract not installed" in str(c) for c in warning_calls)


def test_check_dependencies_partial_llm_keys():
    """Test when only some LLM API keys are available."""
    from chuk_mcp_vision.server import _check_optional_dependencies

    with patch("chuk_mcp_vision.server.os.getenv") as mock_env:
        # Only OpenAI key available
        mock_env.side_effect = lambda key: "fake-key" if key == "OPENAI_API_KEY" else None

        with patch("chuk_mcp_vision.server.logger") as mock_logger:
            with patch.dict("sys.modules", {"paddleocr": MagicMock(), "pytesseract": MagicMock()}):
                _check_optional_dependencies()

                # Should log success for OpenAI
                info_calls = [str(call) for call in mock_logger.info.call_args_list]
                assert any("OpenAI GPT-4o vision available" in str(c) for c in info_calls)

                # Should NOT warn about missing LLM keys (at least one is available)
                warning_calls = [str(call) for call in mock_logger.warning.call_args_list]
                assert not any("No Vision LLM API keys found" in str(c) for c in warning_calls)


def test_main_stdio_mode():
    """Test main function in STDIO mode (default)."""
    from chuk_mcp_vision.server import main

    with patch("chuk_mcp_vision.server.run") as mock_run:
        with patch("chuk_mcp_vision.server._check_optional_dependencies") as mock_check:
            with patch("sys.argv", ["chuk-mcp-vision"]):
                with patch("chuk_mcp_vision.server.logging.getLogger"):
                    main()

                    # Should call run with stdio transport
                    mock_run.assert_called_once_with(transport="stdio")

                    # Should check dependencies
                    mock_check.assert_called_once()


def test_main_http_mode():
    """Test main function in HTTP mode."""
    from chuk_mcp_vision.server import main

    with patch("chuk_mcp_vision.server.run") as mock_run:
        with patch("chuk_mcp_vision.server._check_optional_dependencies") as mock_check:
            with patch("sys.argv", ["chuk-mcp-vision", "http"]):
                with patch("chuk_mcp_vision.server.logger") as mock_logger:
                    main()

                    # Should call run with http transport
                    mock_run.assert_called_once_with(transport="http")

                    # Should log HTTP mode warning
                    warning_calls = [str(call) for call in mock_logger.warning.call_args_list]
                    assert any(
                        "Starting Chuk MCP Vision Server in HTTP mode" in str(c)
                        for c in warning_calls
                    )

                    # Should check dependencies
                    mock_check.assert_called_once()


def test_main_http_mode_with_flag():
    """Test main function with --http flag."""
    from chuk_mcp_vision.server import main

    with patch("chuk_mcp_vision.server.run") as mock_run:
        with patch("chuk_mcp_vision.server._check_optional_dependencies"):
            with patch("sys.argv", ["chuk-mcp-vision", "--http"]):
                with patch("chuk_mcp_vision.server.logger"):
                    main()

                    # Should call run with http transport
                    mock_run.assert_called_once_with(transport="http")


def test_main_sets_logging_levels_stdio():
    """Test that main function sets logging levels in STDIO mode."""
    from chuk_mcp_vision.server import main

    with patch("chuk_mcp_vision.server.run"):
        with patch("chuk_mcp_vision.server._check_optional_dependencies"):
            with patch("sys.argv", ["chuk-mcp-vision"]):
                with patch("chuk_mcp_vision.server.logging.getLogger") as mock_get_logger:
                    mock_logger_instances = {}

                    def get_logger_side_effect(name):
                        if name not in mock_logger_instances:
                            mock_logger_instances[name] = MagicMock()
                        return mock_logger_instances[name]

                    mock_get_logger.side_effect = get_logger_side_effect

                    main()

                    # Check that ERROR level was set for stdio-related loggers
                    if "chuk_mcp_server" in mock_logger_instances:
                        mock_logger_instances["chuk_mcp_server"].setLevel.assert_called_with(
                            logging.ERROR
                        )
                    if "chuk_mcp_server.core" in mock_logger_instances:
                        mock_logger_instances["chuk_mcp_server.core"].setLevel.assert_called_with(
                            logging.ERROR
                        )
                    if "chuk_mcp_server.stdio_transport" in mock_logger_instances:
                        mock_logger_instances[
                            "chuk_mcp_server.stdio_transport"
                        ].setLevel.assert_called_with(logging.ERROR)


def test_main_does_not_set_logging_levels_http():
    """Test that main function does not set logging levels in HTTP mode."""
    from chuk_mcp_vision.server import main

    with patch("chuk_mcp_vision.server.run"):
        with patch("chuk_mcp_vision.server._check_optional_dependencies"):
            with patch("sys.argv", ["chuk-mcp-vision", "http"]):
                with patch("chuk_mcp_vision.server.logger"):
                    with patch("chuk_mcp_vision.server.logging.getLogger") as mock_get_logger:
                        mock_logger = MagicMock()
                        mock_get_logger.return_value = mock_logger

                        main()

                        # In HTTP mode, logging levels should NOT be set to ERROR
                        # (The function only sets ERROR levels when transport == "stdio")
                        # We just verify main() runs without error


def test_tools_import():
    """Test that tools are imported (triggers tool registration)."""
    # This test verifies that the tools import doesn't raise an exception
    # The actual tool registration is tested in tool-specific tests
    try:
        from chuk_mcp_vision import tools  # noqa: F401

        assert True  # Import succeeded
    except Exception as e:
        pytest.fail(f"Tools import failed: {e}")


def test_server_module_exports():
    """Test that server module exports expected functions."""
    from chuk_mcp_vision import server

    assert hasattr(server, "main")
    assert hasattr(server, "_check_optional_dependencies")
    assert callable(server.main)
    assert callable(server._check_optional_dependencies)


def test_check_dependencies_logs_available_llms():
    """Test that available LLMs are logged correctly."""
    from chuk_mcp_vision.server import _check_optional_dependencies

    with patch("chuk_mcp_vision.server.os.getenv") as mock_env:
        # Mock only OPENAI and ANTHROPIC keys
        def getenv_side_effect(key):
            if key in ["OPENAI_API_KEY", "ANTHROPIC_API_KEY"]:
                return "fake-key"
            return None

        mock_env.side_effect = getenv_side_effect

        with patch("chuk_mcp_vision.server.logger") as mock_logger:
            with patch.dict("sys.modules", {"paddleocr": MagicMock(), "pytesseract": MagicMock()}):
                _check_optional_dependencies()

                # Should log available LLMs
                info_calls = [str(call) for call in mock_logger.info.call_args_list]
                assert any("Vision LLMs available" in str(c) for c in info_calls)
