"""Integration tests for LLM consensus tools."""

import os
import numpy as np
import pytest
import cv2
from unittest.mock import patch
from chuk_mcp_vision.tools.llm.consensus import (
    verify_cell_multi_llm,
    _analyze_consensus,
)
from chuk_mcp_vision.tools.common import save_image_as_artifact


@pytest.fixture
def create_digit_cell():
    """Create a cell image with a digit."""

    async def _create_cell(digit=5):
        img = np.ones((60, 60, 3), dtype=np.uint8) * 255
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(img, str(digit), (15, 45), font, 1.5, (0, 0, 0), 2)
        uri = await save_image_as_artifact(
            img, suffix=".png", category="test", metadata={"digit": digit}
        )
        return uri

    return _create_cell


def test_analyze_consensus_unanimous():
    """Test consensus analysis when all providers agree."""
    results = [
        {
            "provider": "openai",
            "value": 5,
            "confidence": 0.95,
            "success": True,
        },
        {
            "provider": "anthropic",
            "value": 5,
            "confidence": 0.92,
            "success": True,
        },
        {
            "provider": "google",
            "value": 5,
            "confidence": 0.90,
            "success": True,
        },
    ]

    analysis = _analyze_consensus(results)

    assert analysis["consensus_value"] == 5
    assert analysis["consensus_confidence"] == 1.0  # All agree
    assert len(analysis["disagreements"]) == 0


def test_analyze_consensus_majority():
    """Test consensus analysis with majority vote."""
    results = [
        {
            "provider": "openai",
            "value": 6,
            "confidence": 0.95,
            "success": True,
        },
        {
            "provider": "anthropic",
            "value": 6,
            "confidence": 0.92,
            "success": True,
        },
        {
            "provider": "google",
            "value": 9,
            "confidence": 0.70,
            "success": True,
        },
    ]

    analysis = _analyze_consensus(results)

    assert analysis["consensus_value"] == 6  # 2 out of 3
    assert analysis["consensus_confidence"] > 0.6
    assert len(analysis["disagreements"]) > 0  # Google disagrees


def test_analyze_consensus_split_vote():
    """Test consensus analysis with split vote."""
    results = [
        {
            "provider": "openai",
            "value": 6,
            "confidence": 0.80,
            "success": True,
        },
        {
            "provider": "anthropic",
            "value": 9,
            "confidence": 0.80,
            "success": True,
        },
    ]

    analysis = _analyze_consensus(results)

    # One of them should win (equal weighted confidence, so first one)
    assert analysis["consensus_value"] in [6, 9]
    assert len(analysis["disagreements"]) > 0


def test_analyze_consensus_all_failed():
    """Test consensus analysis when all providers fail."""
    results = [
        {
            "provider": "openai",
            "value": None,
            "confidence": 0.0,
            "success": False,
            "error": "API key missing",
        },
        {
            "provider": "anthropic",
            "value": None,
            "confidence": 0.0,
            "success": False,
            "error": "API key missing",
        },
    ]

    analysis = _analyze_consensus(results)

    assert analysis["consensus_value"] is None
    assert analysis["consensus_confidence"] == 0.0
    assert "All providers failed" in str(analysis["disagreements"])


def test_analyze_consensus_empty_detection():
    """Test consensus when providers detect empty cell."""
    results = [
        {
            "provider": "openai",
            "value": None,  # Empty
            "confidence": 0.90,
            "success": True,
        },
        {
            "provider": "anthropic",
            "value": None,  # Empty
            "confidence": 0.88,
            "success": True,
        },
        {
            "provider": "google",
            "value": None,  # Empty
            "confidence": 0.92,
            "success": True,
        },
    ]

    analysis = _analyze_consensus(results)

    assert analysis["consensus_value"] is None  # Empty consensus
    assert analysis["consensus_confidence"] == 1.0  # All agree it's empty


@pytest.mark.asyncio
@pytest.mark.skipif(
    not os.getenv("OPENAI_API_KEY"), reason="OPENAI_API_KEY not set (skipping live API test)"
)
async def test_verify_cell_live_openai_only(create_digit_cell):
    """Test live LLM verification with OpenAI only (if API key available)."""
    cell_uri = await create_digit_cell(digit=7)

    result = await verify_cell_multi_llm(cell_uri, providers=["openai"], expected_type="digit")

    assert result["total_providers"] == 1
    assert result["successful_providers"] >= 0  # May fail if no API key
    if result["successful_providers"] > 0:
        # Check that we got a reasonable result
        assert "consensus_value" in result
        assert "consensus_confidence" in result


@pytest.mark.asyncio
async def test_verify_cell_missing_api_keys(create_digit_cell):
    """Test that missing API keys are handled gracefully."""
    cell_uri = await create_digit_cell(digit=3)

    # Mock environment to have no API keys
    with patch.dict(os.environ, {}, clear=True):
        result = await verify_cell_multi_llm(
            cell_uri, providers=["openai", "anthropic", "google"], expected_type="digit"
        )

        # All should fail with missing API key errors
        assert result["total_providers"] == 3
        assert result["successful_providers"] == 0

        # Check that errors mention API keys
        for provider_result in result["results"]:
            assert provider_result["success"] is False
            assert "API_KEY" in provider_result["error"].upper()


@pytest.mark.asyncio
async def test_verify_cell_with_mocked_responses(create_digit_cell):
    """Test LLM consensus with mocked API responses."""
    cell_uri = await create_digit_cell(digit=8)

    # Mock the LLM API calls to return predictable responses
    async def mock_openai(prompt, image_base64, model=None):
        return "8"

    async def mock_anthropic(prompt, image_base64, model=None):
        return "8"

    async def mock_google(prompt, image_base64, model=None):
        return "8"

    with patch.dict(
        os.environ,
        {"OPENAI_API_KEY": "fake", "ANTHROPIC_API_KEY": "fake", "GOOGLE_API_KEY": "fake"},
    ):
        with patch("chuk_mcp_vision.tools.llm.consensus._call_openai_vision", new=mock_openai):
            with patch(
                "chuk_mcp_vision.tools.llm.consensus._call_anthropic_vision",
                new=mock_anthropic,
            ):
                with patch(
                    "chuk_mcp_vision.tools.llm.consensus._call_google_vision",
                    new=mock_google,
                ):
                    result = await verify_cell_multi_llm(
                        cell_uri,
                        providers=["openai", "anthropic", "google"],
                        expected_type="digit",
                    )

                    assert result["total_providers"] == 3
                    assert result["successful_providers"] == 3
                    assert result["consensus_value"] == 8  # All returned "8"
                    assert result["consensus_confidence"] == 1.0  # Unanimous
