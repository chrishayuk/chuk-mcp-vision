"""Tests for analyze tool."""

import pytest
import numpy as np
import cv2
from chuk_mcp_vision.tools.analyze.tool import analyze
from chuk_mcp_vision.tools.common import save_image_as_artifact


@pytest.mark.asyncio
async def test_analyze_basic():
    """Test basic analyze functionality."""
    # Create simple test image
    img = np.ones((200, 200, 3), dtype=np.uint8) * 255
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await analyze(uri)

    assert result.scene_type is not None
    assert result.description is not None
    assert isinstance(result.confidence, float)
    assert result.confidence >= 0.0 and result.confidence <= 1.0
    assert isinstance(result.content_hints, list)
    assert isinstance(result.suggested_tools, list)


@pytest.mark.asyncio
async def test_analyze_grid_image():
    """Test analyze on grid-like image."""
    # Create grid
    img = np.ones((200, 200, 3), dtype=np.uint8) * 255

    # Draw grid lines
    for i in range(0, 200, 50):
        cv2.line(img, (0, i), (200, i), (0, 0, 0), 2)
        cv2.line(img, (i, 0), (i, 200), (0, 0, 0), 2)

    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await analyze(uri)

    # Should detect some structure
    assert result.scene_type is not None
    assert result.structure is not None or result.structure == ""
    assert isinstance(result.suggested_tools, list)


@pytest.mark.asyncio
async def test_analyze_text_image():
    """Test analyze on image with text."""
    # Create image with text
    img = np.ones((200, 400, 3), dtype=np.uint8) * 255
    cv2.putText(img, "HELLO WORLD", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 3)

    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await analyze(uri)

    # Should detect some content
    assert result.scene_type is not None
    assert isinstance(result.content_hints, list)


@pytest.mark.asyncio
async def test_analyze_blank_image():
    """Test analyze on blank image."""
    img = np.ones((200, 200, 3), dtype=np.uint8) * 255
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await analyze(uri)

    assert result.scene_type is not None
    assert result.description is not None
    assert isinstance(result.confidence, float)


@pytest.mark.asyncio
async def test_analyze_complex_image():
    """Test analyze on complex image with multiple features."""
    # Create image with shapes and lines
    img = np.ones((300, 300, 3), dtype=np.uint8) * 255

    # Add some shapes
    cv2.rectangle(img, (50, 50), (150, 150), (0, 0, 0), 2)
    cv2.circle(img, (200, 200), 40, (0, 0, 0), 2)
    cv2.line(img, (0, 250), (300, 250), (0, 0, 0), 2)

    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await analyze(uri)

    assert result.scene_type is not None
    assert result.suggested_tools is not None
    assert isinstance(result.suggested_tools, list)


@pytest.mark.asyncio
async def test_analyze_grayscale_image():
    """Test analyze on grayscale image."""
    img = np.ones((200, 200), dtype=np.uint8) * 128
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await analyze(uri)

    assert result.scene_type is not None
    assert result.description is not None


@pytest.mark.asyncio
async def test_analyze_suggested_tools():
    """Test that analyze provides suggested tools."""
    img = np.ones((200, 200, 3), dtype=np.uint8) * 255
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await analyze(uri)

    assert result.suggested_tools is not None
    assert isinstance(result.suggested_tools, list)


@pytest.mark.asyncio
async def test_analyze_content_hints():
    """Test that analyze provides content hints."""
    img = np.ones((200, 200, 3), dtype=np.uint8) * 255
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await analyze(uri)

    assert result.content_hints is not None
    assert isinstance(result.content_hints, list)
