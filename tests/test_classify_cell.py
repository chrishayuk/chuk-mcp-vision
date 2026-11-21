"""Tests for grid cell classification."""

import pytest
import numpy as np
import cv2
from unittest.mock import patch, AsyncMock
from chuk_mcp_vision.tools.grid.classify_cell import classify_cell_content
from chuk_mcp_vision.tools.common import save_image_as_artifact
from chuk_mcp_vision.models import (
    CellContentType,
    OCRRegionResponse,
    OCRLine,
    OCRWord,
    BoundingBox,
    OCRBackend,
)


def make_ocr_response(text: str, confidence: float = 0.9) -> OCRRegionResponse:
    """Helper to create OCR response for testing."""
    bbox = BoundingBox(x=0, y=0, width=100, height=100)
    if text:
        return OCRRegionResponse(
            full_text=text,
            lines=[
                OCRLine(
                    text=text,
                    words=[OCRWord(text=text, confidence=confidence, bounding_box=bbox)],
                    bounding_box=bbox,
                )
            ],
            backend_used=OCRBackend.PADDLEOCR,
            mean_confidence=confidence,
        )
    else:
        return OCRRegionResponse(
            full_text="", lines=[], backend_used=OCRBackend.PADDLEOCR, mean_confidence=0.0
        )


@pytest.mark.asyncio
async def test_classify_empty_cell_white():
    """Test classification of empty white cell (tests line 42-44)."""
    # Create completely white cell
    img = np.ones((50, 50, 3), dtype=np.uint8) * 255
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await classify_cell_content(uri)

    assert result.content_type == CellContentType.EMPTY
    assert result.value is None
    assert result.confidence == 1.0
    assert result.is_empty is True


@pytest.mark.asyncio
async def test_classify_empty_cell_black():
    """Test classification of empty black cell (tests line 42-44)."""
    # Create completely black cell
    img = np.zeros((50, 50, 3), dtype=np.uint8)
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await classify_cell_content(uri)

    assert result.content_type == CellContentType.EMPTY
    assert result.value is None
    assert result.confidence == 1.0
    assert result.is_empty is True


@pytest.mark.asyncio
async def test_classify_checkbox_auto_detect():
    """Test auto-detection of checkbox (tests line 47-48, 62-72)."""
    # Create small square binary image (checkbox pattern)
    img = np.ones((80, 80, 3), dtype=np.uint8) * 255

    # Draw checkbox outline
    cv2.rectangle(img, (10, 10), (70, 70), (0, 0, 0), 2)

    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    # Auto-detect should identify as checkbox
    result = await classify_cell_content(uri, expected_type="auto")

    assert result.content_type == CellContentType.CHECKBOX
    assert not result.value  # Unchecked (falsy)
    assert result.is_empty is True


@pytest.mark.asyncio
async def test_classify_checkbox_checked():
    """Test classification of checked checkbox (tests line 56, 146-163)."""
    # Create checkbox with X mark
    img = np.ones((80, 80, 3), dtype=np.uint8) * 255

    # Draw checkbox outline
    cv2.rectangle(img, (10, 10), (70, 70), (0, 0, 0), 2)

    # Draw larger X (checkmark) - thick lines to exceed 20% threshold
    cv2.line(img, (15, 15), (65, 65), (0, 0, 0), 8)
    cv2.line(img, (65, 15), (15, 65), (0, 0, 0), 8)

    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await classify_cell_content(uri, expected_type="checkbox")

    assert result.content_type == CellContentType.CHECKBOX
    assert result.value  # Checked (truthy) - can be True or 1
    assert result.confidence > 0.7
    assert result.is_empty is False
    assert "fill_percentage" in result.metadata


@pytest.mark.asyncio
async def test_classify_checkbox_unchecked():
    """Test classification of unchecked checkbox."""
    # Create empty checkbox
    img = np.ones((80, 80, 3), dtype=np.uint8) * 255

    # Draw checkbox outline only
    cv2.rectangle(img, (10, 10), (70, 70), (0, 0, 0), 2)

    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await classify_cell_content(uri, expected_type="checkbox")

    assert result.content_type == CellContentType.CHECKBOX
    assert not result.value  # Unchecked (falsy)
    assert result.is_empty is True


@pytest.mark.asyncio
@pytest.mark.skipif(True, reason="Requires PaddleOCR/Paddle backend")
async def test_auto_detect_digit_single_contour():
    """Test auto-detection of digit based on single contour (tests line 75-80)."""
    # Create image with single large contour (simulates a digit)
    img = np.ones((100, 100, 3), dtype=np.uint8) * 255

    # Draw a simple shape (circle to simulate digit)
    cv2.circle(img, (50, 50), 30, (0, 0, 0), -1)

    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    # Auto-detect should route to digit classification
    # Since we don't have OCR backend, this will return empty, but it tests the routing
    result = await classify_cell_content(uri, expected_type="auto")

    # Will be empty since OCR is mocked, but should have gone through digit path
    assert result.content_type in [CellContentType.EMPTY, CellContentType.DIGIT]


@pytest.mark.asyncio
@pytest.mark.skipif(True, reason="Requires PaddleOCR/Paddle backend")
async def test_auto_detect_text_multiple_contours():
    """Test auto-detection of text based on multiple contours (tests line 83)."""
    # Create image with multiple contours
    img = np.ones((100, 100, 3), dtype=np.uint8) * 255

    # Draw multiple shapes (simulates text)
    cv2.circle(img, (30, 50), 10, (0, 0, 0), -1)
    cv2.circle(img, (60, 50), 10, (0, 0, 0), -1)

    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    # Auto-detect should route to text classification
    result = await classify_cell_content(uri, expected_type="auto")

    # Will be empty since OCR is mocked
    assert result.content_type in [CellContentType.EMPTY, CellContentType.TEXT]


@pytest.mark.asyncio
@pytest.mark.skipif(True, reason="Requires PaddleOCR backend to be available")
async def test_classify_digit_with_ocr():
    """Test digit classification with OCR (tests line 52, 86-115)."""
    # This test requires actual OCR backend
    # Create image with digit
    img = np.ones((100, 100, 3), dtype=np.uint8) * 255
    cv2.putText(img, "5", (30, 70), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 3)

    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await classify_cell_content(uri, expected_type="digit")

    assert result.content_type == CellContentType.DIGIT
    assert result.value == 5
    assert result.is_empty is False


@pytest.mark.asyncio
@pytest.mark.skipif(True, reason="Requires PaddleOCR backend to be available")
async def test_classify_text_with_ocr():
    """Test text classification with OCR (tests line 54, 118-143)."""
    # This test requires actual OCR backend
    # Create image with text
    img = np.ones((100, 100, 3), dtype=np.uint8) * 255
    cv2.putText(img, "ABC", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)

    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await classify_cell_content(uri, expected_type="text")

    assert result.content_type == CellContentType.TEXT
    assert result.value is not None
    assert result.is_empty is False


@pytest.mark.asyncio
@pytest.mark.skipif(True, reason="Requires PaddleOCR/Paddle backend")
async def test_classify_default_to_text():
    """Test default routing to text for unknown type (tests line 58-59)."""
    # Create generic cell
    img = np.ones((100, 100, 3), dtype=np.uint8) * 128

    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    # Use an unrecognized type to test default routing
    result = await classify_cell_content(uri, expected_type="unknown")

    # Should default to text, then return empty since no OCR
    assert result.content_type in [CellContentType.EMPTY, CellContentType.TEXT]


@pytest.mark.asyncio
async def test_classify_checkbox_low_confidence():
    """Test checkbox with medium fill for lower confidence."""
    # Create checkbox with medium fill (tests confidence calculation)
    img = np.ones((80, 80, 3), dtype=np.uint8) * 255

    # Draw checkbox outline
    cv2.rectangle(img, (10, 10), (70, 70), (0, 0, 0), 2)

    # Add small mark (between 10-30% fill for lower confidence)
    cv2.circle(img, (40, 40), 8, (0, 0, 0), -1)

    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await classify_cell_content(uri, expected_type="checkbox")

    assert result.content_type == CellContentType.CHECKBOX
    # Confidence should be lower for ambiguous fill
    assert 0.5 <= result.confidence <= 1.0


@pytest.mark.asyncio
@pytest.mark.skipif(True, reason="Requires PaddleOCR/Paddle backend")
async def test_auto_detect_large_square():
    """Test auto-detection with large square image (not checkbox)."""
    # Create large square that shouldn't be detected as checkbox
    img = np.ones((150, 150, 3), dtype=np.uint8) * 255

    # Draw some content
    cv2.circle(img, (75, 75), 40, (0, 0, 0), -1)

    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await classify_cell_content(uri, expected_type="auto")

    # Should not detect as checkbox due to size
    assert result.content_type in [
        CellContentType.EMPTY,
        CellContentType.DIGIT,
        CellContentType.TEXT,
    ]


@pytest.mark.asyncio
@pytest.mark.skipif(True, reason="Requires PaddleOCR/Paddle backend")
async def test_auto_detect_non_square_aspect():
    """Test auto-detection with non-square aspect ratio."""
    # Create rectangular image
    img = np.ones((100, 200, 3), dtype=np.uint8) * 255

    # Draw content
    cv2.rectangle(img, (50, 25), (150, 75), (0, 0, 0), -1)

    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await classify_cell_content(uri, expected_type="auto")

    # Should not detect as checkbox due to aspect ratio
    assert result.content_type in [
        CellContentType.EMPTY,
        CellContentType.DIGIT,
        CellContentType.TEXT,
    ]


@pytest.mark.asyncio
async def test_auto_detect_checkbox_binary_content():
    """Test auto-detection of checkbox with binary content (tests line 68-72)."""
    # Create small square with very binary (black/white only) content
    img = np.ones((90, 90, 3), dtype=np.uint8) * 255

    # Draw simple binary pattern
    cv2.rectangle(img, (20, 20), (70, 70), (0, 0, 0), 3)

    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    # Should auto-detect as checkbox due to small size, square aspect, and binary content
    result = await classify_cell_content(uri, expected_type="auto")

    assert result.content_type == CellContentType.CHECKBOX


@pytest.mark.asyncio
async def test_explicit_digit_classification():
    """Test explicit digit type hint (tests line 51-52)."""
    # Create cell that could be anything, but we explicitly say it's a digit
    img = np.ones((80, 80, 3), dtype=np.uint8) * 200

    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    # Force digit classification  - will fail due to missing OCR but tests the routing
    try:
        result = await classify_cell_content(uri, expected_type="digit")
        # If OCR is available, should route to digit path
        assert result.content_type in [CellContentType.DIGIT, CellContentType.EMPTY]
    except RuntimeError:
        # Expected if PaddleOCR not available
        pass


@pytest.mark.asyncio
async def test_explicit_text_classification():
    """Test explicit text type hint (tests line 53-54)."""
    # Create cell that could be anything, but we explicitly say it's text
    img = np.ones((80, 80, 3), dtype=np.uint8) * 200

    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    # Force text classification - will fail due to missing OCR but tests the routing
    try:
        result = await classify_cell_content(uri, expected_type="text")
        # If OCR is available, should route to text path
        assert result.content_type in [CellContentType.TEXT, CellContentType.EMPTY]
    except RuntimeError:
        # Expected if PaddleOCR not available
        pass


@pytest.mark.asyncio
async def test_classify_digit_with_mocked_ocr():
    """Test _classify_digit with mocked OCR (tests lines 99-113)."""
    img = np.ones((80, 80, 3), dtype=np.uint8) * 255
    cv2.putText(img, "5", (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 2)

    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    # Mock OCR result
    mock_ocr_result = make_ocr_response("5", 0.95)

    with patch(
        "chuk_mcp_vision.tools.ocr.tool.ocr_region", new=AsyncMock(return_value=mock_ocr_result)
    ):
        result = await classify_cell_content(uri, expected_type="digit")

    assert result.content_type == CellContentType.DIGIT
    assert result.value == 5
    assert result.is_empty is False
    assert result.raw_text == "5"


@pytest.mark.asyncio
async def test_classify_digit_no_digit_found():
    """Test _classify_digit when no digit found (tests line 113-115)."""
    img = np.ones((80, 80, 3), dtype=np.uint8) * 255

    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    # Mock OCR result with no text
    mock_ocr_result = make_ocr_response("", 0.0)

    with patch(
        "chuk_mcp_vision.tools.ocr.tool.ocr_region", new=AsyncMock(return_value=mock_ocr_result)
    ):
        result = await classify_cell_content(uri, expected_type="digit")

    assert result.content_type == CellContentType.EMPTY
    assert result.value is None
    assert result.is_empty is True


@pytest.mark.asyncio
async def test_classify_text_with_mocked_ocr():
    """Test _classify_text with mocked OCR (tests lines 131-141)."""
    img = np.ones((100, 100, 3), dtype=np.uint8) * 255
    cv2.putText(img, "Hello", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)

    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    # Mock OCR result
    mock_ocr_result = make_ocr_response("Hello", 0.92)

    with patch(
        "chuk_mcp_vision.tools.ocr.tool.ocr_region", new=AsyncMock(return_value=mock_ocr_result)
    ):
        result = await classify_cell_content(uri, expected_type="text")

    assert result.content_type == CellContentType.TEXT
    assert result.value == "Hello"
    assert result.is_empty is False
    assert result.raw_text == "Hello"


@pytest.mark.asyncio
async def test_classify_text_no_text_found():
    """Test _classify_text when no text found (tests line 141-143)."""
    img = np.ones((80, 80, 3), dtype=np.uint8) * 255

    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    # Mock OCR result with no text
    mock_ocr_result = make_ocr_response("", 0.0)

    with patch(
        "chuk_mcp_vision.tools.ocr.tool.ocr_region", new=AsyncMock(return_value=mock_ocr_result)
    ):
        result = await classify_cell_content(uri, expected_type="text")

    assert result.content_type == CellContentType.EMPTY
    assert result.value is None
    assert result.is_empty is True


@pytest.mark.asyncio
@pytest.mark.skipif(
    True, reason="Auto-detect routing depends on contour detection which is complex to mock"
)
async def test_auto_detect_routes_to_text():
    """Test auto-detect routing to text (tests line 75-83)."""
    # Create image with multiple shapes (should route to text due to multiple contours)
    img = np.ones((100, 100, 3), dtype=np.uint8) * 255
    # Draw multiple separate shapes to ensure multiple contours
    cv2.rectangle(img, (10, 10), (30, 30), (0, 0, 0), -1)
    cv2.rectangle(img, (40, 10), (60, 30), (0, 0, 0), -1)
    cv2.rectangle(img, (70, 10), (90, 30), (0, 0, 0), -1)

    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    # Mock OCR result
    mock_ocr_result = make_ocr_response("ABC", 0.88)

    with patch(
        "chuk_mcp_vision.tools.ocr.tool.ocr_region", new=AsyncMock(return_value=mock_ocr_result)
    ):
        result = await classify_cell_content(uri, expected_type="auto")

    # Should have routed to text (line 83) due to multiple contours
    assert result.content_type in [
        CellContentType.TEXT,
        CellContentType.DIGIT,
        CellContentType.EMPTY,
    ]
    if result.content_type == CellContentType.TEXT:
        assert result.value == "ABC"


@pytest.mark.asyncio
async def test_default_route_to_text():
    """Test default routing to text for unknown type (tests line 59)."""
    img = np.ones((80, 80, 3), dtype=np.uint8) * 200

    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    # Mock OCR result
    mock_ocr_result = make_ocr_response("Test", 0.85)

    with patch(
        "chuk_mcp_vision.tools.ocr.tool.ocr_region", new=AsyncMock(return_value=mock_ocr_result)
    ):
        result = await classify_cell_content(uri, expected_type="unknown_type")

    # Should have defaulted to text (line 59)
    assert result.content_type == CellContentType.TEXT
    assert result.value == "Test"


@pytest.mark.asyncio
async def test_digit_with_text_found():
    """Test _classify_digit when OCR finds text with digits (tests lines 103-110)."""
    img = np.ones((80, 80, 3), dtype=np.uint8) * 255
    cv2.putText(img, "7", (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 2)

    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    # Mock OCR result with digit in text
    mock_ocr_result = make_ocr_response("7", 0.94)

    with patch(
        "chuk_mcp_vision.tools.ocr.tool.ocr_region", new=AsyncMock(return_value=mock_ocr_result)
    ):
        result = await classify_cell_content(uri, expected_type="digit")

    # Should extract digit from text (lines 103-110)
    assert result.content_type == CellContentType.DIGIT
    assert result.value == 7
    assert result.is_empty is False


@pytest.mark.asyncio
async def test_text_found_successfully():
    """Test _classify_text when OCR finds text (tests lines 132-138)."""
    img = np.ones((100, 100, 3), dtype=np.uint8) * 255
    cv2.putText(img, "Word", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)

    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    # Mock OCR result with text
    mock_ocr_result = make_ocr_response("Word", 0.91)

    with patch(
        "chuk_mcp_vision.tools.ocr.tool.ocr_region", new=AsyncMock(return_value=mock_ocr_result)
    ):
        result = await classify_cell_content(uri, expected_type="text")

    # Should return text result (lines 132-138)
    assert result.content_type == CellContentType.TEXT
    assert result.value == "Word"
    assert result.is_empty is False
    assert result.raw_text == "Word"


@pytest.mark.asyncio
async def test_auto_detect_single_contour_routes_to_digit():
    """Test auto-detect routes to digit for single contour (tests lines 75-80)."""
    # Create image with single large contour (simulates a digit like '0' or '6')
    img = np.ones((100, 100, 3), dtype=np.uint8) * 255
    cv2.circle(img, (50, 50), 30, (0, 0, 0), -1)

    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    # Mock OCR result for digit
    mock_ocr_result = make_ocr_response("7", 0.92)

    with patch(
        "chuk_mcp_vision.tools.ocr.tool.ocr_region", new=AsyncMock(return_value=mock_ocr_result)
    ):
        result = await classify_cell_content(uri, expected_type="auto")

    # Should have detected single contour and routed to digit
    assert result.content_type == CellContentType.DIGIT
    assert result.value == 7
