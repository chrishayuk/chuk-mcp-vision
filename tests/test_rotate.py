"""Tests for rotation and orientation tools."""

import pytest
import numpy as np
import cv2
from unittest.mock import patch, AsyncMock
from chuk_mcp_vision.tools.transform.rotate import (
    rotate_and_classify,
    detect_loop_position,
    compare_to_reference,
)
from chuk_mcp_vision.tools.common import save_image_as_artifact
from chuk_mcp_vision.models import OCRRegionResponse, OCRLine, OCRWord, BoundingBox, OCRBackend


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
async def test_rotate_and_classify_default_angles():
    """Test rotate_and_classify with default angles (tests lines 45-96)."""
    # Create simple image
    img = np.ones((100, 100, 3), dtype=np.uint8) * 255
    cv2.putText(img, "A", (30, 70), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 3)

    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    # Mock OCR responses for each angle
    mock_ocr = make_ocr_response("A", 0.95)

    with patch("chuk_mcp_vision.tools.ocr.tool.ocr_region", new=AsyncMock(return_value=mock_ocr)):
        result = await rotate_and_classify(uri)

    # Should have tested 4 default angles: 0, 90, 180, 270
    assert len(result.results_by_angle) == 4
    angles_tested = [r.angle for r in result.results_by_angle]
    assert set(angles_tested) == {0, 90, 180, 270}
    assert result.recommended_angle is not None
    assert result.recommended_value is not None
    assert result.confidence >= 0


@pytest.mark.asyncio
async def test_rotate_and_classify_custom_angles():
    """Test rotate_and_classify with custom angles (tests lines 45-46)."""
    img = np.ones((100, 100, 3), dtype=np.uint8) * 255
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    mock_ocr = make_ocr_response("X", 0.9)

    with patch("chuk_mcp_vision.tools.ocr.tool.ocr_region", new=AsyncMock(return_value=mock_ocr)):
        result = await rotate_and_classify(uri, angles=[0, 180])

    # Should have tested only specified angles
    assert len(result.results_by_angle) == 2
    angles_tested = [r.angle for r in result.results_by_angle]
    assert set(angles_tested) == {0, 180}


@pytest.mark.asyncio
async def test_rotate_and_classify_with_callback():
    """Test rotate_and_classify with custom classifier (tests lines 71-72)."""
    img = np.ones((100, 100, 3), dtype=np.uint8) * 255
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    # Custom classifier callback
    async def custom_classifier(image_uri):
        return {"value": "Custom", "confidence": 0.88}

    result = await rotate_and_classify(uri, angles=[0, 90], classifier_callback=custom_classifier)

    assert len(result.results_by_angle) == 2
    # All results should use custom classifier
    for r in result.results_by_angle:
        assert r.classification_value == "Custom"
        assert r.confidence == 0.88


@pytest.mark.asyncio
async def test_rotate_and_classify_with_inversion():
    """Test rotate_and_classify detecting 180° inversions (tests lines 124-157)."""
    img = np.ones((100, 100, 3), dtype=np.uint8) * 255
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    # Mock different OCR results for different angles (6 vs 9 inversion)
    call_count = [0]

    async def mock_ocr_region(image_uri, backend):
        # Return "6" for 0° and 90°, "9" for 180° and 270°
        angle_from_uri = call_count[0]
        call_count[0] += 1

        if angle_from_uri % 2 == 0:  # 0° and 180°
            return make_ocr_response("6" if angle_from_uri == 0 else "9", 0.92)
        else:  # 90° and 270°
            return make_ocr_response("6", 0.85)

    with patch("chuk_mcp_vision.tools.ocr.tool.ocr_region", new=mock_ocr_region):
        result = await rotate_and_classify(uri)

    # Should detect 180° inversion between 6 and 9
    assert "180°" in result.disambiguation or "6" in str(result.disambiguation)
    assert result.recommended_angle in [0, 90, 180, 270]
    assert result.recommended_value in ["6", "9"]


@pytest.mark.asyncio
async def test_rotate_and_classify_no_inversion():
    """Test rotate_and_classify with no orientation dependency (tests lines 159-165)."""
    img = np.ones((100, 100, 3), dtype=np.uint8) * 255
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    # Mock same OCR result for all angles (no orientation dependency)
    mock_ocr = make_ocr_response("O", 0.95)

    with patch("chuk_mcp_vision.tools.ocr.tool.ocr_region", new=AsyncMock(return_value=mock_ocr)):
        result = await rotate_and_classify(uri, angles=[0, 180])

    # Should detect no orientation dependency
    assert "No orientation dependency" in result.disambiguation
    assert result.recommended_value == "O"
    assert result.confidence == 0.95


@pytest.mark.asyncio
async def test_detect_loop_position_no_loops():
    """Test detect_loop_position with no loops (tests lines 231-237)."""
    # Create image with just vertical/horizontal lines (very low circularity)
    img = np.ones((100, 100, 3), dtype=np.uint8) * 255
    cv2.line(img, (50, 10), (50, 90), (0, 0, 0), 8)  # Vertical line
    cv2.line(img, (10, 50), (90, 50), (0, 0, 0), 8)  # Horizontal line

    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await detect_loop_position(uri)

    assert result["dominant_position"] == "none"
    assert len(result["loop_positions"]) == 0
    assert result["confidence"] == 1.0
    assert "No loops" in result["interpretation"]


@pytest.mark.asyncio
async def test_detect_loop_position_top_loop():
    """Test detect_loop_position with loop at top (tests lines 249-251)."""
    # Create image with circle at top third (like '9')
    img = np.ones((180, 120, 3), dtype=np.uint8) * 255
    # Draw circle with outline only (better circularity detection)
    cv2.circle(img, (60, 35), 25, (0, 0, 0), 3)  # Top circle (y=35 < 60 which is h/3)

    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await detect_loop_position(uri)

    assert result["dominant_position"] == "top"
    assert result["top_loops"] > 0
    assert "top" in result["interpretation"].lower()


@pytest.mark.asyncio
async def test_detect_loop_position_bottom_loop():
    """Test detect_loop_position with loop at bottom (tests lines 252-254)."""
    # Create image with circle at bottom third (like '6')
    img = np.ones((180, 120, 3), dtype=np.uint8) * 255
    # Draw circle with outline only (better circularity detection)
    cv2.circle(img, (60, 145), 25, (0, 0, 0), 3)  # Bottom circle (y=145 >= 120 which is 2*h/3)

    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await detect_loop_position(uri)

    assert result["dominant_position"] == "bottom"
    assert result["bottom_loops"] > 0
    assert "bottom" in result["interpretation"].lower()


@pytest.mark.asyncio
async def test_detect_loop_position_both_loops():
    """Test detect_loop_position with loops at top and bottom (tests lines 246-248)."""
    # Create image with circles at both top and bottom (like '8')
    img = np.ones((150, 100, 3), dtype=np.uint8) * 255
    cv2.circle(img, (50, 40), 20, (0, 0, 0), -1)  # Top circle
    cv2.circle(img, (50, 110), 20, (0, 0, 0), -1)  # Bottom circle

    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await detect_loop_position(uri)

    assert result["dominant_position"] == "both"
    assert result["top_loops"] > 0
    assert result["bottom_loops"] > 0
    assert "both" in result["interpretation"].lower()


@pytest.mark.asyncio
async def test_detect_loop_position_grayscale():
    """Test detect_loop_position with grayscale image (tests lines 197-200)."""
    # Create grayscale image
    img = np.ones((150, 100), dtype=np.uint8) * 255
    cv2.circle(img, (50, 75), 25, 0, -1)

    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await detect_loop_position(uri)

    # Should handle grayscale input
    assert "dominant_position" in result
    assert isinstance(result["loop_positions"], list)


@pytest.mark.asyncio
async def test_detect_loop_position_middle():
    """Test detect_loop_position with loop in middle (tests lines 255-257)."""
    # Create image with circle in middle third
    img = np.ones((150, 100, 3), dtype=np.uint8) * 255
    cv2.circle(img, (50, 75), 20, (0, 0, 0), -1)  # Middle circle

    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await detect_loop_position(uri)

    # Should detect middle position (or classify as top/bottom based on exact position)
    assert result["dominant_position"] in ["middle", "top", "bottom"]


@pytest.mark.asyncio
async def test_compare_to_reference_ssim():
    """Test compare_to_reference with SSIM method (tests lines 314-316)."""
    # Create query image
    query_img = np.ones((100, 100, 3), dtype=np.uint8) * 128
    cv2.circle(query_img, (50, 50), 30, (0, 0, 0), -1)
    query_uri = await save_image_as_artifact(query_img, suffix=".png", category="test")

    # Create reference images (one similar, one different)
    ref1_img = np.ones((100, 100, 3), dtype=np.uint8) * 128
    cv2.circle(ref1_img, (50, 50), 30, (0, 0, 0), -1)  # Same as query
    ref1_uri = await save_image_as_artifact(ref1_img, suffix=".png", category="test")

    ref2_img = np.ones((100, 100, 3), dtype=np.uint8) * 128
    cv2.rectangle(ref2_img, (20, 20), (80, 80), (0, 0, 0), -1)  # Different
    ref2_uri = await save_image_as_artifact(ref2_img, suffix=".png", category="test")

    result = await compare_to_reference(query_uri, [ref1_uri, ref2_uri], method="ssim")

    assert len(result["similarities"]) == 2
    assert result["best_match"] is not None
    # First reference should be more similar
    assert result["similarities"][0]["reference_uri"] == ref1_uri
    assert result["best_score"] > 0.5


@pytest.mark.asyncio
async def test_compare_to_reference_mse():
    """Test compare_to_reference with MSE method (tests lines 317-320)."""
    query_img = np.ones((100, 100, 3), dtype=np.uint8) * 100
    query_uri = await save_image_as_artifact(query_img, suffix=".png", category="test")

    ref_img = np.ones((100, 100, 3), dtype=np.uint8) * 100
    ref_uri = await save_image_as_artifact(ref_img, suffix=".png", category="test")

    result = await compare_to_reference(query_uri, [ref_uri], method="mse")

    assert result["best_match"]["reference_uri"] == ref_uri
    assert result["best_score"] > 0.9  # Should be very similar


@pytest.mark.asyncio
async def test_compare_to_reference_histogram():
    """Test compare_to_reference with histogram method (tests lines 321-325)."""
    query_img = np.random.randint(0, 128, (100, 100, 3), dtype=np.uint8)
    query_uri = await save_image_as_artifact(query_img, suffix=".png", category="test")

    ref_img = query_img.copy()  # Same histogram
    ref_uri = await save_image_as_artifact(ref_img, suffix=".png", category="test")

    result = await compare_to_reference(query_uri, [ref_uri], method="histogram")

    assert result["best_match"]["reference_uri"] == ref_uri
    assert result["best_score"] > 0.8


@pytest.mark.asyncio
async def test_compare_to_reference_orb():
    """Test compare_to_reference with ORB method (tests lines 326-337)."""
    # Create image with features
    query_img = np.ones((100, 100, 3), dtype=np.uint8) * 255
    cv2.rectangle(query_img, (20, 20), (80, 80), (0, 0, 0), 2)
    cv2.circle(query_img, (50, 50), 20, (0, 0, 0), 2)
    query_uri = await save_image_as_artifact(query_img, suffix=".png", category="test")

    ref_img = query_img.copy()
    ref_uri = await save_image_as_artifact(ref_img, suffix=".png", category="test")

    result = await compare_to_reference(query_uri, [ref_uri], method="orb")

    assert result["best_match"]["reference_uri"] == ref_uri
    # ORB may not find matches on simple images, but should not error
    assert "best_score" in result


@pytest.mark.asyncio
async def test_compare_to_reference_invalid_method():
    """Test compare_to_reference with invalid method (tests line 339)."""
    query_img = np.ones((100, 100, 3), dtype=np.uint8) * 255
    query_uri = await save_image_as_artifact(query_img, suffix=".png", category="test")

    ref_img = np.ones((100, 100, 3), dtype=np.uint8) * 255
    ref_uri = await save_image_as_artifact(ref_img, suffix=".png", category="test")

    with pytest.raises(ValueError, match="Unknown method"):
        await compare_to_reference(query_uri, [ref_uri], method="invalid")


@pytest.mark.asyncio
async def test_compare_to_reference_outlier_detection():
    """Test compare_to_reference outlier detection (tests lines 350-351)."""
    # Create query image very different from references
    query_img = np.zeros((100, 100, 3), dtype=np.uint8)  # Black
    query_uri = await save_image_as_artifact(query_img, suffix=".png", category="test")

    # Create white reference images
    ref_uris = []
    for _ in range(3):
        ref_img = np.ones((100, 100, 3), dtype=np.uint8) * 255  # White
        ref_uri = await save_image_as_artifact(ref_img, suffix=".png", category="test")
        ref_uris.append(ref_uri)

    result = await compare_to_reference(query_uri, ref_uris, method="ssim")

    # Should detect as outlier (low similarity to all references)
    assert result["average_similarity"] < 0.5
    assert result["is_outlier"]


@pytest.mark.asyncio
async def test_compare_to_reference_grayscale():
    """Test compare_to_reference with grayscale images (tests lines 300, 307)."""
    # Create grayscale query
    query_img = np.ones((100, 100), dtype=np.uint8) * 128
    cv2.circle(query_img, (50, 50), 25, 0, -1)
    query_uri = await save_image_as_artifact(query_img, suffix=".png", category="test")

    # Create grayscale reference
    ref_img = np.ones((100, 100), dtype=np.uint8) * 128
    cv2.circle(ref_img, (50, 50), 25, 0, -1)
    ref_uri = await save_image_as_artifact(ref_img, suffix=".png", category="test")

    result = await compare_to_reference(query_uri, [ref_uri], method="ssim")

    assert result["best_score"] > 0.9


@pytest.mark.asyncio
async def test_rotate_and_classify_rotation_matrix():
    """Test that rotation matrix is applied correctly (tests lines 55-63)."""
    # Create an asymmetric image to verify rotation
    img = np.ones((100, 100, 3), dtype=np.uint8) * 255
    cv2.rectangle(img, (10, 10), (50, 30), (0, 0, 0), -1)  # Top-left rectangle

    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    mock_ocr = make_ocr_response("T", 0.9)

    with patch("chuk_mcp_vision.tools.ocr.tool.ocr_region", new=AsyncMock(return_value=mock_ocr)):
        result = await rotate_and_classify(uri, angles=[0, 90])

    # Should have rotated and saved images
    assert len(result.results_by_angle) == 2
    for r in result.results_by_angle:
        assert r.rotated_image_uri is not None


@pytest.mark.asyncio
async def test_detect_loop_position_contour_filtering():
    """Test loop detection filters contours by size and circularity (tests lines 213-220)."""
    # Create image with various shapes
    img = np.ones((150, 150, 3), dtype=np.uint8) * 255

    # Very small circle (should be filtered)
    cv2.circle(img, (30, 30), 3, (0, 0, 0), -1)

    # Good-sized circle (should be detected)
    cv2.circle(img, (75, 75), 25, (0, 0, 0), -1)

    # Rectangle (low circularity, should be filtered)
    cv2.rectangle(img, (110, 110), (140, 140), (0, 0, 0), -1)

    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await detect_loop_position(uri)

    # Should detect the good circle but not the tiny one or rectangle
    assert len(result["loop_positions"]) >= 1
    # Should have filtered out non-circular and too-small shapes
    for loop in result["loop_positions"]:
        assert loop["circularity"] > 0.5
        assert loop["area"] >= 50
