"""Tests for detection tools (lines, contours)."""

import pytest
import numpy as np
import cv2
from chuk_mcp_vision.tools.detection.lines import detect_lines
from chuk_mcp_vision.tools.detection.contours import detect_contours
from chuk_mcp_vision.tools.common import save_image_as_artifact


@pytest.mark.asyncio
async def test_detect_lines_horizontal():
    """Test detecting horizontal lines."""
    # Create image with horizontal lines
    img = np.ones((200, 200, 3), dtype=np.uint8) * 255
    cv2.line(img, (0, 50), (200, 50), (0, 0, 0), 2)
    cv2.line(img, (0, 100), (200, 100), (0, 0, 0), 2)
    cv2.line(img, (0, 150), (200, 150), (0, 0, 0), 2)

    uri = await save_image_as_artifact(img, suffix=".png", category="test")
    result = await detect_lines(uri, min_line_length=50, threshold=50)

    assert result.horizontal_lines >= 3
    assert result.image_width == 200
    assert result.image_height == 200
    assert len(result.lines) >= 3


@pytest.mark.asyncio
async def test_detect_lines_vertical():
    """Test detecting vertical lines."""
    # Create image with vertical lines
    img = np.ones((200, 200, 3), dtype=np.uint8) * 255
    cv2.line(img, (50, 0), (50, 200), (0, 0, 0), 2)
    cv2.line(img, (100, 0), (100, 200), (0, 0, 0), 2)
    cv2.line(img, (150, 0), (150, 200), (0, 0, 0), 2)

    uri = await save_image_as_artifact(img, suffix=".png", category="test")
    result = await detect_lines(uri, min_line_length=50, threshold=50)

    assert result.vertical_lines >= 3
    assert result.image_width == 200
    assert result.image_height == 200
    assert len(result.lines) >= 3


@pytest.mark.asyncio
async def test_detect_lines_grid():
    """Test detecting grid with both horizontal and vertical lines."""
    # Create grid
    img = np.ones((200, 200, 3), dtype=np.uint8) * 255

    # Horizontal lines
    for y in [50, 100, 150]:
        cv2.line(img, (0, y), (200, y), (0, 0, 0), 2)

    # Vertical lines
    for x in [50, 100, 150]:
        cv2.line(img, (x, 0), (x, 200), (0, 0, 0), 2)

    uri = await save_image_as_artifact(img, suffix=".png", category="test")
    result = await detect_lines(uri, min_line_length=50, threshold=50)

    assert result.horizontal_lines >= 3
    assert result.vertical_lines >= 3
    assert len(result.lines) >= 6


@pytest.mark.asyncio
async def test_detect_lines_with_parameters():
    """Test line detection with different parameters."""
    # Create image with lines of different lengths
    img = np.ones((200, 200, 3), dtype=np.uint8) * 255
    cv2.line(img, (0, 50), (200, 50), (0, 0, 0), 2)  # Long line
    cv2.line(img, (0, 100), (30, 100), (0, 0, 0), 2)  # Short line

    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    # With high min_line_length, should only detect long line
    result = await detect_lines(uri, min_line_length=100, threshold=50)
    assert result.horizontal_lines >= 1


@pytest.mark.asyncio
async def test_detect_lines_empty_image():
    """Test line detection on blank image."""
    # Create blank white image
    img = np.ones((200, 200, 3), dtype=np.uint8) * 255

    uri = await save_image_as_artifact(img, suffix=".png", category="test")
    result = await detect_lines(uri, min_line_length=50, threshold=100)

    # Should find no lines
    assert result.horizontal_lines == 0
    assert result.vertical_lines == 0
    assert len(result.lines) == 0
    assert result.image_width == 200
    assert result.image_height == 200


@pytest.mark.asyncio
async def test_detect_lines_diagonal():
    """Test detecting diagonal lines."""
    # Create image with diagonal line
    img = np.ones((200, 200, 3), dtype=np.uint8) * 255
    cv2.line(img, (0, 0), (200, 200), (0, 0, 0), 2)

    uri = await save_image_as_artifact(img, suffix=".png", category="test")
    result = await detect_lines(uri, min_line_length=50, threshold=50)

    # Should detect line, but not count as horizontal or vertical
    assert len(result.lines) >= 1
    # Diagonal line should not be counted as horizontal or vertical
    assert result.lines[0].angle > 10 and result.lines[0].angle < 170


@pytest.mark.asyncio
async def test_detect_lines_length_and_angle():
    """Test that line segments have correct length and angle."""
    # Create horizontal line
    img = np.ones((200, 200, 3), dtype=np.uint8) * 255
    cv2.line(img, (20, 100), (180, 100), (0, 0, 0), 2)

    uri = await save_image_as_artifact(img, suffix=".png", category="test")
    result = await detect_lines(uri, min_line_length=50, threshold=50)

    assert len(result.lines) >= 1
    line = result.lines[0]

    # Check angle is close to horizontal (0 or 180 degrees)
    assert line.angle < 10 or line.angle > 170

    # Check length is reasonable (should be close to 160 pixels)
    assert line.length > 100


@pytest.mark.asyncio
async def test_detect_contours_rectangle():
    """Test detecting contour of a rectangle."""
    # Create image with rectangle
    img = np.ones((200, 200, 3), dtype=np.uint8) * 255
    cv2.rectangle(img, (50, 50), (150, 150), (0, 0, 0), 2)

    uri = await save_image_as_artifact(img, suffix=".png", category="test")
    result = await detect_contours(uri, min_area=100)

    assert result.total_contours >= 1
    assert len(result.contours) >= 1
    assert result.image_width == 200
    assert result.image_height == 200

    # Check largest contour
    contour = result.contours[0]
    assert contour.area > 100
    assert contour.perimeter > 0
    assert contour.is_closed is True
    assert len(contour.points) > 0


@pytest.mark.asyncio
async def test_detect_contours_circle():
    """Test detecting contour of a circle."""
    # Create image with circle
    img = np.ones((200, 200, 3), dtype=np.uint8) * 255
    cv2.circle(img, (100, 100), 50, (0, 0, 0), 2)

    uri = await save_image_as_artifact(img, suffix=".png", category="test")
    result = await detect_contours(uri, min_area=100)

    assert result.total_contours >= 1
    assert len(result.contours) >= 1

    # Circle contour should have reasonable area
    contour = result.contours[0]
    assert contour.area > 100
    assert contour.perimeter > 0


@pytest.mark.asyncio
async def test_detect_contours_multiple():
    """Test detecting multiple contours."""
    # Create image with multiple shapes
    img = np.ones((200, 200, 3), dtype=np.uint8) * 255
    cv2.rectangle(img, (20, 20), (80, 80), (0, 0, 0), 2)
    cv2.rectangle(img, (120, 120), (180, 180), (0, 0, 0), 2)

    uri = await save_image_as_artifact(img, suffix=".png", category="test")
    result = await detect_contours(uri, min_area=100)

    assert result.total_contours >= 2
    assert len(result.contours) >= 2


@pytest.mark.asyncio
async def test_detect_contours_with_min_area():
    """Test contour detection with min_area filter."""
    # Create image with large and small shapes
    img = np.ones((200, 200, 3), dtype=np.uint8) * 255
    cv2.rectangle(img, (50, 50), (150, 150), (0, 0, 0), 2)  # Large
    cv2.rectangle(img, (10, 10), (15, 15), (0, 0, 0), 2)  # Small

    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    # With high min_area, should only detect large shape
    result = await detect_contours(uri, min_area=1000)

    # Should detect at least the large rectangle
    assert result.total_contours >= 1
    assert result.contours[0].area >= 1000


@pytest.mark.asyncio
async def test_detect_contours_max_contours():
    """Test contour detection with max_contours limit."""
    # Create image with many small shapes
    img = np.ones((200, 200, 3), dtype=np.uint8) * 255
    for i in range(10):
        x = 20 + i * 18
        cv2.rectangle(img, (x, 50), (x + 15, 65), (0, 0, 0), -1)

    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    # Limit to 5 contours
    result = await detect_contours(uri, min_area=10, max_contours=5)

    # Should return at most 5 contours
    assert len(result.contours) <= 5
    assert result.total_contours <= 5


@pytest.mark.asyncio
async def test_detect_contours_empty_image():
    """Test contour detection on blank image."""
    # Create blank white image
    img = np.ones((200, 200, 3), dtype=np.uint8) * 255

    uri = await save_image_as_artifact(img, suffix=".png", category="test")
    result = await detect_contours(uri, min_area=100)

    # Blank image may have the image boundary as a contour
    # Just verify the call succeeds and returns valid structure
    assert result.total_contours >= 0
    assert result.image_width == 200
    assert result.image_height == 200


@pytest.mark.asyncio
async def test_detect_contours_bounding_box():
    """Test that contours have valid bounding boxes."""
    # Create rectangle at known position
    img = np.ones((200, 200, 3), dtype=np.uint8) * 255
    cv2.rectangle(img, (50, 60), (150, 140), (0, 0, 0), -1)

    uri = await save_image_as_artifact(img, suffix=".png", category="test")
    result = await detect_contours(uri, min_area=100)

    assert len(result.contours) >= 1

    bbox = result.contours[0].bounding_box
    assert "x" in bbox
    assert "y" in bbox
    assert "width" in bbox
    assert "height" in bbox

    # Check bounding box is reasonable
    assert bbox["width"] > 0
    assert bbox["height"] > 0


@pytest.mark.asyncio
async def test_detect_contours_sorted_by_area():
    """Test that contours are sorted by area (largest first)."""
    # Create two rectangles of different sizes
    img = np.ones((200, 200, 3), dtype=np.uint8) * 255
    cv2.rectangle(img, (20, 20), (80, 80), (0, 0, 0), -1)  # Smaller
    cv2.rectangle(img, (100, 100), (190, 190), (0, 0, 0), -1)  # Larger

    uri = await save_image_as_artifact(img, suffix=".png", category="test")
    result = await detect_contours(uri, min_area=100)

    assert len(result.contours) >= 2

    # First contour should be larger than second
    assert result.contours[0].area >= result.contours[1].area
