"""Tests for transform tools."""

import pytest
import numpy as np
from chuk_mcp_vision.tools.transform.crop import extract_region
from chuk_mcp_vision.tools.transform.perspective import perspective_transform
from chuk_mcp_vision.tools.common import save_image_as_artifact, load_image_from_artifact


@pytest.mark.asyncio
async def test_extract_region():
    """Test basic region extraction (crop)."""
    img = np.ones((200, 200, 3), dtype=np.uint8) * 255
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await extract_region(uri, x=50, y=50, width=100, height=100)

    assert result.output_width == 100
    assert result.output_height == 100
    assert result.region.x == 50
    assert result.region.y == 50
    assert result.region.width == 100
    assert result.region.height == 100
    assert result.output_image_uri is not None


@pytest.mark.asyncio
async def test_extract_region_loads():
    """Test that extracted region can be loaded."""
    img = np.random.randint(0, 255, (200, 200, 3), dtype=np.uint8)
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await extract_region(uri, x=50, y=50, width=100, height=100)

    # Load the extracted region
    extracted = await load_image_from_artifact(result.output_image_uri)

    assert extracted.shape[0] == 100
    assert extracted.shape[1] == 100


@pytest.mark.asyncio
async def test_extract_region_at_edge():
    """Test extracting region at image edge."""
    img = np.ones((200, 200, 3), dtype=np.uint8) * 128
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    # Extract from top-left corner
    result = await extract_region(uri, x=0, y=0, width=50, height=50)

    assert result.output_width == 50
    assert result.output_height == 50


@pytest.mark.asyncio
async def test_extract_region_clipping():
    """Test that region extraction clips to image bounds."""
    img = np.ones((200, 200, 3), dtype=np.uint8) * 255
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    # Try to extract beyond image bounds
    result = await extract_region(uri, x=150, y=150, width=100, height=100)

    # Should be clipped to 50x50 (200-150 = 50)
    assert result.output_width == 50
    assert result.output_height == 50


@pytest.mark.asyncio
async def test_extract_region_partial_out_of_bounds():
    """Test extracting region that goes partially out of bounds."""
    img = np.ones((200, 200, 3), dtype=np.uint8) * 255
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    # Start at edge and extend beyond
    result = await extract_region(uri, x=150, y=150, width=100, height=100)

    # Should be clipped to (150,150) to (200,200) = 50x50
    assert result.output_width == 50
    assert result.output_height == 50


@pytest.mark.asyncio
async def test_extract_region_fractional_coords():
    """Test extracting region with fractional coordinates."""
    img = np.ones((200, 200, 3), dtype=np.uint8) * 255
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    # Use fractional coordinates (should be converted to int)
    result = await extract_region(uri, x=50.7, y=50.3, width=99.8, height=99.5)

    # Should convert to integers - exact result depends on rounding
    assert result.output_width >= 99 and result.output_width <= 100
    assert result.output_height >= 99 and result.output_height <= 100


@pytest.mark.asyncio
async def test_extract_region_small():
    """Test extracting very small region."""
    img = np.ones((200, 200, 3), dtype=np.uint8) * 200
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    # Extract 1x1 pixel
    result = await extract_region(uri, x=100, y=100, width=1, height=1)

    assert result.output_width == 1
    assert result.output_height == 1


@pytest.mark.asyncio
async def test_perspective_transform():
    """Test basic perspective transformation."""
    img = np.ones((200, 200, 3), dtype=np.uint8) * 255
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    # Define corners (slightly skewed rectangle)
    result = await perspective_transform(
        uri,
        top_left_x=10,
        top_left_y=10,
        top_right_x=190,
        top_right_y=20,
        bottom_right_x=180,
        bottom_right_y=180,
        bottom_left_x=20,
        bottom_left_y=190,
        output_width=200,
        output_height=200,
    )

    assert result.output_width == 200
    assert result.output_height == 200
    assert result.output_image_uri is not None
    assert result.transform_matrix is not None
    assert len(result.transform_matrix) == 3  # 3x3 matrix


@pytest.mark.asyncio
async def test_perspective_transform_loads():
    """Test that perspective transformed image can be loaded."""
    img = np.ones((200, 200, 3), dtype=np.uint8) * 128
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await perspective_transform(
        uri,
        top_left_x=10,
        top_left_y=10,
        top_right_x=190,
        top_right_y=10,
        bottom_right_x=190,
        bottom_right_y=190,
        bottom_left_x=10,
        bottom_left_y=190,
        output_width=150,
        output_height=150,
    )

    # Load the transformed image
    transformed = await load_image_from_artifact(result.output_image_uri)

    assert transformed.shape[0] == 150
    assert transformed.shape[1] == 150


@pytest.mark.asyncio
async def test_perspective_transform_different_sizes():
    """Test perspective transform with different output sizes."""
    img = np.ones((200, 200, 3), dtype=np.uint8) * 255
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    # Transform to different size
    result = await perspective_transform(
        uri,
        top_left_x=0,
        top_left_y=0,
        top_right_x=200,
        top_right_y=0,
        bottom_right_x=200,
        bottom_right_y=200,
        bottom_left_x=0,
        bottom_left_y=200,
        output_width=400,
        output_height=300,
    )

    assert result.output_width == 400
    assert result.output_height == 300


@pytest.mark.asyncio
async def test_perspective_transform_matrix_format():
    """Test that transform matrix is in correct format."""
    img = np.ones((100, 100, 3), dtype=np.uint8) * 255
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await perspective_transform(
        uri,
        top_left_x=0,
        top_left_y=0,
        top_right_x=100,
        top_right_y=0,
        bottom_right_x=100,
        bottom_right_y=100,
        bottom_left_x=0,
        bottom_left_y=100,
        output_width=100,
        output_height=100,
    )

    # Matrix should be 3x3
    assert len(result.transform_matrix) == 3
    assert len(result.transform_matrix[0]) == 3
    assert len(result.transform_matrix[1]) == 3
    assert len(result.transform_matrix[2]) == 3


@pytest.mark.asyncio
async def test_perspective_transform_trapezoid():
    """Test perspective transform from trapezoid to rectangle."""
    img = np.ones((200, 200, 3), dtype=np.uint8) * 255
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    # Define trapezoid (narrower at top)
    result = await perspective_transform(
        uri,
        top_left_x=50,
        top_left_y=20,
        top_right_x=150,
        top_right_y=20,
        bottom_right_x=180,
        bottom_right_y=180,
        bottom_left_x=20,
        bottom_left_y=180,
        output_width=200,
        output_height=200,
    )

    assert result.output_width == 200
    assert result.output_height == 200
    assert result.output_image_uri is not None


@pytest.mark.asyncio
async def test_extract_region_preserves_content():
    """Test that extracted region preserves image content."""
    # Create image with specific pattern
    img = np.zeros((200, 200, 3), dtype=np.uint8)
    img[50:150, 50:150] = [0, 0, 255]  # Red square in BGR format

    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    # Extract the red square
    result = await extract_region(uri, x=50, y=50, width=100, height=100)

    # Load and verify
    extracted = await load_image_from_artifact(result.output_image_uri)

    # Should be mostly red
    assert extracted.shape == (100, 100, 3)
    # Check that red channel (index 2 in BGR) has high values
    assert np.mean(extracted[:, :, 2]) > 200


@pytest.mark.asyncio
async def test_perspective_transform_identity():
    """Test perspective transform with identity transformation."""
    img = np.ones((100, 100, 3), dtype=np.uint8) * 128
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    # Identity transform (corners match output exactly)
    result = await perspective_transform(
        uri,
        top_left_x=0,
        top_left_y=0,
        top_right_x=99,
        top_right_y=0,
        bottom_right_x=99,
        bottom_right_y=99,
        bottom_left_x=0,
        bottom_left_y=99,
        output_width=100,
        output_height=100,
    )

    assert result.output_width == 100
    assert result.output_height == 100

    # Load and verify dimensions
    transformed = await load_image_from_artifact(result.output_image_uri)
    assert transformed.shape[0] == 100
    assert transformed.shape[1] == 100
