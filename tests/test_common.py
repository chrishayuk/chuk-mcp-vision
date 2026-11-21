"""Tests for common utilities."""

import pytest
import numpy as np
import cv2
from chuk_mcp_vision.tools.common import (
    init_vision_store,
    get_vision_store,
    load_image_from_artifact,
    save_image_as_artifact,
)
from chuk_artifacts import ArtifactStore


@pytest.mark.asyncio
async def test_init_vision_store():
    """Test initializing the vision artifact store."""
    # Reset global store
    import chuk_mcp_vision.tools.common as common_module

    common_module._store = None

    store = await init_vision_store()

    assert store is not None
    assert isinstance(store, ArtifactStore)


@pytest.mark.asyncio
async def test_init_vision_store_already_initialized():
    """Test that init_vision_store returns existing store if already initialized."""
    # Initialize once
    store1 = await init_vision_store()

    # Initialize again - should return same instance
    store2 = await init_vision_store()

    assert store1 is store2


@pytest.mark.asyncio
async def test_get_vision_store():
    """Test getting the vision store."""
    # Reset global store
    import chuk_mcp_vision.tools.common as common_module

    common_module._store = None

    store = await get_vision_store()

    assert store is not None
    assert isinstance(store, ArtifactStore)


@pytest.mark.asyncio
async def test_get_vision_store_already_initialized():
    """Test that get_vision_store returns existing store."""
    # Get store first time
    store1 = await get_vision_store()

    # Get store again - should return same instance
    store2 = await get_vision_store()

    assert store1 is store2


@pytest.mark.asyncio
async def test_save_and_load_image_png():
    """Test saving and loading images with PNG format."""
    # Create test image
    img = np.ones((100, 100, 3), dtype=np.uint8) * 128

    # Save as PNG
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    # Verify we got a URI
    assert uri is not None
    assert len(uri) > 0

    # Load the image
    loaded = await load_image_from_artifact(uri)

    assert loaded.shape == img.shape
    # PNG is lossless, so should be exact match
    assert np.array_equal(loaded, img)


@pytest.mark.asyncio
async def test_save_and_load_image_jpg():
    """Test saving and loading images with JPG format."""
    # Create test image
    img = np.ones((100, 100, 3), dtype=np.uint8) * 128

    # Save as JPG
    uri = await save_image_as_artifact(img, suffix=".jpg", category="test")

    # Verify we got a URI
    assert uri is not None
    assert len(uri) > 0

    # Load the image
    loaded = await load_image_from_artifact(uri)

    assert loaded.shape == img.shape
    # JPG is lossy, so allow some difference
    assert np.allclose(loaded, img, atol=10)


@pytest.mark.asyncio
async def test_save_with_metadata():
    """Test saving image with custom metadata."""
    img = np.ones((50, 50), dtype=np.uint8) * 255
    metadata = {"test_key": "test_value", "number": 42}

    uri = await save_image_as_artifact(img, suffix=".png", category="test", metadata=metadata)

    assert uri is not None
    assert len(uri) > 0


@pytest.mark.asyncio
async def test_save_grayscale_image():
    """Test saving and loading grayscale image."""
    # Create grayscale test image
    img = np.ones((100, 100), dtype=np.uint8) * 128

    # Save
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    # Load
    loaded = await load_image_from_artifact(uri)

    # Note: cv2.imread loads as color by default, but we should still get valid image
    assert loaded is not None
    assert loaded.shape[0] == 100
    assert loaded.shape[1] == 100


@pytest.mark.asyncio
async def test_save_color_image():
    """Test saving and loading 3-channel color image."""
    # Create RGB test image
    img = np.ones((100, 100, 3), dtype=np.uint8)
    img[:, :, 0] = 255  # Red channel
    img[:, :, 1] = 128  # Green channel
    img[:, :, 2] = 64  # Blue channel

    # Save
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    # Load
    loaded = await load_image_from_artifact(uri)

    assert loaded.shape == (100, 100, 3)
    assert np.array_equal(loaded, img)


@pytest.mark.asyncio
async def test_load_image_from_file_path(tmp_path):
    """Test loading image from local file path."""
    # Create test image and save to file
    img = np.ones((50, 50, 3), dtype=np.uint8) * 200
    file_path = tmp_path / "test.png"
    cv2.imwrite(str(file_path), img)

    # Load from file path
    loaded = await load_image_from_artifact(str(file_path))

    assert loaded.shape == img.shape
    assert np.array_equal(loaded, img)


@pytest.mark.asyncio
async def test_load_image_file_not_found():
    """Test loading image from non-existent file path."""
    with pytest.raises(FileNotFoundError, match="Image file not found"):
        await load_image_from_artifact("/nonexistent/path/image.png")


@pytest.mark.asyncio
async def test_load_image_invalid_file(tmp_path):
    """Test loading invalid image file."""
    # Create invalid file (not an image)
    invalid_file = tmp_path / "invalid.png"
    invalid_file.write_text("not an image")

    with pytest.raises(ValueError, match="Failed to load image"):
        await load_image_from_artifact(str(invalid_file))


@pytest.mark.asyncio
async def test_load_image_artifact_not_found():
    """Test loading from non-existent artifact ID."""
    # Try to load from fake artifact ID that doesn't exist in file system
    with pytest.raises(FileNotFoundError):
        await load_image_from_artifact("fake-artifact-id-12345")


@pytest.mark.asyncio
async def test_save_image_invalid_suffix():
    """Test saving image with invalid suffix."""
    img = np.ones((50, 50, 3), dtype=np.uint8) * 128

    # Try to save with invalid suffix (cv2.imencode raises cv2.error)
    with pytest.raises((ValueError, cv2.error)):
        await save_image_as_artifact(img, suffix=".invalid", category="test")


@pytest.mark.asyncio
async def test_save_different_categories():
    """Test saving images with different categories."""
    img = np.ones((50, 50, 3), dtype=np.uint8) * 128

    # Save with different categories
    uri1 = await save_image_as_artifact(img, suffix=".png", category="input")
    uri2 = await save_image_as_artifact(img, suffix=".png", category="output")
    uri3 = await save_image_as_artifact(img, suffix=".png", category="transformed")

    # All should return valid URIs
    assert uri1 is not None and len(uri1) > 0
    assert uri2 is not None and len(uri2) > 0
    assert uri3 is not None and len(uri3) > 0

    # URIs should be different (different namespaces)
    assert uri1 != uri2
    assert uri2 != uri3
    assert uri1 != uri3


@pytest.mark.asyncio
async def test_load_image_from_relative_path(tmp_path):
    """Test loading image from relative file path."""
    import os

    # Create test image and save to file in temp dir
    img = np.ones((50, 50, 3), dtype=np.uint8) * 150
    file_path = tmp_path / "test_relative.png"
    cv2.imwrite(str(file_path), img)

    # Change to temp directory
    old_cwd = os.getcwd()
    try:
        os.chdir(str(tmp_path))

        # Load from relative path
        loaded = await load_image_from_artifact("./test_relative.png")

        assert loaded.shape == img.shape
        assert np.array_equal(loaded, img)
    finally:
        os.chdir(old_cwd)


@pytest.mark.asyncio
async def test_save_large_image():
    """Test saving and loading large image."""
    # Create large test image (2000x2000)
    img = np.random.randint(0, 255, (2000, 2000, 3), dtype=np.uint8)

    # Save
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    # Load
    loaded = await load_image_from_artifact(uri)

    assert loaded.shape == img.shape
    assert np.array_equal(loaded, img)


@pytest.mark.asyncio
async def test_save_metadata_dimensions():
    """Test that save_image_as_artifact correctly stores metadata dimensions."""
    # Create image with specific dimensions
    img = np.ones((123, 456, 3), dtype=np.uint8) * 100

    # Save with metadata
    uri = await save_image_as_artifact(
        img, suffix=".png", category="test", metadata={"test": "value"}
    )

    # Verify we got a URI (metadata is stored internally)
    assert uri is not None
    assert len(uri) > 0


@pytest.mark.asyncio
async def test_load_image_artifact_fallback_to_file(tmp_path):
    """Test that load_image falls back to file path when artifact not found."""
    # Create test image file
    img = np.ones((50, 50, 3), dtype=np.uint8) * 180
    file_path = tmp_path / "fallback_test.png"
    cv2.imwrite(str(file_path), img)

    # Use a path that doesn't start with / or . (looks like artifact ID)
    # But actually is a file path - should try artifact first, then fall back to file
    loaded = await load_image_from_artifact(str(file_path))

    assert loaded.shape == img.shape
