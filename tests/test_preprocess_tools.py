"""Tests for preprocessing tools."""

import pytest
import numpy as np
from chuk_mcp_vision.tools.preprocess.enhance import (
    enhance_contrast,
    sharpen_image,
    upscale_image,
)
from chuk_mcp_vision.tools.preprocess.threshold import (
    adaptive_threshold,
    otsu_threshold,
)
from chuk_mcp_vision.tools.preprocess.morphology import (
    morphological_clean,
    remove_noise,
)
from chuk_mcp_vision.tools.common import save_image_as_artifact, load_image_from_artifact


@pytest.mark.asyncio
async def test_enhance_contrast_clahe():
    """Test CLAHE contrast enhancement."""
    img = np.ones((100, 100), dtype=np.uint8) * 128
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await enhance_contrast(uri, method="clahe")

    assert result.operation == "enhance_contrast_clahe"
    assert result.improvement_estimate > 0
    assert result.output_image_uri is not None
    assert "method" in result.parameters
    assert result.parameters["method"] == "clahe"


@pytest.mark.asyncio
async def test_enhance_contrast_histogram():
    """Test histogram equalization."""
    img = np.random.randint(50, 150, (100, 100), dtype=np.uint8)
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await enhance_contrast(uri, method="histogram")

    assert result.operation == "enhance_contrast_histogram"
    assert result.improvement_estimate > 0
    assert result.output_image_uri is not None


@pytest.mark.asyncio
async def test_enhance_contrast_normalize():
    """Test normalization enhancement."""
    img = np.random.randint(100, 150, (100, 100), dtype=np.uint8)
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await enhance_contrast(uri, method="normalize")

    assert result.operation == "enhance_contrast_normalize"
    assert result.improvement_estimate > 0
    assert result.output_image_uri is not None


@pytest.mark.asyncio
async def test_enhance_contrast_invalid_method():
    """Test enhance_contrast with invalid method."""
    img = np.ones((100, 100), dtype=np.uint8) * 128
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    with pytest.raises(ValueError, match="Unknown method"):
        await enhance_contrast(uri, method="invalid")


@pytest.mark.asyncio
async def test_enhance_contrast_color_image():
    """Test contrast enhancement on color image."""
    img = np.ones((100, 100, 3), dtype=np.uint8) * 128
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await enhance_contrast(uri, method="clahe")

    assert result.output_image_uri is not None

    # Load and verify it's grayscale output
    enhanced = await load_image_from_artifact(result.output_image_uri)
    assert enhanced is not None


@pytest.mark.asyncio
async def test_enhance_contrast_parameters():
    """Test enhance_contrast with custom parameters."""
    img = np.ones((100, 100), dtype=np.uint8) * 128
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await enhance_contrast(uri, method="clahe", clip_limit=3.0, tile_size=16)

    assert result.parameters["clip_limit"] == 3.0
    assert result.parameters["tile_size"] == 16


@pytest.mark.asyncio
async def test_sharpen_image():
    """Test image sharpening."""
    img = np.ones((100, 100, 3), dtype=np.uint8) * 128
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await sharpen_image(uri, strength=1.5)

    assert "sharpen" in result.operation
    assert result.output_image_uri is not None
    assert "strength" in result.parameters


@pytest.mark.asyncio
async def test_sharpen_image_different_strengths():
    """Test sharpening with different strength values."""
    img = np.ones((100, 100, 3), dtype=np.uint8) * 128
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    # Test weak sharpening
    result1 = await sharpen_image(uri, strength=0.5)
    assert result1.parameters["strength"] == 0.5

    # Test strong sharpening
    result2 = await sharpen_image(uri, strength=2.0)
    assert result2.parameters["strength"] == 2.0


@pytest.mark.asyncio
async def test_upscale_image():
    """Test image upscaling."""
    img = np.ones((50, 50, 3), dtype=np.uint8) * 128
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await upscale_image(uri, scale=2)

    assert "upscale" in result.operation
    assert result.output_image_uri is not None
    assert "scale" in result.parameters

    # Verify output size
    upscaled = await load_image_from_artifact(result.output_image_uri)
    assert upscaled.shape[0] == 100  # 50 * 2
    assert upscaled.shape[1] == 100


@pytest.mark.asyncio
async def test_upscale_image_different_methods():
    """Test upscaling with different interpolation methods."""
    img = np.ones((50, 50, 3), dtype=np.uint8) * 128
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    # Test bicubic (default)
    result1 = await upscale_image(uri, scale=2, method="bicubic")
    assert result1.parameters["method"] == "bicubic"

    # Test lanczos
    result2 = await upscale_image(uri, scale=2, method="lanczos")
    assert result2.parameters["method"] == "lanczos"


@pytest.mark.asyncio
async def test_adaptive_threshold():
    """Test adaptive thresholding."""
    img = np.random.randint(0, 255, (100, 100), dtype=np.uint8)
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await adaptive_threshold(uri, block_size=11, c_constant=2)

    assert result.operation == "adaptive_threshold"
    assert result.output_image_uri is not None
    assert result.parameters["block_size"] == 11
    assert result.parameters["c_constant"] == 2


@pytest.mark.asyncio
async def test_adaptive_threshold_different_block_sizes():
    """Test adaptive threshold with different block sizes."""
    img = np.random.randint(0, 255, (100, 100), dtype=np.uint8)
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    # Smaller block size
    result1 = await adaptive_threshold(uri, block_size=5, c_constant=2)
    assert result1.parameters["block_size"] == 5

    # Larger block size
    result2 = await adaptive_threshold(uri, block_size=21, c_constant=2)
    assert result2.parameters["block_size"] == 21


@pytest.mark.asyncio
async def test_adaptive_threshold_methods():
    """Test adaptive threshold with different methods."""
    img = np.random.randint(0, 255, (100, 100), dtype=np.uint8)
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    # Mean method
    result1 = await adaptive_threshold(uri, method="mean", block_size=11)
    assert result1.parameters["method"] == "mean"

    # Gaussian method
    result2 = await adaptive_threshold(uri, method="gaussian", block_size=11)
    assert result2.parameters["method"] == "gaussian"


@pytest.mark.asyncio
async def test_otsu_threshold():
    """Test Otsu's thresholding."""
    img = np.random.randint(0, 255, (100, 100), dtype=np.uint8)
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await otsu_threshold(uri)

    assert result.operation == "otsu_threshold"
    assert result.output_image_uri is not None


@pytest.mark.asyncio
async def test_otsu_threshold_color_image():
    """Test Otsu's threshold on color image."""
    img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await otsu_threshold(uri)

    assert result.output_image_uri is not None


@pytest.mark.asyncio
async def test_morphological_clean_open():
    """Test morphological opening."""
    img = np.ones((100, 100), dtype=np.uint8) * 255
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await morphological_clean(uri, operation="open", kernel_size=3)

    assert result.operation == "morphology_open"
    assert result.parameters["kernel_size"] == 3
    assert result.output_image_uri is not None


@pytest.mark.asyncio
async def test_morphological_clean_close():
    """Test morphological closing."""
    img = np.ones((100, 100), dtype=np.uint8) * 255
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await morphological_clean(uri, operation="close", kernel_size=3)

    assert result.operation == "morphology_close"
    assert result.parameters["kernel_size"] == 3


@pytest.mark.asyncio
async def test_morphological_clean_erode():
    """Test morphological erosion."""
    img = np.ones((100, 100), dtype=np.uint8) * 255
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await morphological_clean(uri, operation="erode", kernel_size=3)

    assert result.operation == "morphology_erode"
    assert result.parameters["kernel_size"] == 3


@pytest.mark.asyncio
async def test_morphological_clean_dilate():
    """Test morphological dilation."""
    img = np.ones((100, 100), dtype=np.uint8) * 255
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await morphological_clean(uri, operation="dilate", kernel_size=3)

    assert result.operation == "morphology_dilate"
    assert result.parameters["kernel_size"] == 3


@pytest.mark.asyncio
async def test_morphological_clean_different_kernel_sizes():
    """Test morphological operations with different kernel sizes."""
    img = np.ones((100, 100), dtype=np.uint8) * 255
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    # Small kernel
    result1 = await morphological_clean(uri, operation="open", kernel_size=3)
    assert result1.parameters["kernel_size"] == 3

    # Large kernel
    result2 = await morphological_clean(uri, operation="open", kernel_size=7)
    assert result2.parameters["kernel_size"] == 7


@pytest.mark.asyncio
async def test_remove_noise_bilateral():
    """Test bilateral noise removal."""
    img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await remove_noise(uri, method="bilateral")

    assert result.operation == "denoise_bilateral"
    assert result.output_image_uri is not None
    assert result.parameters["method"] == "bilateral"


@pytest.mark.asyncio
async def test_remove_noise_gaussian():
    """Test Gaussian noise removal."""
    img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await remove_noise(uri, method="gaussian")

    assert result.operation == "denoise_gaussian"
    assert result.parameters["method"] == "gaussian"


@pytest.mark.asyncio
async def test_remove_noise_nlm():
    """Test Non-Local Means noise removal."""
    img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await remove_noise(uri, method="nlm")

    assert result.operation == "denoise_nlm"
    assert result.parameters["method"] == "nlm"


@pytest.mark.asyncio
async def test_remove_noise_median():
    """Test median noise removal."""
    img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await remove_noise(uri, method="median")

    assert result.operation == "denoise_median"
    assert result.parameters["method"] == "median"


@pytest.mark.asyncio
async def test_remove_noise_with_strength():
    """Test noise removal with custom strength."""
    img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await remove_noise(uri, method="bilateral", strength=5)

    assert result.parameters["strength"] == 5


@pytest.mark.asyncio
async def test_enhance_contrast_grayscale_input():
    """Test enhance_contrast with grayscale input (tests else branch)."""
    # Create grayscale image directly
    img = np.random.randint(50, 200, (100, 100), dtype=np.uint8)
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await enhance_contrast(uri, method="clahe")

    assert result.operation == "enhance_contrast_clahe"
    assert result.output_image_uri is not None


@pytest.mark.asyncio
async def test_sharpen_image_grayscale_input():
    """Test sharpen_image with grayscale input (tests else branch)."""
    # Create grayscale image directly
    img = np.ones((100, 100), dtype=np.uint8) * 128
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await sharpen_image(uri, strength=1.5, method="unsharp")

    assert "sharpen" in result.operation
    assert result.output_image_uri is not None


@pytest.mark.asyncio
async def test_sharpen_image_laplacian():
    """Test sharpening with laplacian method."""
    img = np.ones((100, 100, 3), dtype=np.uint8) * 128
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await sharpen_image(uri, strength=1.5, method="laplacian")

    assert result.operation == "sharpen_laplacian"
    assert result.parameters["method"] == "laplacian"
    assert result.output_image_uri is not None


@pytest.mark.asyncio
async def test_sharpen_image_invalid_method():
    """Test sharpen_image with invalid method."""
    img = np.ones((100, 100, 3), dtype=np.uint8) * 128
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    with pytest.raises(ValueError, match="Unknown method"):
        await sharpen_image(uri, method="invalid")


@pytest.mark.asyncio
async def test_upscale_image_invalid_method():
    """Test upscale_image with invalid method."""
    img = np.ones((50, 50, 3), dtype=np.uint8) * 128
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    with pytest.raises(ValueError, match="Unknown method"):
        await upscale_image(uri, scale=2, method="invalid")


@pytest.mark.asyncio
async def test_upscale_image_nearest():
    """Test upscaling with nearest neighbor method."""
    img = np.ones((50, 50, 3), dtype=np.uint8) * 128
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await upscale_image(uri, scale=2, method="nearest")

    assert result.parameters["method"] == "nearest"
    assert result.output_image_uri is not None


@pytest.mark.asyncio
async def test_adaptive_threshold_mean_method():
    """Test adaptive_threshold with mean method."""
    img = np.random.randint(0, 255, (100, 100), dtype=np.uint8)
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await adaptive_threshold(uri, method="mean")

    assert result.operation == "adaptive_threshold"
    assert result.parameters["method"] == "mean"
    assert result.output_image_uri is not None


@pytest.mark.asyncio
async def test_adaptive_threshold_grayscale_input():
    """Test adaptive_threshold with grayscale input (tests line 43)."""
    img = np.random.randint(0, 255, (100, 100), dtype=np.uint8)
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await adaptive_threshold(uri, method="gaussian", block_size=11)

    assert result.operation == "adaptive_threshold"
    assert result.output_image_uri is not None


@pytest.mark.asyncio
async def test_adaptive_threshold_even_block_size():
    """Test adaptive_threshold with even block_size (tests line 47)."""
    img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    # Use even block_size to trigger the adjustment
    result = await adaptive_threshold(uri, method="gaussian", block_size=10)

    assert result.operation == "adaptive_threshold"
    # block_size should have been adjusted to 11
    assert result.parameters["block_size"] == 11
    assert result.output_image_uri is not None


@pytest.mark.asyncio
async def test_otsu_threshold_grayscale_input():
    """Test Otsu threshold with grayscale input (tests line 112)."""
    img = np.random.randint(0, 255, (100, 100), dtype=np.uint8)
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await otsu_threshold(uri)

    assert result.operation == "otsu_threshold"
    assert result.output_image_uri is not None


@pytest.mark.asyncio
async def test_otsu_threshold_even_blur_kernel():
    """Test Otsu threshold with even blur_kernel (tests line 117)."""
    img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    # Use even blur_kernel to trigger the adjustment
    result = await otsu_threshold(uri, blur_kernel=4)

    assert result.operation == "otsu_threshold"
    # blur_kernel should have been adjusted to 5
    assert result.parameters["blur_kernel"] == 5
    assert result.output_image_uri is not None


@pytest.mark.asyncio
async def test_morphological_clean_invalid_operation():
    """Test morphological_clean with invalid operation."""
    img = np.ones((100, 100), dtype=np.uint8) * 255
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    with pytest.raises(ValueError, match="Unknown operation"):
        await morphological_clean(uri, operation="invalid")


@pytest.mark.asyncio
async def test_morphological_clean_grayscale_input():
    """Test morphological_clean with grayscale input."""
    img = np.ones((100, 100), dtype=np.uint8) * 255
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await morphological_clean(uri, operation="open", kernel_size=5)

    assert result.operation == "morphology_open"
    assert result.output_image_uri is not None


@pytest.mark.asyncio
async def test_remove_noise_invalid_method():
    """Test remove_noise with invalid method."""
    img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    with pytest.raises(ValueError, match="Unknown method"):
        await remove_noise(uri, method="invalid")


@pytest.mark.asyncio
async def test_remove_noise_grayscale_input():
    """Test remove_noise with grayscale input."""
    img = np.random.randint(0, 255, (100, 100), dtype=np.uint8)
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await remove_noise(uri, method="gaussian")

    assert result.operation == "denoise_gaussian"
    assert result.output_image_uri is not None
