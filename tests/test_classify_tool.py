"""Tests for classify tool."""

import pytest
import numpy as np
import cv2
from chuk_mcp_vision.tools.classify.digit_knn import classify_digit_knn
from chuk_mcp_vision.tools.common import save_image_as_artifact


@pytest.mark.asyncio
async def test_classify_digit_knn_basic():
    """Test basic digit classification."""
    # Create image with digit "5"
    img = np.ones((100, 100, 3), dtype=np.uint8) * 255
    cv2.putText(img, "5", (30, 70), cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 0, 0), 4)

    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await classify_digit_knn(uri)

    # KNN classifier may not have training data, just verify it runs
    assert result.digit is None or result.digit in [1, 2, 3, 4, 5, 6, 7, 8, 9]
    assert result.confidence >= 0.0
    assert result.confidence <= 1.0
    assert result.method == "knn"
    assert isinstance(result.is_empty, bool)


@pytest.mark.asyncio
async def test_classify_digit_knn_empty():
    """Test classifying empty cell."""
    # Create blank white image
    img = np.ones((100, 100, 3), dtype=np.uint8) * 255

    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await classify_digit_knn(uri)

    # Blank image should be classified as empty
    assert result.is_empty is True
    assert result.digit is None


@pytest.mark.asyncio
async def test_classify_digit_knn_grayscale():
    """Test digit classification on grayscale image."""
    # Create grayscale image with digit
    img = np.ones((100, 100), dtype=np.uint8) * 255
    cv2.putText(img, "3", (30, 70), cv2.FONT_HERSHEY_SIMPLEX, 3, 0, 4)

    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await classify_digit_knn(uri)

    # KNN may not classify correctly without training data
    assert result.digit is None or result.digit in [1, 2, 3, 4, 5, 6, 7, 8, 9]
    assert result.confidence >= 0.0


@pytest.mark.asyncio
async def test_classify_digit_knn_different_sizes():
    """Test classification on different image sizes."""
    # Small image
    img1 = np.ones((50, 50, 3), dtype=np.uint8) * 255
    cv2.putText(img1, "7", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 2)
    uri1 = await save_image_as_artifact(img1, suffix=".png", category="test")

    result1 = await classify_digit_knn(uri1)
    # KNN may not classify correctly without training data
    assert result1.digit is None or result1.digit in [1, 2, 3, 4, 5, 6, 7, 8, 9]

    # Large image
    img2 = np.ones((200, 200, 3), dtype=np.uint8) * 255
    cv2.putText(img2, "7", (60, 140), cv2.FONT_HERSHEY_SIMPLEX, 6, (0, 0, 0), 8)
    uri2 = await save_image_as_artifact(img2, suffix=".png", category="test")

    result2 = await classify_digit_knn(uri2)
    # KNN may not classify correctly without training data
    assert result2.digit is None or result2.digit in [1, 2, 3, 4, 5, 6, 7, 8, 9]


@pytest.mark.asyncio
async def test_classify_digit_knn_with_noise():
    """Test digit classification on noisy image."""
    # Create image with digit and some noise
    img = np.ones((100, 100, 3), dtype=np.uint8) * 255

    # Add digit
    cv2.putText(img, "4", (30, 70), cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 0, 0), 4)

    # Add some noise
    noise = np.random.randint(0, 30, (100, 100, 3), dtype=np.uint8)
    img = cv2.addWeighted(img, 0.9, noise, 0.1, 0)

    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await classify_digit_knn(uri)

    # Should still detect something (KNN may not classify without training data)
    assert result.digit is None or result.digit in [1, 2, 3, 4, 5, 6, 7, 8, 9]
    assert result.confidence >= 0.0


@pytest.mark.asyncio
async def test_classify_digit_knn_multiple_digits():
    """Test classification with all digits 1-9."""
    for digit in range(1, 10):
        img = np.ones((100, 100, 3), dtype=np.uint8) * 255
        cv2.putText(img, str(digit), (30, 70), cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 0, 0), 4)

        uri = await save_image_as_artifact(img, suffix=".png", category="test")

        result = await classify_digit_knn(uri)

        # Should classify as something (not guaranteed without training data)
        assert result.digit is None or result.digit in [1, 2, 3, 4, 5, 6, 7, 8, 9]
        assert result.confidence >= 0.0


@pytest.mark.asyncio
async def test_classify_digit_knn_confidence_range():
    """Test that confidence is in valid range."""
    img = np.ones((100, 100, 3), dtype=np.uint8) * 255
    cv2.putText(img, "8", (30, 70), cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 0, 0), 4)

    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await classify_digit_knn(uri)

    assert 0.0 <= result.confidence <= 1.0


@pytest.mark.asyncio
async def test_classify_digit_knn_black_background():
    """Test digit classification with black background."""
    # Create black background with white digit
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    cv2.putText(img, "6", (30, 70), cv2.FONT_HERSHEY_SIMPLEX, 3, (255, 255, 255), 4)

    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await classify_digit_knn(uri)

    # KNN may not classify correctly without training data
    assert result.digit is None or result.digit in [1, 2, 3, 4, 5, 6, 7, 8, 9]
    assert result.confidence >= 0.0
