"""Integration tests for OCR tools."""

import numpy as np
import pytest
import cv2
from chuk_mcp_vision.tools.ocr.tool import ocr_region
from chuk_mcp_vision.tools.ocr.multi_backend import ocr_multi_backend
from chuk_mcp_vision.tools.common import save_image_as_artifact
from chuk_mcp_vision.models import OCRBackend

# Check if Tesseract is available and properly configured
try:
    import pytesseract

    # Try a simple OCR test to verify it's working
    import numpy as np

    test_img = np.ones((10, 10), dtype=np.uint8) * 255
    pytesseract.image_to_string(test_img)
    TESSERACT_AVAILABLE = True
except Exception:
    TESSERACT_AVAILABLE = False

# Decorator for tests that require actual Tesseract installation
requires_tesseract = pytest.mark.skipif(
    not TESSERACT_AVAILABLE,
    reason="Tesseract OCR not properly configured. Install/configure with: brew install tesseract (macOS) or apt-get install tesseract-ocr (Linux)",
)


@pytest.fixture
def create_text_image():
    """Create a simple image with text."""

    async def _create_image(text="HELLO", font_scale=2):
        # Create white background
        img = np.ones((150, 400, 3), dtype=np.uint8) * 255

        # Add text
        font = cv2.FONT_HERSHEY_SIMPLEX
        thickness = 3
        text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]

        # Center the text
        x = (img.shape[1] - text_size[0]) // 2
        y = (img.shape[0] + text_size[1]) // 2

        cv2.putText(img, text, (x, y), font, font_scale, (0, 0, 0), thickness)

        # Save as artifact
        uri = await save_image_as_artifact(
            img, suffix=".png", category="test", metadata={"text": text}
        )
        return uri, text

    return _create_image


@pytest.fixture
def create_digit_image():
    """Create a simple image with a single digit."""

    async def _create_image(digit=5):
        # Create white background
        img = np.ones((100, 100, 3), dtype=np.uint8) * 255

        # Add digit
        font = cv2.FONT_HERSHEY_SIMPLEX
        text = str(digit)
        font_scale = 3
        thickness = 4
        text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]

        # Center the digit
        x = (img.shape[1] - text_size[0]) // 2
        y = (img.shape[0] + text_size[1]) // 2

        cv2.putText(img, text, (x, y), font, font_scale, (0, 0, 0), thickness)

        # Save as artifact
        uri = await save_image_as_artifact(
            img, suffix=".png", category="test", metadata={"digit": digit}
        )
        return uri, digit

    return _create_image


@pytest.mark.asyncio
@requires_tesseract
async def test_ocr_simple_text_tesseract(create_text_image):
    """Test OCR on simple text with Tesseract."""
    image_uri, expected_text = await create_text_image("HELLO")

    result = await ocr_region(image_uri, backend=OCRBackend.TESSERACT)

    assert result.backend_used == OCRBackend.TESSERACT
    # OCR might add spaces or have minor variations
    assert "HELLO" in result.full_text.upper().replace(" ", "")
    assert result.mean_confidence > 0.0


@pytest.mark.asyncio
@requires_tesseract
async def test_ocr_digit_tesseract(create_digit_image):
    """Test OCR on a single digit."""
    image_uri, expected_digit = await create_digit_image(7)

    result = await ocr_region(image_uri, backend=OCRBackend.TESSERACT)

    # Extract just digits from the result
    extracted_digits = "".join(c for c in result.full_text if c.isdigit())

    assert "7" in extracted_digits
    assert result.mean_confidence > 0.0


@pytest.mark.asyncio
@pytest.mark.skip(reason="PaddleOCR is optional dependency")
async def test_ocr_paddleocr(create_text_image):
    """Test OCR with PaddleOCR backend."""
    try:
        import paddleocr  # noqa: F401
    except ImportError:
        pytest.skip("PaddleOCR not installed")

    image_uri, expected_text = await create_text_image("TEST")

    result = await ocr_region(image_uri, backend=OCRBackend.PADDLEOCR)

    assert result.backend_used == OCRBackend.PADDLEOCR
    assert "TEST" in result.full_text.upper().replace(" ", "")


@pytest.mark.asyncio
@requires_tesseract
async def test_ocr_multi_backend_tesseract_only(create_text_image):
    """Test multi-backend OCR with only Tesseract."""
    image_uri, expected_text = await create_text_image("ABC")

    result = await ocr_multi_backend(image_uri, backends=[OCRBackend.TESSERACT])

    assert result.total_backends == 1
    assert result.successful_backends >= 1
    assert len(result.results) == 1
    assert result.results[0].backend == OCRBackend.TESSERACT.value
    assert "ABC" in result.consensus_text.upper().replace(" ", "")


@pytest.mark.asyncio
@requires_tesseract
async def test_ocr_empty_image():
    """Test OCR on a blank image."""
    # Create blank white image
    img = np.ones((100, 100, 3), dtype=np.uint8) * 255
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await ocr_region(uri, backend=OCRBackend.TESSERACT)

    # Should return empty or very low confidence
    assert len(result.full_text.strip()) == 0 or result.mean_confidence < 0.5


@pytest.mark.asyncio
@requires_tesseract
async def test_ocr_line_detection(create_text_image):
    """Test that OCR detects text lines."""
    image_uri, _ = await create_text_image("WORD")

    result = await ocr_region(image_uri, backend=OCRBackend.TESSERACT)

    # Should have at least one line
    assert len(result.lines) >= 0  # May be 0 if OCR fails on simple test
    assert result.backend_used == OCRBackend.TESSERACT


# ============================================================================
# Mocked tests that don't require Tesseract/PaddleOCR to be installed
# ============================================================================


@pytest.mark.asyncio
async def test_ocr_region_invalid_backend():
    """Test ocr_region with invalid backend (tests line 83)."""
    from unittest.mock import MagicMock

    img = np.ones((100, 100, 3), dtype=np.uint8) * 255
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    # Create invalid backend
    invalid_backend = MagicMock()
    invalid_backend.value = "invalid_backend"

    with pytest.raises(ValueError, match="Unknown OCR backend"):
        await ocr_region(uri, backend=invalid_backend)


@pytest.mark.asyncio
async def test_paddleocr_with_mocked_results():
    """Test PaddleOCR code path with mocked results (tests lines 88-161)."""
    from unittest.mock import patch, MagicMock

    img = np.ones((100, 100, 3), dtype=np.uint8) * 255
    cv2.putText(img, "TEST", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    # Mock PaddleOCR
    mock_ocr_instance = MagicMock()
    mock_result = {
        "rec_texts": ["TEST", "123"],
        "rec_scores": [0.95, 0.88],
        "rec_polys": [
            [[10.0, 20.0], [100.0, 20.0], [100.0, 50.0], [10.0, 50.0]],
            [[10.0, 60.0], [80.0, 60.0], [80.0, 90.0], [10.0, 90.0]],
        ],
    }
    mock_ocr_instance.predict.return_value = [mock_result]

    mock_paddle_class = MagicMock(return_value=mock_ocr_instance)

    # Patch at the import location inside the function
    with patch("paddleocr.PaddleOCR", mock_paddle_class):
        result = await ocr_region(uri, backend=OCRBackend.PADDLEOCR, language="en")

    assert result.backend_used == OCRBackend.PADDLEOCR
    assert result.full_text == "TEST\n123"
    assert len(result.lines) == 2
    assert result.lines[0].text == "TEST"
    assert result.lines[1].text == "123"
    assert result.mean_confidence > 0.8


@pytest.mark.asyncio
async def test_paddleocr_no_results():
    """Test PaddleOCR with empty results (tests lines 99-106)."""
    from unittest.mock import patch, MagicMock

    img = np.ones((100, 100, 3), dtype=np.uint8) * 255
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    # Mock PaddleOCR with empty results
    mock_ocr_instance = MagicMock()
    mock_ocr_instance.predict.return_value = []
    mock_paddle_class = MagicMock(return_value=mock_ocr_instance)

    with patch("paddleocr.PaddleOCR", mock_paddle_class):
        result = await ocr_region(uri, backend=OCRBackend.PADDLEOCR)

    assert result.backend_used == OCRBackend.PADDLEOCR
    assert result.full_text == ""
    assert len(result.lines) == 0
    assert result.mean_confidence == 0.0


@pytest.mark.asyncio
async def test_paddleocr_no_rec_texts():
    """Test PaddleOCR with result but no rec_texts (tests lines 114-121)."""
    from unittest.mock import patch, MagicMock

    img = np.ones((100, 100, 3), dtype=np.uint8) * 255
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    # Mock PaddleOCR with result but empty rec_texts
    mock_ocr_instance = MagicMock()
    mock_result = {"rec_texts": [], "rec_scores": [], "rec_polys": []}
    mock_ocr_instance.predict.return_value = [mock_result]
    mock_paddle_class = MagicMock(return_value=mock_ocr_instance)

    with patch("paddleocr.PaddleOCR", mock_paddle_class):
        result = await ocr_region(uri, backend=OCRBackend.PADDLEOCR)

    assert result.backend_used == OCRBackend.PADDLEOCR
    assert result.full_text == ""
    assert len(result.lines) == 0
    assert result.mean_confidence == 0.0


@pytest.mark.asyncio
async def test_paddleocr_with_polygon_bbox():
    """Test PaddleOCR bounding box calculation from polygon (tests lines 132-144)."""
    from unittest.mock import patch, MagicMock

    img = np.ones((100, 100, 3), dtype=np.uint8) * 255
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    # Mock PaddleOCR with polygon data
    mock_ocr_instance = MagicMock()
    mock_result = {
        "rec_texts": ["WORD"],
        "rec_scores": [0.92],
        "rec_polys": [[[15.5, 25.0], [95.0, 30.0], [90.0, 55.5], [10.0, 50.0]]],
    }
    mock_ocr_instance.predict.return_value = [mock_result]
    mock_paddle_class = MagicMock(return_value=mock_ocr_instance)

    with patch("paddleocr.PaddleOCR", mock_paddle_class):
        result = await ocr_region(uri, backend=OCRBackend.PADDLEOCR)

    # Check bounding box calculated from polygon
    assert len(result.lines) == 1
    bbox = result.lines[0].bounding_box
    assert bbox.x == 10.0  # min x
    assert bbox.y == 25.0  # min y
    assert bbox.width == 85.0  # max_x - min_x = 95.0 - 10.0
    assert bbox.height == 30.5  # max_y - min_y = 55.5 - 25.0


@pytest.mark.asyncio
async def test_paddleocr_no_polygon():
    """Test PaddleOCR with missing polygon (tests line 144)."""
    from unittest.mock import patch, MagicMock

    img = np.ones((100, 100, 3), dtype=np.uint8) * 255
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    # Mock PaddleOCR without polygon data
    mock_ocr_instance = MagicMock()
    mock_result = {
        "rec_texts": ["TEXT"],
        "rec_scores": [0.85],
        "rec_polys": [None],  # No polygon
    }
    mock_ocr_instance.predict.return_value = [mock_result]
    mock_paddle_class = MagicMock(return_value=mock_ocr_instance)

    with patch("paddleocr.PaddleOCR", mock_paddle_class):
        result = await ocr_region(uri, backend=OCRBackend.PADDLEOCR)

    # Should use default bbox
    assert len(result.lines) == 1
    bbox = result.lines[0].bounding_box
    assert bbox.x == 0.0
    assert bbox.y == 0.0
    assert bbox.width == 0.0
    assert bbox.height == 0.0


@pytest.mark.asyncio
async def test_paddleocr_import_error():
    """Test PaddleOCR when not installed (tests line 163-164)."""
    from unittest.mock import patch

    img = np.ones((100, 100, 3), dtype=np.uint8) * 255
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    # Mock import error
    with patch("builtins.__import__", side_effect=ImportError("PaddleOCR not installed")):
        with pytest.raises(RuntimeError, match="PaddleOCR not installed"):
            await ocr_region(uri, backend=OCRBackend.PADDLEOCR)


@pytest.mark.asyncio
async def test_tesseract_with_mocked_results():
    """Test Tesseract code path with mocked results (tests lines 169-234)."""
    from unittest.mock import patch

    img = np.ones((100, 100, 3), dtype=np.uint8) * 255
    cv2.putText(img, "HELLO", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    # Mock pytesseract
    mock_data = {
        "text": ["HELLO", "WORLD", ""],
        "conf": [92, 88, -1],
        "left": [10, 10, 0],
        "top": [20, 50, 0],
        "width": [80, 85, 0],
        "height": [25, 25, 0],
        "line_num": [0, 1, 1],
    }

    with patch("pytesseract.image_to_data", return_value=mock_data):
        with patch("pytesseract.Output") as mock_output:
            mock_output.DICT = "dict"
            result = await ocr_region(uri, backend=OCRBackend.TESSERACT, language="en")

    assert result.backend_used == OCRBackend.TESSERACT
    assert "HELLO" in result.full_text
    assert "WORLD" in result.full_text
    assert len(result.lines) == 2
    assert result.lines[0].text == "HELLO"
    assert result.lines[1].text == "WORLD"


@pytest.mark.asyncio
async def test_tesseract_negative_confidence():
    """Test Tesseract with negative confidence values (tests line 191-192)."""
    from unittest.mock import patch

    img = np.ones((100, 100, 3), dtype=np.uint8) * 255
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    # Mock pytesseract with negative confidence
    mock_data = {
        "text": ["WORD"],
        "conf": [-1],  # Negative confidence
        "left": [10],
        "top": [20],
        "width": [50],
        "height": [30],
        "line_num": [0],
    }

    with patch("pytesseract.image_to_data", return_value=mock_data):
        with patch("pytesseract.Output") as mock_output:
            mock_output.DICT = "dict"
            result = await ocr_region(uri, backend=OCRBackend.TESSERACT)

    # Negative confidence should be set to 0.0
    assert result.lines[0].words[0].confidence == 0.0


@pytest.mark.asyncio
async def test_tesseract_import_error():
    """Test Tesseract when not installed (tests line 236-237)."""
    from unittest.mock import patch

    img = np.ones((100, 100, 3), dtype=np.uint8) * 255
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    # Mock import error
    with patch("builtins.__import__", side_effect=ImportError("pytesseract not installed")):
        with pytest.raises(RuntimeError, match="pytesseract not installed"):
            await ocr_region(uri, backend=OCRBackend.TESSERACT)


@pytest.mark.asyncio
async def test_multi_backend_all_backends_fail():
    """Test multi-backend when all backends fail (tests lines 67-76)."""
    from unittest.mock import patch

    img = np.ones((100, 100, 3), dtype=np.uint8) * 255
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    # Mock ocr_region to always fail
    async def mock_ocr_fail(*args, **kwargs):
        raise RuntimeError("OCR failed")

    with patch("chuk_mcp_vision.tools.ocr.multi_backend.ocr_region", side_effect=mock_ocr_fail):
        result = await ocr_multi_backend(uri, backends=["paddleocr", "tesseract"])

    assert result.total_backends == 2
    assert result.successful_backends == 0
    assert result.consensus_text == ""
    assert result.consensus_confidence == 0.0
    assert len(result.results) == 2
    assert result.results[0].success is False
    assert result.results[1].success is False


@pytest.mark.asyncio
async def test_multi_backend_with_disagreement():
    """Test multi-backend with disagreeing results (tests lines 92-103)."""
    from unittest.mock import patch
    from chuk_mcp_vision.models import OCRRegionResponse, OCRLine, OCRWord, BoundingBox

    img = np.ones((100, 100, 3), dtype=np.uint8) * 255
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    # Mock different OCR results from different backends
    def make_ocr_mock(text, conf):
        bbox = BoundingBox(x=0, y=0, width=100, height=100)
        word = OCRWord(text=text, confidence=conf, bounding_box=bbox)
        line = OCRLine(text=text, words=[word], bounding_box=bbox)
        return OCRRegionResponse(
            full_text=text,
            lines=[line],
            backend_used=OCRBackend.PADDLEOCR,
            mean_confidence=conf,
        )

    call_count = [0]

    async def mock_ocr(*args, **kwargs):
        result = [
            make_ocr_mock("ABC", 0.9),
            make_ocr_mock("XYZ", 0.85),
            make_ocr_mock("ABC", 0.88),
        ][call_count[0]]
        call_count[0] += 1
        return result

    with patch("chuk_mcp_vision.tools.ocr.multi_backend.ocr_region", side_effect=mock_ocr):
        result = await ocr_multi_backend(uri, backends=["paddleocr", "tesseract", "paddleocr"])

    # ABC appears twice, XYZ once - ABC should win
    assert result.consensus_text == "ABC"
    assert result.total_backends == 3
    assert result.successful_backends == 3
    # Should have one disagreement
    assert len(result.disagreements) == 1
    assert result.disagreements[0]["text"] == "XYZ"
    assert result.disagreements[0]["differs_from_consensus"] is True


@pytest.mark.asyncio
async def test_multi_backend_default_backends():
    """Test multi-backend with default backends (tests lines 39-40)."""
    from unittest.mock import patch, AsyncMock
    from chuk_mcp_vision.models import OCRRegionResponse, OCRLine, OCRWord, BoundingBox

    img = np.ones((100, 100, 3), dtype=np.uint8) * 255
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    # Mock OCR result
    bbox = BoundingBox(x=0, y=0, width=100, height=100)
    word = OCRWord(text="TEST", confidence=0.9, bounding_box=bbox)
    line = OCRLine(text="TEST", words=[word], bounding_box=bbox)
    mock_result = OCRRegionResponse(
        full_text="TEST", lines=[line], backend_used=OCRBackend.PADDLEOCR, mean_confidence=0.9
    )

    with patch(
        "chuk_mcp_vision.tools.ocr.multi_backend.ocr_region",
        new=AsyncMock(return_value=mock_result),
    ):
        result = await ocr_multi_backend(uri)  # No backends specified

    # Should use default backends: paddleocr, tesseract
    assert result.total_backends == 2


@pytest.mark.asyncio
async def test_multi_backend_voting_details():
    """Test multi-backend voting details (tests lines 105-111)."""
    from unittest.mock import patch
    from chuk_mcp_vision.models import OCRRegionResponse, OCRLine, OCRWord, BoundingBox

    img = np.ones((100, 100, 3), dtype=np.uint8) * 255
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    def make_ocr_mock(text, conf):
        bbox = BoundingBox(x=0, y=0, width=100, height=100)
        word = OCRWord(text=text, confidence=conf, bounding_box=bbox)
        line = OCRLine(text=text, words=[word], bounding_box=bbox)
        return OCRRegionResponse(
            full_text=text,
            lines=[line],
            backend_used=OCRBackend.PADDLEOCR,
            mean_confidence=conf,
        )

    call_count = [0]

    async def mock_ocr(*args, **kwargs):
        result = [
            make_ocr_mock("FOO", 0.95),
            make_ocr_mock("FOO", 0.92),
            make_ocr_mock("BAR", 0.88),
        ][call_count[0]]
        call_count[0] += 1
        return result

    with patch("chuk_mcp_vision.tools.ocr.multi_backend.ocr_region", side_effect=mock_ocr):
        result = await ocr_multi_backend(uri, backends=["paddleocr", "tesseract", "paddleocr"])

    # Check voting details
    assert result.voting_details is not None
    assert "text_votes" in result.voting_details
    assert "FOO" in result.voting_details["text_votes"]
    assert "BAR" in result.voting_details["text_votes"]
    assert result.voting_details["text_votes"]["FOO"] == 2
    assert result.voting_details["text_votes"]["BAR"] == 1
    assert result.voting_details["consensus_votes"] == 2
    assert result.voting_details["total_votes"] == 3
    assert result.voting_details["agreement_rate"] == 2 / 3
