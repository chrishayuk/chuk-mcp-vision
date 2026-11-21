# Testing Plan to Achieve 90%+ Coverage

**Current Status**: 46% overall coverage, 19 tests passing
**Target**: 90%+ coverage per file, all tests passing
**Progress**: 🟢 Grid tests complete, 🟡 Other tools need coverage

---

## ✅ Completed (90%+ Coverage)

### Grid Detection & Extraction
- ✅ `grid/detect.py` - **90%** coverage
- ✅ `grid/extract_cells.py` - **93%** coverage
- ✅ 6 integration tests covering full grid workflow

### Models & Consensus Logic
- ✅ `models.py` - **100%** coverage (12 files skipped due to complete coverage)
- ✅ LLM consensus voting logic - tested with mock data

---

## 🔴 Priority 1: Critical Infrastructure (0-28% → 90%)

### 1. server.py (0% → 90%)
**File**: `tests/test_server.py` (CREATE NEW)

```python
"""Tests for server initialization and configuration."""

import pytest
from unittest.mock import patch, MagicMock
from chuk_mcp_vision.server import _check_optional_dependencies, main


def test_check_dependencies_all_available():
    """Test dependency checking when all are available."""
    with patch('chuk_mcp_vision.server.os.getenv') as mock_env:
        mock_env.side_effect = lambda key: "fake-key" if "API_KEY" in key else None
        with patch('pytesseract.get_tesseract_version'):
            with patch('paddleocr.PaddleOCR'):
                # Should log success messages
                _check_optional_dependencies()


def test_check_dependencies_missing_llm_keys():
    """Test when Vision LLM keys are missing."""
    with patch('chuk_mcp_vision.server.os.getenv', return_value=None):
        # Should log warnings but not crash
        _check_optional_dependencies()


def test_main_stdio_mode():
    """Test main function in STDIO mode."""
    with patch('chuk_mcp_vision.server.run') as mock_run:
        with patch('sys.argv', ['chuk-mcp-vision']):
            main()
            mock_run.assert_called_once_with(transport="stdio")


def test_main_http_mode():
    """Test main function in HTTP mode."""
    with patch('chuk_mcp_vision.server.run') as mock_run:
        with patch('sys.argv', ['chuk-mcp-vision', 'http']):
            main()
            mock_run.assert_called_once_with(transport="http")
```

**Lines to cover**: 44 total, need to test import, logging, run() calls

---

### 2. common.py (75% → 90%)
**File**: `tests/test_common.py` (CREATE NEW)

```python
"""Tests for common utilities."""

import pytest
import numpy as np
import cv2
from chuk_mcp_vision.tools.common import (
    load_image_from_artifact,
    save_image_as_artifact,
)


@pytest.mark.asyncio
async def test_save_and_load_image():
    """Test saving and loading images."""
    # Create test image
    img = np.ones((100, 100, 3), dtype=np.uint8) * 128

    # Save
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    # Load
    loaded = await load_image_from_artifact(uri)

    assert loaded.shape == img.shape
    assert np.array_equal(loaded, img)


@pytest.mark.asyncio
async def test_save_with_metadata():
    """Test saving image with metadata."""
    img = np.ones((50, 50), dtype=np.uint8) * 255
    metadata = {"test_key": "test_value"}

    uri = await save_image_as_artifact(
        img,
        suffix=".png",
        category="test",
        metadata=metadata
    )

    assert uri is not None
    assert len(uri) > 0
```

**Missing lines**: 31, 86, 89-102, 124 (error handling, edge cases)

---

## 🟡 Priority 2: Core Tools (18-28% → 90%)

### 3. Detection Tools
**File**: `tests/test_detection_tools.py` (CREATE NEW)

```python
"""Tests for detection tools (lines, contours)."""

import pytest
import numpy as np
import cv2
from chuk_mcp_vision.tools.detection.lines import detect_lines
from chuk_mcp_vision.tools.detection.contours import detect_contours
from chuk_mcp_vision.tools.common import save_image_as_artifact


@pytest.mark.asyncio
async def test_detect_lines():
    """Test line detection."""
    # Create image with lines
    img = np.ones((200, 200, 3), dtype=np.uint8) * 255
    cv2.line(img, (0, 100), (200, 100), (0, 0, 0), 2)  # Horizontal
    cv2.line(img, (100, 0), (100, 200), (0, 0, 0), 2)  # Vertical

    uri = await save_image_as_artifact(img, suffix=".png", category="test")
    result = await detect_lines(uri, min_line_length=50, threshold=100)

    assert result.horizontal_lines >= 1
    assert result.vertical_lines >= 1
    assert len(result.lines) >= 2


@pytest.mark.asyncio
async def test_detect_contours():
    """Test contour detection."""
    # Create image with rectangle
    img = np.ones((200, 200, 3), dtype=np.uint8) * 255
    cv2.rectangle(img, (50, 50), (150, 150), (0, 0, 0), 2)

    uri = await save_image_as_artifact(img, suffix=".png", category="test")
    result = await detect_contours(uri, threshold=127, min_area=100)

    assert result.total_contours >= 1
    assert len(result.contours) >= 1
    assert result.contours[0].area > 100
```

**Target**: lines.py (28% → 90%), contours.py (26% → 90%)

---

### 4. Transform Tools
**File**: `tests/test_transform_tools.py` (CREATE NEW)

```python
"""Tests for transform tools."""

import pytest
import numpy as np
from chuk_mcp_vision.tools.transform.crop import extract_region
from chuk_mcp_vision.tools.transform.perspective import perspective_transform
from chuk_mcp_vision.tools.transform.rotate import rotate_and_classify
from chuk_mcp_vision.tools.common import save_image_as_artifact


@pytest.mark.asyncio
async def test_extract_region():
    """Test region extraction (crop)."""
    img = np.ones((200, 200, 3), dtype=np.uint8) * 255
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await extract_region(uri, x=50, y=50, width=100, height=100)

    assert result.output_width == 100
    assert result.output_height == 100
    assert result.region.x == 50
    assert result.region.y == 50


@pytest.mark.asyncio
async def test_perspective_transform():
    """Test perspective transformation."""
    img = np.ones((200, 200, 3), dtype=np.uint8) * 255
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    # Define corners (skewed rectangle)
    result = await perspective_transform(
        uri,
        x1=10, y1=10,
        x2=190, y2=20,
        x3=180, y3=180,
        x4=20, y4=190,
        width=200,
        height=200
    )

    assert result.output_width == 200
    assert result.output_height == 200
    assert result.output_image_uri is not None
```

**Target**: crop.py (28% → 90%), perspective.py (50% → 90%), rotate.py (10% → 90%)

---

### 5. Preprocessing Tools
**File**: `tests/test_preprocess_tools.py` (CREATE NEW)

```python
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
from chuk_mcp_vision.tools.common import save_image_as_artifact


@pytest.mark.asyncio
async def test_enhance_contrast():
    """Test contrast enhancement."""
    img = np.ones((100, 100), dtype=np.uint8) * 128
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await enhance_contrast(uri, method="clahe")

    assert result.operation == "enhance_contrast_clahe"
    assert result.improvement_estimate > 0


@pytest.mark.asyncio
async def test_adaptive_threshold():
    """Test adaptive thresholding."""
    img = np.random.randint(0, 255, (100, 100), dtype=np.uint8)
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await adaptive_threshold(uri, block_size=11, c_constant=2)

    assert result.operation == "adaptive_threshold"
    assert result.output_image_uri is not None


@pytest.mark.asyncio
async def test_morphological_clean():
    """Test morphological operations."""
    img = np.ones((100, 100), dtype=np.uint8) * 255
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await morphological_clean(uri, operation="open", kernel_size=3)

    assert result.operation == "morphology_open"
    assert result.parameters["kernel_size"] == 3
```

**Target**: enhance.py (19% → 90%), threshold.py (25% → 90%), morphology.py (19% → 90%)

---

### 6. Embeddings Tool
**File**: Update `tests/test_embeddings.py` (CREATE NEW)

```python
"""Tests for embedding tools."""

import pytest
from chuk_mcp_vision.tools.embeddings.tool import embed_image
from chuk_mcp_vision.models import EmbeddingBackend
from chuk_mcp_vision.tools.common import save_image_as_artifact
import numpy as np


@pytest.mark.asyncio
async def test_embed_image_eva02():
    """Test EVA-02 embedding (placeholder)."""
    img = np.ones((100, 100, 3), dtype=np.uint8) * 128
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await embed_image(uri, backend=EmbeddingBackend.EVA02)

    assert result.dimension == 1024
    assert len(result.embedding) == 1024
    assert result.backend_used == EmbeddingBackend.EVA02


@pytest.mark.asyncio
async def test_embed_image_jina_clip():
    """Test Jina CLIP embedding (placeholder)."""
    img = np.ones((100, 100, 3), dtype=np.uint8) * 128
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await embed_image(uri, backend=EmbeddingBackend.JINA_CLIP)

    assert result.dimension == 768
    assert len(result.embedding) == 768
    assert result.backend_used == EmbeddingBackend.JINA_CLIP
```

**Target**: embeddings/tool.py (40% → 90%)

---

## 🟢 Priority 3: Advanced Tools (Optional for MVP)

### 7. Analyze Tool (14% → 90%)
- Test scene type detection
- Test structure parsing
- Test content hints
- Test suggested tools

### 8. Classify Tool (26% → 90%)
- Test digit KNN classification
- Test empty cell detection
- Test confidence scoring

### 9. OCR Tools (18-21% → 90%)
- Requires Tesseract configuration
- Test single backend OCR
- Test multi-backend voting
- Test empty image handling

---

## 📊 Coverage Targets

| File | Current | Target | Priority |
|------|---------|--------|----------|
| server.py | 0% | 90% | P1 |
| common.py | 75% | 90% | P1 |
| detection/lines.py | 28% | 90% | P2 |
| detection/contours.py | 26% | 90% | P2 |
| transform/crop.py | 28% | 90% | P2 |
| transform/perspective.py | 50% | 90% | P2 |
| transform/rotate.py | 10% | 90% | P2 |
| preprocess/enhance.py | 19% | 90% | P2 |
| preprocess/threshold.py | 25% | 90% | P2 |
| preprocess/morphology.py | 19% | 90% | P2 |
| embeddings/tool.py | 40% | 90% | P2 |
| analyze/tool.py | 14% | 90% | P3 |
| classify/digit_knn.py | 26% | 90% | P3 |
| ocr/tool.py | 18% | 90% | P3 |
| ocr/multi_backend.py | 21% | 90% | P3 |

---

## 🚀 Implementation Steps

1. **Create test files** (Priority 1-2)
   ```bash
   touch tests/test_server.py
   touch tests/test_common.py
   touch tests/test_detection_tools.py
   touch tests/test_transform_tools.py
   touch tests/test_preprocess_tools.py
   touch tests/test_embeddings.py
   ```

2. **Run tests iteratively**
   ```bash
   make test-cov
   # Check coverage report
   open htmlcov/index.html
   ```

3. **Focus on missing lines**
   - Check HTML coverage report for exact missing lines
   - Add tests to cover error cases, edge cases
   - Test all parameters and code branches

4. **Iterate until 90%+**
   - Run `make test-cov` after each batch of tests
   - Check which lines are still missing
   - Add targeted tests for those lines

---

## 📝 Test Writing Tips

### Pattern for async tool tests:
```python
@pytest.mark.asyncio
async def test_tool_name():
    # 1. Create test data
    img = create_test_image()

    # 2. Save as artifact
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    # 3. Call tool
    result = await tool_function(uri, param1=value1)

    # 4. Assert results
    assert result.field1 == expected_value
    assert result.confidence > 0.5
```

### Pattern for error handling tests:
```python
@pytest.mark.asyncio
async def test_tool_invalid_input():
    with pytest.raises(ValueError, match="error message"):
        await tool_function("invalid://uri")
```

### Pattern for parameter variations:
```python
@pytest.mark.parametrize("param,expected", [
    ("value1", result1),
    ("value2", result2),
])
@pytest.mark.asyncio
async def test_tool_parameters(param, expected):
    result = await tool_function(uri, parameter=param)
    assert result.field == expected
```

---

## ✅ Success Criteria

- [ ] All tests pass (no failures)
- [ ] Overall coverage >90%
- [ ] Each tool file >90% coverage
- [ ] No critical missing edge cases
- [ ] HTML coverage report shows green for all files

**Target**: 100+ tests, 90%+ coverage
**Current**: 19 tests, 46% coverage
**Gap**: ~80 more tests needed

---

**Last Updated**: 2025-12-06
**Status**: 🟡 In Progress - Grid tests complete, others pending
