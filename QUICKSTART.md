# Quick Start Guide - chuk-mcp-vision

Get up and running with chuk-mcp-vision in 5 minutes! 🚀

---

## Installation

### Option 1: Standard Installation (Recommended)

```bash
pip install chuk-mcp-vision
```

This includes:
- ✅ All core vision tools
- ✅ Tesseract OCR support
- ✅ OpenCV primitives
- ✅ Vision LLM integrations
- ❌ PaddleOCR (optional, install separately)

### Option 2: Full Installation (with PaddleOCR)

```bash
pip install chuk-mcp-vision[ocr-full]
```

This includes everything above PLUS:
- ✅ PaddleOCR (high-accuracy OCR)
- ⚠️ ~500MB additional download

### Option 3: Development Installation

```bash
git clone https://github.com/chrishayuk/chuk-mcp-vision.git
cd chuk-mcp-vision
make dev-install
```

---

## Configuration

### 1. Install Tesseract (Optional but Recommended)

**macOS**:
```bash
brew install tesseract
```

**Ubuntu/Debian**:
```bash
sudo apt-get install tesseract-ocr
```

**Windows**:
Download from: https://github.com/tesseract-ocr/tesseract

### 2. Set Up API Keys (Optional - for LLM features)

Create a `.env` file or set environment variables:

```bash
# Optional: For multi-LLM consensus tools
export OPENAI_API_KEY="sk-..."
export ANTHROPIC_API_KEY="sk-ant-..."
export GOOGLE_API_KEY="..."
```

---

## Usage

### With Claude Desktop

Add to `~/Library/Application Support/Claude/claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "vision": {
      "command": "uv",
      "args": ["run", "chuk-mcp-vision"]
    }
  }
}
```

Restart Claude Desktop, and all vision tools will be available!

### As a Standalone Server

```bash
# STDIO mode (for MCP clients)
chuk-mcp-vision

# HTTP mode (for web integration)
chuk-mcp-vision http
```

### Programmatically (Python)

```python
from chuk_mcp_vision.tools.ocr import ocr_region
from chuk_mcp_vision.tools.grid import detect_grid, extract_grid_cells
from chuk_mcp_vision.models import OCRBackend

# Simple OCR
result = await ocr_region("path/to/image.png", backend=OCRBackend.TESSERACT)
print(result.full_text)

# Grid detection
grid = await detect_grid("path/to/sudoku.png")
print(f"Found {grid.rows}×{grid.cols} grid")

# Extract cells from grid
cells = await extract_grid_cells("path/to/sudoku.png", grid)
print(f"Extracted {cells.total_cells} cells")
```

---

## Common Use Cases

### 1. Extract Text from Image

```python
from chuk_mcp_vision.tools.ocr import ocr_region
from chuk_mcp_vision.models import OCRBackend

# Using Tesseract (CPU-friendly)
result = await ocr_region("document.png", backend=OCRBackend.TESSERACT)
print(result.full_text)

# Using PaddleOCR (higher accuracy)
result = await ocr_region("document.png", backend=OCRBackend.PADDLEOCR)
print(result.full_text)
```

### 2. Process a Sudoku Puzzle

```python
from chuk_mcp_vision.tools.grid import detect_grid, extract_grid_cells, classify_cell_content

# Detect 9×9 grid
grid = await detect_grid("sudoku.png")

# Extract all cells
cells = await extract_grid_cells("sudoku.png", grid, preprocess=True)

# Classify each cell
for cell in cells.cells:
    content = await classify_cell_content(cell.image_uri, expected_type="digit")
    print(f"Cell [{cell.row},{cell.col}]: {content.value}")
```

### 3. Multi-LLM Consensus (High Accuracy)

```python
from chuk_mcp_vision.tools.llm.consensus import verify_cell_multi_llm
from chuk_mcp_vision.models import VisionLLMProvider

# Get consensus from 3 Vision LLMs
result = await verify_cell_multi_llm(
    cell_image_uri,
    providers=[
        VisionLLMProvider.OPENAI,
        VisionLLMProvider.ANTHROPIC,
        VisionLLMProvider.GOOGLE
    ],
    expected_type="digit"
)

print(f"Consensus: {result['consensus_value']}")
print(f"Confidence: {result['consensus_confidence']}")
```

### 4. Preprocess Image Before OCR

```python
from chuk_mcp_vision.tools.preprocess import enhance_contrast, adaptive_threshold
from chuk_mcp_vision.tools.ocr import ocr_region

# Enhance contrast
enhanced = await enhance_contrast("document.png", method="clahe")

# Apply adaptive thresholding
thresholded = await adaptive_threshold(enhanced.output_image_uri)

# Run OCR on processed image
result = await ocr_region(thresholded.output_image_uri)
print(result.full_text)
```

### 5. Detect and Extract Grid from Table

```python
from chuk_mcp_vision.tools.grid import detect_grid, extract_grid_cells

# Detect table grid (works for any rectangular grid)
grid = await detect_grid("table.png", min_cells=2, max_cells=20)
print(f"Detected {grid.rows}×{grid.cols} table")

# Extract all cells
cells = await extract_grid_cells("table.png", grid)

# Process each cell
for cell in cells.cells:
    # Run OCR or other analysis on cell.image_uri
    pass
```

---

## Available Tools (17 Total)

### Analysis
- `analyze` - High-level scene understanding

### Detection
- `detect_lines` - Find straight lines (grids, tables)
- `detect_contours` - Find shapes and boundaries

### Transforms
- `perspective_transform` - Correct skew/perspective
- `extract_region` - Crop region of interest
- `rotate_and_classify` - Test multiple orientations

### OCR
- `ocr_region` - Single-backend OCR
- `ocr_multi_backend` - Multi-backend voting

### Grid Processing
- `detect_grid` - Find grid structure
- `extract_grid_cells` - Extract all cells
- `classify_cell_content` - Classify cell content

### LLM Consensus
- `verify_cell_multi_llm` - Multi-LLM voting
- `verify_digit_rotation_consensus` - Rotation + LLM consensus

### Classification
- `classify_digit_knn` - KNN digit classification

### Preprocessing
- `enhance_contrast` - CLAHE, histogram equalization
- `sharpen_image` - Unsharp masking
- `upscale_image` - Bicubic, Lanczos upscaling
- `adaptive_threshold` - Adaptive binarization
- `otsu_threshold` - Automatic threshold
- `morphological_clean` - Morphological operations
- `remove_noise` - Bilateral, Gaussian, NLM denoising

### Embeddings
- `embed_image` - Vector embeddings (coming soon)

---

## Troubleshooting

### "Tesseract not found"

**Solution**: Install Tesseract OCR for your platform (see Configuration section)

### "OPENAI_API_KEY not found"

**Solution**: Either:
1. Set environment variable: `export OPENAI_API_KEY="sk-..."`
2. Don't use LLM consensus tools (use OCR tools instead)

### "No module named 'paddleocr'"

**Solution**: Install with: `pip install chuk-mcp-vision[ocr-full]`

### "Grid detection fails"

**Possible causes**:
- Image has low contrast → Use `enhance_contrast` first
- Grid lines are thick → Adjust `min_line_length` parameter
- Non-uniform grid → Use `min_cells` and `max_cells` parameters

### "OCR accuracy is poor"

**Solutions**:
1. Preprocess image:
   ```python
   enhanced = await enhance_contrast(image_uri, method="clahe")
   thresholded = await adaptive_threshold(enhanced.output_image_uri)
   result = await ocr_region(thresholded.output_image_uri)
   ```

2. Try PaddleOCR (higher accuracy):
   ```python
   result = await ocr_region(image_uri, backend=OCRBackend.PADDLEOCR)
   ```

3. Use multi-LLM consensus (highest accuracy):
   ```python
   result = await verify_cell_multi_llm(image_uri, expected_type="digit")
   ```

---

## Examples

Check the `examples/` directory for full working examples:

```bash
# Basic examples
python examples/01_basics/detect_lines.py
python examples/01_basics/ocr_basic.py

# Grid processing
python examples/04_grids/full_pipeline.py

# Multi-LLM consensus
python examples/06_llm/multi_llm_consensus.py

# Complete Sudoku workflow (98.8% accuracy)
python examples/07_complete_workflows/sudoku_extraction.py
```

---

## Performance Tips

### For Speed
- Use Tesseract OCR (faster, CPU-friendly)
- Skip preprocessing if image is already clean
- Use smaller images (resize before processing)
- Process cells in parallel

### For Accuracy
- Use PaddleOCR with GPU
- Preprocess images (enhance, threshold, denoise)
- Use multi-LLM consensus for critical extractions
- Test multiple preprocessing pipelines

### For Cost Optimization
- Only use LLM consensus for low-confidence OCR results
- Use cheaper models (GPT-4o-mini) where possible
- Batch API requests
- Cache results

---

## Next Steps

1. **Read the docs**: Check out README.md for detailed documentation
2. **Run examples**: Try the examples in `examples/` directory
3. **Build workflows**: Compose tools into custom pipelines
4. **Contribute**: See CONTRIBUTING.md to add your own tools
5. **Get help**: Open a GitHub issue or discussion

---

## Support

- **Documentation**: README.md, ARCHITECTURE.md
- **Issues**: https://github.com/chrishayuk/chuk-mcp-vision/issues
- **Discussions**: https://github.com/chrishayuk/chuk-mcp-vision/discussions
- **Examples**: `examples/` directory

---

**Happy vision processing! 👁️✨**

---

**Last Updated**: 2025-12-06
**Version**: 0.1.0
