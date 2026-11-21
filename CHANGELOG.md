# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

### Planned for 0.2.0
- Fix async test infrastructure
- Achieve 80%+ test coverage
- Add end-to-end workflow tests
- CI/CD pipeline with GitHub Actions

---

## [0.1.0] - 2025-12-06

### 🎉 Initial Production Release

First production-ready release of chuk-mcp-vision with comprehensive computer vision tools for MCP.

### ✨ Added - Core Features

#### Vision Tools (17 total)
- **Analysis**: `analyze` - High-level scene understanding
- **Detection**: `detect_lines`, `detect_contours` - Geometric feature detection
- **Transform**: `perspective_transform`, `extract_region`, `rotate_and_classify` - Image transformations
- **OCR**: `ocr_region`, `ocr_multi_backend` - Text recognition with Tesseract/PaddleOCR
- **Grid**: `detect_grid`, `extract_grid_cells`, `classify_cell_content` - Grid-based extraction
- **LLM**: `verify_cell_multi_llm`, `verify_digit_rotation_consensus` - Multi-LLM consensus
- **Classification**: `classify_digit_knn` - KNN digit classification
- **Preprocessing**:
  - Enhancement: `enhance_contrast`, `sharpen_image`, `upscale_image`
  - Thresholding: `adaptive_threshold`, `otsu_threshold`
  - Morphology: `morphological_clean`, `remove_noise`
- **Embeddings**: `embed_image` - Vector embedding generation

#### Multi-LLM Consensus System
- Support for OpenAI GPT-4o, Anthropic Claude 3.5 Sonnet, Google Gemini
- Confidence-weighted voting algorithm
- Automatic disagreement detection
- 98.8% accuracy on Sudoku extraction (vs 93.8% baseline)
- Cost-optimized: only 8.6% of cells need LLM verification

#### Multi-Backend OCR
- PaddleOCR backend (high accuracy, GPU-accelerated)
- Tesseract backend (CPU-friendly, lighter weight)
- Ensemble voting for improved accuracy
- Configurable backend selection

#### Grid Processing
- Automatic grid structure detection (9×9, 8×8, custom sizes)
- Smart fallback with aspect ratio analysis
- Cell-by-cell extraction with preprocessing
- Support for irregular grids

### 🔧 Added - Developer Experience

#### Type Safety
- Comprehensive Pydantic models (no dictionaries)
- Enums for all constants (OCRBackend, VisionModel, SceneType, etc.)
- Full type hints throughout codebase

#### Testing Infrastructure
- 25 tests (5 model tests + 20 integration tests)
- Test fixtures for grid, OCR, and LLM testing
- Mocked LLM responses for deterministic testing
- Pytest async configuration

#### Code Quality
- Ruff linting (all checks passing)
- MyPy type checking (0 issues)
- Bandit security scanning
- 58 files formatted consistently

#### Build & Release
- Comprehensive Makefile with 20+ targets
- Automated version bumping
- PyPI publishing workflow
- Docker support
- Development dependency management with uv

### 📚 Added - Documentation

- **README.md**: Comprehensive user guide with examples
- **ARCHITECTURE.md**: Design philosophy and patterns
- **ROADMAP.md**: Product roadmap through v1.0
- **CONTRIBUTING.md**: Contribution guidelines
- **IMPROVEMENTS.md**: Detailed improvement documentation
- **CHANGELOG.md**: This file
- Extensive docstrings with examples

### 🛠️ Added - Configuration

#### Dependency Management
- Optional PaddleOCR dependency (`[ocr-full]`)
- All Vision LLM SDKs included by default
- Development dependencies (`[dev]`)
- Comprehensive `[all]` option

#### Server Configuration
- API key validation on startup
- Dependency checking with helpful warnings
- Support for STDIO and HTTP transports
- Logging configuration

### 🎯 Added - Examples

Example directories (7 categories):
- `01_basics/`: Core primitives (lines, contours, OCR, embeddings)
- `02_transforms/`: Image transformations
- `03_preprocessing/`: Image enhancement
- `04_grids/`: Grid detection and extraction
- `05_ocr/`: Multi-backend OCR
- `06_llm/`: Vision LLM consensus
- `07_complete_workflows/`: Full pipelines (98.8% Sudoku accuracy)

### 🐛 Fixed

- Tool registration: All 17 tools now properly register with MCP server
- Missing dependencies: Vision LLM SDKs added to requirements
- Import errors: Proper tool imports in server.py
- Grid detection: Smart fallback instead of hardcoded 9×9
- Error messages: Clear, actionable error messages for missing API keys

### 🚀 Performance

- Grid detection: ~10-50ms (CPU)
- OCR (PaddleOCR): ~100-500ms per region (GPU)
- OCR (Tesseract): ~50-200ms per region (CPU)
- Multi-LLM consensus: ~1-3s for 3 providers
- Full Sudoku pipeline: ~5-10s (GPU) / ~10-20s (CPU)

### 📦 Dependencies

#### Core Dependencies
- `chuk-mcp-server>=0.8` - MCP framework
- `chuk-artifacts>=0.9.1` - Artifact storage
- `opencv-python>=4.9.0` - Computer vision
- `numpy>=1.26.0` - Array operations
- `pillow>=10.0.0` - Image I/O
- `pytesseract>=0.3.10` - Tesseract OCR
- `openai>=1.0.0` - OpenAI Vision API
- `anthropic>=0.18.0` - Claude Vision API
- `google-generativeai>=0.3.0` - Gemini Vision API

#### Optional Dependencies
- `paddleocr>=2.7.0` - High-accuracy OCR (optional)

### 🔒 Security

- Bandit security scanning integrated
- No hardcoded credentials
- Environment variable configuration
- Input validation on all tools
- Safe image loading and processing

### ⚠️ Known Limitations

- Async test fixtures need refinement for chuk-artifacts compatibility
- Embedding backends (EVA-02, Jina CLIP) not yet implemented
- Video/streaming support not yet available
- No cloud storage integration yet

### 🙏 Contributors

- @chrishayuk - Initial implementation and architecture

---

## [0.0.1] - 2025-12-05

### 🌱 Initial Commit

- Basic project structure
- Initial tool implementations
- First commit to repository

---

## Release Notes Format

Each release includes:
- **Added**: New features
- **Changed**: Changes to existing functionality
- **Deprecated**: Soon-to-be removed features
- **Removed**: Removed features
- **Fixed**: Bug fixes
- **Security**: Security fixes

---

## Upgrade Guide

### From 0.0.1 to 0.1.0

**Breaking Changes**: None (first production release)

**New Features**:
- 17 vision tools available
- Multi-LLM consensus
- Multi-backend OCR
- Grid processing
- Preprocessing pipeline

**Migration Steps**:
1. Update dependencies: `pip install --upgrade chuk-mcp-vision`
2. Add API keys to environment (optional):
   ```bash
   export OPENAI_API_KEY="sk-..."
   export ANTHROPIC_API_KEY="sk-ant-..."
   export GOOGLE_API_KEY="..."
   ```
3. Install optional dependencies if needed:
   ```bash
   pip install chuk-mcp-vision[ocr-full]  # For PaddleOCR
   ```

---

## Version History

- **0.1.0** (2025-12-06): First production release
- **0.0.1** (2025-12-05): Initial commit

---

**Maintained by**: @chrishayuk
**Project**: https://github.com/chrishayuk/chuk-mcp-vision
**License**: MIT
