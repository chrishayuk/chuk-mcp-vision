# Contributing to chuk-mcp-vision

Thank you for your interest in contributing to chuk-mcp-vision! This guide will help you get started.

---

## 📋 Table of Contents

- [Code of Conduct](#code-of-conduct)
- [Getting Started](#getting-started)
- [Development Setup](#development-setup)
- [Making Changes](#making-changes)
- [Testing](#testing)
- [Code Quality](#code-quality)
- [Submitting Changes](#submitting-changes)
- [Architecture Guidelines](#architecture-guidelines)
- [Adding New Tools](#adding-new-tools)
- [Documentation](#documentation)

---

## 🤝 Code of Conduct

This project follows the [Contributor Covenant Code of Conduct](https://www.contributor-covenant.org/).

**TL;DR**: Be respectful, inclusive, and professional.

---

## 🚀 Getting Started

### Prerequisites

- **Python 3.11+** (3.11 or 3.12 recommended)
- **uv** (recommended) or pip
- **Git**
- **Tesseract OCR** (optional, for OCR tools)

### Quick Start

1. **Fork and clone the repository**:
   ```bash
   git clone https://github.com/YOUR_USERNAME/chuk-mcp-vision.git
   cd chuk-mcp-vision
   ```

2. **Install dependencies**:
   ```bash
   make dev-install
   # Or with uv:
   uv pip install -e ".[dev]"
   ```

3. **Run checks to verify setup**:
   ```bash
   make check
   ```

4. **Start coding!** 🎉

---

## 🛠️ Development Setup

### Recommended Tools

- **IDE**: VS Code with Python extension
- **Formatter**: Ruff (auto-configured)
- **Type Checker**: MyPy
- **Linter**: Ruff
- **Testing**: Pytest

### Environment Variables

Create a `.env` file (ignored by git):

```bash
# Optional: Vision LLM API keys for testing consensus tools
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...
GOOGLE_API_KEY=...
```

### Virtual Environment

We use `uv` for fast dependency management:

```bash
# Create virtual environment
uv venv

# Activate
source .venv/bin/activate  # Linux/macOS
.venv\Scripts\activate     # Windows
```

---

## ✏️ Making Changes

### Workflow

1. **Create a feature branch**:
   ```bash
   git checkout -b feature/your-feature-name
   ```

2. **Make your changes**:
   - Follow the [Architecture Guidelines](#architecture-guidelines)
   - Add tests for new functionality
   - Update documentation

3. **Run quality checks**:
   ```bash
   make check  # Runs lint, typecheck, security, tests
   ```

4. **Commit your changes**:
   ```bash
   git add .
   git commit -m "feat: add awesome new feature"
   ```

### Commit Message Format

We follow [Conventional Commits](https://www.conventionalcommits.org/):

```
<type>(<scope>): <description>

[optional body]

[optional footer]
```

**Types**:
- `feat`: New feature
- `fix`: Bug fix
- `docs`: Documentation changes
- `test`: Adding or updating tests
- `refactor`: Code refactoring
- `perf`: Performance improvements
- `chore`: Build/tooling changes

**Examples**:
```
feat(ocr): add PaddleOCR multi-language support
fix(grid): handle irregular grid spacing
docs(readme): add installation troubleshooting
test(llm): add consensus voting edge cases
```

---

## 🧪 Testing

### Running Tests

```bash
# Run all tests
make test

# Run with coverage
make test-cov

# Run specific test file
pytest tests/test_models.py

# Run specific test
pytest tests/test_models.py::test_line_segment
```

### Writing Tests

**Test file structure**:
```
tests/
├── test_models.py           # Pydantic model tests
├── test_grid_detection.py   # Grid tool tests
├── test_ocr_tools.py        # OCR tool tests
└── test_llm_consensus.py    # LLM consensus tests
```

**Test template**:
```python
"""Tests for my new tool."""

import pytest
from chuk_mcp_vision.tools.my_tool import my_new_tool


def test_my_tool_basic():
    """Test basic functionality."""
    result = my_new_tool(param1="value")

    assert result.field1 == expected_value
    assert result.confidence > 0.8


def test_my_tool_edge_case():
    """Test edge case handling."""
    with pytest.raises(ValueError, match="Invalid input"):
        my_new_tool(param1="invalid")
```

### Test Coverage Goals

- **New code**: >80% coverage
- **Critical paths**: 100% coverage
- **Edge cases**: Well-documented tests

---

## ✅ Code Quality

### Automated Checks

All checks must pass before merging:

```bash
make check  # Runs everything below
```

**Individual checks**:
```bash
make lint       # Ruff linting
make typecheck  # MyPy type checking
make security   # Bandit security scan
make test       # Pytest
make format     # Auto-format code
```

### Manual Code Review Checklist

- [ ] Code follows architecture principles (atomic tools)
- [ ] Pydantic models used (no dictionaries)
- [ ] Proper error handling
- [ ] Docstrings with examples
- [ ] Type hints on all functions
- [ ] Tests added/updated
- [ ] Documentation updated
- [ ] No hardcoded values
- [ ] Enums for constants
- [ ] No breaking changes (or documented)

---

## 📤 Submitting Changes

### Pull Request Process

1. **Update your branch**:
   ```bash
   git fetch origin
   git rebase origin/main
   ```

2. **Push to your fork**:
   ```bash
   git push origin feature/your-feature-name
   ```

3. **Create Pull Request**:
   - Go to GitHub
   - Click "New Pull Request"
   - Fill out the PR template
   - Link related issues

4. **Address review feedback**:
   - Make requested changes
   - Push updates to your branch
   - Respond to comments

### PR Title Format

Follow commit message format:
```
feat(scope): add new awesome feature
```

### PR Checklist

- [ ] Tests pass locally (`make check`)
- [ ] Documentation updated
- [ ] CHANGELOG.md updated (for user-facing changes)
- [ ] No merge conflicts
- [ ] Branch is up-to-date with main
- [ ] PR description explains the change
- [ ] Breaking changes are documented

---

## 🏗️ Architecture Guidelines

### Core Principles

**1. Atomic Tools**: Each tool does ONE thing well
```python
# ❌ Bad: Multi-purpose tool
@tool
async def process_sudoku(image_uri: str) -> SudokuSolution:
    grid = detect_grid(image_uri)
    cells = extract_cells(grid)
    digits = ocr_cells(cells)
    return solve_sudoku(digits)

# ✅ Good: Atomic tools
@tool
async def detect_grid(image_uri: str) -> GridStructure:
    """Detect grid structure only."""
    ...

@tool
async def extract_grid_cells(image_uri: str, grid: GridStructure) -> CellList:
    """Extract cells from detected grid."""
    ...
```

**2. Type Safety**: Use Pydantic models, not dictionaries
```python
# ❌ Bad: Dictionary
def detect_lines(image_uri: str) -> dict:
    return {"lines": [...], "count": 10}

# ✅ Good: Pydantic model
def detect_lines(image_uri: str) -> DetectLinesResponse:
    return DetectLinesResponse(lines=[...], horizontal_lines=5, vertical_lines=5)
```

**3. No Magic Strings**: Use enums
```python
# ❌ Bad: Magic strings
ocr_region(image_uri, backend="paddleocr")

# ✅ Good: Enums
ocr_region(image_uri, backend=OCRBackend.PADDLEOCR)
```

**4. Composable**: Tools should work together
```python
# Grid detection → cell extraction → OCR
grid = await detect_grid(image_uri)
cells = await extract_grid_cells(image_uri, grid)
for cell in cells.cells:
    result = await ocr_region(cell.image_uri)
```

---

## 🔧 Adding New Tools

### Tool Template

1. **Create tool file**:
   ```
   src/chuk_mcp_vision/tools/category/my_tool.py
   ```

2. **Implement tool**:
   ```python
   """Brief description of what this tool does."""

   import cv2
   from chuk_mcp_server import tool
   from ...models import MyToolResponse
   from ..common import load_image_from_artifact, save_image_as_artifact


   @tool
   async def my_new_tool(
       image_uri: str,
       param1: int = 10,
       param2: str = "default"
   ) -> MyToolResponse:
       """One-line description.

       Detailed description of what the tool does,
       when to use it, and how it works.

       Args:
           image_uri: URI to input image
           param1: Description of parameter
           param2: Description of parameter

       Returns:
           MyToolResponse with:
           - field1: Description
           - field2: Description

       Example:
           >>> result = await my_new_tool("artifact://img123")
           >>> print(result.field1)
           "output_value"
       """
       # Load image
       img = await load_image_from_artifact(image_uri)

       # Process
       processed = process_image(img, param1, param2)

       # Save result
       output_uri = await save_image_as_artifact(
           processed,
           suffix=".png",
           category="my_category",
           metadata={"param1": param1}
       )

       return MyToolResponse(
           output_image_uri=output_uri,
           field1="value",
           confidence=0.95
       )
   ```

3. **Add Pydantic model** (in `models.py`):
   ```python
   class MyToolResponse(BaseModel):
       """Response from my_new_tool."""

       output_image_uri: str = Field(..., description="URI of processed image")
       field1: str = Field(..., description="Description")
       confidence: float = Field(..., description="Confidence (0.0-1.0)")
   ```

4. **Export tool** (in `tools/__init__.py`):
   ```python
   from .category.my_tool import my_new_tool

   __all__ = [
       # ... existing tools
       "my_new_tool",
   ]
   ```

5. **Add tests**:
   ```python
   # tests/test_my_tool.py
   import pytest
   from chuk_mcp_vision.tools.category.my_tool import my_new_tool


   async def test_my_new_tool():
       """Test basic functionality."""
       # Create test image
       # Call tool
       # Assert results
       pass
   ```

6. **Update documentation**:
   - Add to README.md tool list
   - Add example to examples/ directory
   - Update ARCHITECTURE.md if new category

---

## 📚 Documentation

### Where to Document

**README.md**: User-facing features, installation, quick start

**ARCHITECTURE.md**: Design decisions, tool categories, patterns

**Docstrings**: Every function, class, module

**examples/**: Working code examples

**ROADMAP.md**: Future plans

**CHANGELOG.md**: User-facing changes

### Documentation Standards

**Docstring format** (Google style):
```python
async def my_function(param1: str, param2: int = 10) -> MyResponse:
    """One-line summary.

    Detailed description of functionality.
    Multiple paragraphs if needed.

    Args:
        param1: Description of param1
        param2: Description of param2 (default: 10)

    Returns:
        MyResponse with:
        - field1: Description
        - field2: Description

    Raises:
        ValueError: When param1 is invalid
        IOError: When image cannot be loaded

    Example:
        >>> result = await my_function("input", param2=20)
        >>> print(result.field1)
        "output"
    """
```

---

## 🐛 Bug Reports

### Before Reporting

1. Check existing issues
2. Update to latest version
3. Verify it's not a configuration issue
4. Try to reproduce with minimal example

### Bug Report Template

```markdown
**Description**
Clear description of the bug.

**To Reproduce**
1. Call tool X with params Y
2. See error

**Expected Behavior**
What should have happened.

**Actual Behavior**
What actually happened.

**Environment**
- OS: macOS 14.1
- Python: 3.11.6
- chuk-mcp-vision: 0.1.0
- Dependencies: (from `pip list`)

**Code Example**
```python
# Minimal reproducible example
```

**Error Message**
```
Full error traceback
```
```

---

## 💡 Feature Requests

### Feature Request Template

```markdown
**Problem Statement**
What problem does this solve?

**Proposed Solution**
How should it work?

**Alternatives Considered**
What other approaches did you consider?

**Use Cases**
Who would use this and how?

**Additional Context**
Any other relevant information.
```

---

## 📞 Getting Help

**Questions?**
- GitHub Discussions: General questions
- GitHub Issues: Bug reports, feature requests
- Discord: Real-time chat (link in README)

**Response Times**:
- Critical bugs: 24-48 hours
- Feature requests: 1-2 weeks
- Questions: Best effort

---

## 🙏 Recognition

Contributors are recognized in:
- README.md Contributors section
- CHANGELOG.md release notes
- GitHub releases

Thank you for contributing! 🎉

---

**Last Updated**: 2025-12-06
**Maintained by**: @chrishayuk
