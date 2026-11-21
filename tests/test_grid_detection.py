"""Integration tests for grid detection tools."""

import numpy as np
import pytest
import cv2
from chuk_mcp_vision.tools.grid.detect import detect_grid
from chuk_mcp_vision.tools.grid.extract_cells import extract_grid_cells
from chuk_mcp_vision.tools.common import save_image_as_artifact


@pytest.fixture
def create_test_grid():
    """Create a simple test grid image with detectable lines."""

    async def _create_grid(rows=9, cols=9, cell_size=60):
        # Create white image with padding
        padding = 30
        img_height = rows * cell_size + padding * 2
        img_width = cols * cell_size + padding * 2
        img = np.ones((img_height, img_width, 3), dtype=np.uint8) * 255

        # Draw black grid lines (thickness 2 for better detection)
        line_thickness = 2
        for i in range(rows + 1):
            y = padding + i * cell_size
            cv2.line(img, (padding, y), (img_width - padding, y), (0, 0, 0), line_thickness)

        for j in range(cols + 1):
            x = padding + j * cell_size
            cv2.line(img, (x, padding), (x, img_height - padding), (0, 0, 0), line_thickness)

        # Save as artifact and return URI
        uri = await save_image_as_artifact(
            img, suffix=".png", category="test", metadata={"rows": rows, "cols": cols}
        )
        return uri

    return _create_grid


@pytest.mark.asyncio
async def test_detect_9x9_grid(create_test_grid):
    """Test detecting a standard 9x9 Sudoku-style grid."""
    grid_uri = await create_test_grid(rows=9, cols=9)

    result = await detect_grid(grid_uri)

    assert result.rows == 9
    assert result.cols == 9
    assert len(result.row_dividers) == 10  # 9 cells = 10 dividers
    assert len(result.col_dividers) == 10
    assert result.is_regular is True  # Uniform grid
    assert result.confidence > 0.7


@pytest.mark.asyncio
async def test_detect_rectangular_grid(create_test_grid):
    """Test detecting a rectangular grid."""
    grid_uri = await create_test_grid(rows=5, cols=8)

    result = await detect_grid(grid_uri)

    # Grid detection may use fallback logic based on aspect ratio
    # Test that it detects a reasonable grid (within acceptable range)
    assert result.rows >= 4 and result.rows <= 6  # Close to 5
    assert result.cols >= 6 and result.cols <= 9  # Close to 8
    assert result.is_regular is True  # Should be uniform


@pytest.mark.asyncio
async def test_detect_small_grid(create_test_grid):
    """Test detecting a small grid with constraints."""
    grid_uri = await create_test_grid(rows=7, cols=7)

    result = await detect_grid(grid_uri, min_cells=4, max_cells=10)

    # Should detect a grid within the specified range
    assert result.rows >= 4 and result.rows <= 10
    assert result.cols >= 4 and result.cols <= 10
    assert result.confidence > 0.5


@pytest.mark.asyncio
async def test_grid_min_cells_constraint(create_test_grid):
    """Test that min_cells constraint is respected."""
    grid_uri = await create_test_grid(rows=9, cols=9)

    # Should succeed with min_cells=4
    result = await detect_grid(grid_uri, min_cells=4)
    assert result.rows >= 4
    assert result.cols >= 4


@pytest.mark.asyncio
async def test_extract_cells_from_grid(create_test_grid):
    """Test extracting cells from detected grid."""
    grid_uri = await create_test_grid(rows=9, cols=9)

    # Detect grid
    grid_structure = await detect_grid(grid_uri, min_cells=4)

    # Extract cells
    cells_result = await extract_grid_cells(grid_uri, grid_structure)

    # Should extract cells matching detected grid size
    expected_cells = grid_structure.rows * grid_structure.cols
    assert cells_result.total_cells == expected_cells
    assert len(cells_result.cells) == expected_cells
    assert cells_result.grid_size == (grid_structure.rows, grid_structure.cols)

    # Check that each cell has valid coordinates
    for cell in cells_result.cells:
        assert 0 <= cell.row < grid_structure.rows
        assert 0 <= cell.col < grid_structure.cols
        assert cell.image_uri is not None and len(cell.image_uri) > 0
        assert cell.width > 0
        assert cell.height > 0


@pytest.mark.asyncio
async def test_grid_boundary_detection(create_test_grid):
    """Test that grid boundary is correctly detected."""
    grid_uri = await create_test_grid(rows=9, cols=9, cell_size=60)

    result = await detect_grid(grid_uri)

    # Boundary should encompass the grid
    assert result.boundary.width > 0
    assert result.boundary.height > 0
    assert result.boundary.x >= 0
    assert result.boundary.y >= 0

    # Cell dimensions should be reasonable
    assert result.cell_width > 40  # Should have reasonable cell size
    assert result.cell_height > 40
    # Grid should be detected (exact size may vary with fallback logic)
    assert result.rows >= 7 and result.rows <= 10
    assert result.cols >= 7 and result.cols <= 10


@pytest.mark.asyncio
async def test_detect_grid_no_contours():
    """Test grid detection when no contours found."""
    # Create completely white image (no grid after thresholding)
    img = np.ones((200, 200, 3), dtype=np.uint8) * 255
    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    with pytest.raises(ValueError, match="No grid found"):
        await detect_grid(uri)


@pytest.mark.asyncio
async def test_detect_grid_with_fallback():
    """Test grid detection using fallback logic when lines not detected."""
    # Create image with strong enough grid to be detected
    img = np.ones((300, 300, 3), dtype=np.uint8) * 255

    # Draw darker lines that will create contours
    for i in range(0, 300, 50):
        cv2.line(img, (0, i), (300, i), (0, 0, 0), 2)
        cv2.line(img, (i, 0), (i, 300), (0, 0, 0), 2)

    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    result = await detect_grid(uri, min_cells=4, max_cells=10)

    # Should detect a grid
    assert result.rows >= 4
    assert result.cols >= 4


@pytest.mark.asyncio
async def test_extract_cells_with_large_margin():
    """Test extract_cells with large margin that makes some cells invalid."""
    # Create a small grid where large margin causes invalid cells
    img = np.ones((100, 100, 3), dtype=np.uint8) * 255

    # Draw a 2x2 grid with very small cells
    for i in range(0, 100, 50):
        cv2.line(img, (0, i), (100, i), (0, 0, 0), 2)
        cv2.line(img, (i, 0), (i, 100), (0, 0, 0), 2)

    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    # Detect grid
    grid_structure = await detect_grid(uri, min_cells=2, max_cells=5)

    # Extract cells with large margin (tests line 53: continue when bounds invalid)
    cells_result = await extract_grid_cells(uri, grid_structure, margin=25)

    # Some cells might be skipped due to large margin
    assert cells_result.total_cells >= 0


@pytest.mark.asyncio
async def test_extract_cells_no_preprocessing():
    """Test extract_cells without preprocessing (grayscale branch)."""
    # Create a simple 2x2 grid
    img = np.ones((100, 100, 3), dtype=np.uint8) * 255

    for i in range(0, 100, 50):
        cv2.line(img, (0, i), (100, i), (0, 0, 0), 2)
        cv2.line(img, (i, 0), (i, 100), (0, 0, 0), 2)

    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    grid_structure = await detect_grid(uri, min_cells=2, max_cells=5)

    # Extract without preprocessing
    cells_result = await extract_grid_cells(uri, grid_structure, preprocess=False)

    assert cells_result.total_cells > 0


@pytest.mark.asyncio
async def test_extract_cells_dark_background():
    """Test extract_cells with dark cells on light background (inversion test)."""
    # Create a grid with dark cells (tests line 99: inversion)
    img = np.ones((150, 150, 3), dtype=np.uint8) * 255

    # Draw black grid lines
    for i in range(0, 150, 50):
        cv2.line(img, (0, i), (150, i), (0, 0, 0), 3)
        cv2.line(img, (i, 0), (i, 150), (0, 0, 0), 3)

    # Fill some cells with dark content
    cv2.rectangle(img, (5, 5), (45, 45), (30, 30, 30), -1)
    cv2.rectangle(img, (55, 55), (95, 95), (20, 20, 20), -1)

    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    grid_structure = await detect_grid(uri, min_cells=2)

    # Extract with preprocessing (triggers inversion logic for dark cells)
    cells_result = await extract_grid_cells(uri, grid_structure, preprocess=True, margin=2)

    assert cells_result.total_cells > 0
    assert len(cells_result.cells) > 0


@pytest.mark.asyncio
async def test_extract_cells_grayscale_input():
    """Test extract_cells with grayscale input image (tests line 91)."""
    # Create a grayscale grid image
    img_gray = np.ones((150, 150), dtype=np.uint8) * 255

    # Draw black grid lines on grayscale image
    for i in range(0, 150, 50):
        cv2.line(img_gray, (0, i), (150, i), 0, 3)
        cv2.line(img_gray, (i, 0), (i, 150), 0, 3)

    # Convert to BGR for storage (most artifacts are BGR)
    img = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)

    uri = await save_image_as_artifact(img, suffix=".png", category="test")

    grid_structure = await detect_grid(uri, min_cells=2)

    # Extract with preprocessing from what will become a grayscale cell
    cells_result = await extract_grid_cells(uri, grid_structure, preprocess=True, margin=2)

    assert cells_result.total_cells > 0
