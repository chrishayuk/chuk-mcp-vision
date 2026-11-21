#!/usr/bin/env python3
"""Example: KNN Digit Classification - Alternative to OCR for digits.

This example demonstrates the classify_digit_knn tool which uses OpenCV's
K-Nearest Neighbors algorithm to classify digits without OCR.

KNN vs OCR:
- KNN: Trained on digit images (specialized for 0-9)
- OCR: Trained on text documents (general purpose)
- Best practice: Use both and vote for highest accuracy

Tools used:
- classify_digit_knn: Digit classification using KNN
- grid tools: For extracting cells from Sudoku
"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from chuk_mcp_vision.tools.classify.digit_knn import classify_digit_knn
from chuk_mcp_vision.tools.grid.detect import detect_grid
from chuk_mcp_vision.tools.grid.extract_cells import extract_grid_cells


async def demo_knn_classification():
    """Demonstrate KNN digit classification."""
    print("=" * 70)
    print("KNN Digit Classification Demo")
    print("=" * 70)
    print()
    print("This tool uses K-Nearest Neighbors (KNN) for digit recognition.")
    print("KNN is complementary to OCR - use both for best results!")
    print()

    # Load Sudoku image
    sudoku_path = Path(__file__).parent.parent.parent / "assets" / "sudoku.jpeg"
    if not sudoku_path.exists():
        print(f"❌ Error: {sudoku_path} not found")
        return

    print(f"📸 Image: {sudoku_path.name}")
    print()

    # Step 1: Extract a few cells from Sudoku
    print("Step 1: Extract Sample Cells")
    print("-" * 70)

    grid = await detect_grid(str(sudoku_path))
    cells_response = await extract_grid_cells(str(sudoku_path), grid, margin=8, preprocess=True)

    print(f"✅ Extracted {cells_response.total_cells} cells from {grid.rows}×{grid.cols} grid")
    print()

    # Step 2: Classify digits using KNN
    print("Step 2: Classify Digits with KNN")
    print("-" * 70)
    print()

    # Test on first row
    print("Classifying first row of Sudoku:")
    print()

    results = []
    for cell_loc in cells_response.cells[:9]:  # First row
        result = await classify_digit_knn(cell_loc.image_uri, k=5)
        results.append(result)

        status = "✓" if not result.is_empty else "·"
        digit_str = str(result.digit) if result.digit else "empty"

        print(
            f"   [{cell_loc.row},{cell_loc.col}]: {status} {digit_str:>5} "
            f"(conf={result.confidence:.2f}, method={result.method})"
        )

        # Show neighbor voting for first digit found
        if result.digit and len(results) == 1:
            print(f"      Neighbor votes: {result.neighbors_votes}")
            print(f"      Distances: {[f'{d:.2f}' for d in result.distances[:3]]}...")

    print()

    # Step 3: Explanation
    print("Step 3: How KNN Works")
    print("-" * 70)
    print()
    print("🔍 K-Nearest Neighbors Algorithm:")
    print("   1. Resize digit image to standard size (20×20)")
    print("   2. Convert to binary (black/white)")
    print("   3. Flatten to feature vector (400 dimensions)")
    print("   4. Find K nearest training samples")
    print("   5. Vote: most common label among neighbors")
    print("   6. Confidence: proportion of neighbors agreeing")
    print()

    print("📊 When to use KNN vs OCR:")
    print()
    print("   Use KNN when:")
    print("     • Working with printed digits (not text)")
    print("     • Digit style is consistent (like Sudoku)")
    print("     • You have training data for that font/style")
    print("     • Speed is important (KNN is very fast)")
    print()
    print("   Use OCR when:")
    print("     • Mixed text and numbers")
    print("     • Handwritten content")
    print("     • Multiple languages")
    print("     • Unknown/variable fonts")
    print()
    print("   Best practice:")
    print("     ✨ Use BOTH and vote for highest accuracy!")
    print("     ✨ If they disagree, use confidence scores")
    print("     ✨ For critical data, use multi-backend consensus")
    print()

    # Step 4: Compare with different K values
    print("Step 4: Effect of K Parameter")
    print("-" * 70)
    print()

    # Pick a cell with a digit
    sample_cell = None
    for cell_loc in cells_response.cells:
        test_result = await classify_digit_knn(cell_loc.image_uri, k=1)
        if test_result.digit:
            sample_cell = cell_loc
            break

    if sample_cell:
        print(f"Testing cell [{sample_cell.row},{sample_cell.col}] with different K values:")
        print()
        print(f"   {'K':<5} {'Digit':<8} {'Confidence':<12} {'Neighbor Votes'}")
        print(f"   {'-' * 5} {'-' * 8} {'-' * 12} {'-' * 20}")

        for k in [1, 3, 5, 7]:
            result = await classify_digit_knn(sample_cell.image_uri, k=k)
            votes_str = str(result.neighbors_votes) if result.neighbors_votes else "N/A"
            print(f"   {k:<5} {result.digit or 'None':<8} {result.confidence:<12.2f} {votes_str}")

        print()
        print("   💡 Tip: Higher K = more stable but may miss details")
        print("           Lower K = more sensitive to local patterns")
        print("           K=5 is usually a good default")
    print()

    print("=" * 70)
    print("Summary")
    print("=" * 70)
    print()
    print("✅ KNN is a fast, simple classification algorithm")
    print("✅ Works great for consistent digit styles (Sudoku, meters, etc.)")
    print("✅ Complementary to OCR - use both for best accuracy")
    print("✅ Easy to customize by training on your specific fonts")
    print()
    print("🔧 Customization:")
    print("   - Train on MNIST for general digits")
    print("   - Train on Sudoku-specific fonts")
    print("   - Train on your app's specific digit style")
    print()


if __name__ == "__main__":
    asyncio.run(demo_knn_classification())
