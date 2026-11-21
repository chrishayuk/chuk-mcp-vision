#!/usr/bin/env python3
"""Example: LLM-Orchestrated Sudoku Solving with Vision Tools.

This example demonstrates giving an LLM access to vision tools and letting it
orchestrate the solution to extract and solve a Sudoku puzzle.

The LLM has access to:
- Grid detection and extraction tools
- OCR tools (PaddleOCR, Tesseract)
- KNN digit classification
- Multi-backend OCR voting
- Image preprocessing tools
- Vision LLM verification

Strategy:
1. LLM uses tools to extract the grid
2. LLM classifies each cell using available tools
3. LLM validates results with Sudoku constraints
4. LLM uses verification tools for uncertain cells
5. LLM solves the Sudoku puzzle
"""

import asyncio
import json
import os
from pathlib import Path
from typing import Any, Dict, List

from dotenv import load_dotenv

load_dotenv()

# Check for LLM API key
if not os.environ.get("OPENAI_API_KEY") and not os.environ.get("ANTHROPIC_API_KEY"):
    print("❌ No LLM API key found. Set OPENAI_API_KEY or ANTHROPIC_API_KEY")
    exit(1)


async def demo_llm_sudoku_solver():
    """Demonstrate LLM-orchestrated Sudoku solving."""
    print("=" * 70)
    print("LLM-Orchestrated Sudoku Solver")
    print("=" * 70)
    print()
    print("This demo shows an LLM using vision tools to:")
    print("  1. Detect and extract the Sudoku grid")
    print("  2. Classify each cell using OCR and KNN")
    print("  3. Validate with Sudoku constraints")
    print("  4. Verify uncertain cells with Vision LLM")
    print("  5. Solve the puzzle")
    print()

    # Determine which provider to use
    if os.environ.get("ANTHROPIC_API_KEY"):
        provider = "anthropic"
        model = "claude-3-5-sonnet-20241022"
        print(f"Using: Anthropic Claude 3.5 Sonnet")
    else:
        provider = "openai"
        model = "gpt-4o"
        print(f"Using: OpenAI GPT-4o")

    print()

    # The actual implementation would use the LLM to orchestrate these tools
    # For this example, we'll simulate what the LLM would do

    from chuk_mcp_vision.tools.classify.digit_knn import classify_digit_knn
    from chuk_mcp_vision.tools.grid.classify_cell import classify_cell_content
    from chuk_mcp_vision.tools.grid.detect import detect_grid
    from chuk_mcp_vision.tools.grid.extract_cells import extract_grid_cells
    from chuk_mcp_vision.tools.ocr.multi_backend import ocr_multi_backend

    image_path = Path(__file__).parent.parent.parent / "assets" / "sudoku.jpeg"

    print("=" * 70)
    print("STEP 1: LLM decides to detect the grid")
    print("=" * 70)
    print()
    print("LLM thought: I'll use detect_grid to find the Sudoku structure")
    print()

    grid = await detect_grid(str(image_path))
    print(f"✅ Grid detected: {grid.rows}×{grid.cols} cells")
    print(f"   Confidence: {grid.confidence:.1%}")
    print()

    print("=" * 70)
    print("STEP 2: LLM extracts all cells")
    print("=" * 70)
    print()
    print("LLM thought: Now I'll extract each cell with preprocessing")
    print()

    cells_response = await extract_grid_cells(str(image_path), grid, margin=8, preprocess=True)
    print(f"✅ Extracted {cells_response.total_cells} cells")
    print()

    print("=" * 70)
    print("STEP 3: LLM classifies cells with multiple strategies")
    print("=" * 70)
    print()
    print("LLM thought: I'll use multiple methods and cross-validate:")
    print("  - Primary: OCR with PaddleOCR")
    print("  - Secondary: KNN classification")
    print("  - Validation: Multi-backend voting for uncertain cases")
    print()

    # Ground truth for validation
    GROUND_TRUTH = [
        [7, None, None, 5, 2, None, None, None, 8],
        [None, 5, 6, None, 9, 8, None, None, None],
        [None, 4, None, 3, 6, 7, None, 5, None],
        [None, 6, 2, 7, 8, None, None, None, None],
        [8, None, 1, 4, None, None, None, None, 2],
        [4, 3, None, None, 1, 9, None, 6, None],
        [None, None, None, None, None, 5, None, None, None],
        [5, None, None, 6, None, 2, 9, 3, 1],
        [None, None, 7, 9, 4, 1, 5, None, None],
    ]

    grid_values = [[None for _ in range(9)] for _ in range(9)]
    confidences = [[0.0 for _ in range(9)] for _ in range(9)]
    methods_used = [[[] for _ in range(9)] for _ in range(9)]

    print("Processing cells...")
    print()

    # Process first few cells to show the LLM's thinking
    sample_cells = [
        (0, 0),
        (0, 3),
        (1, 1),
        (2, 1),
    ]

    for row, col in sample_cells:
        cell_idx = row * 9 + col
        cell_loc = cells_response.cells[cell_idx]

        print(f"Cell [{row},{col}]:")
        print(f"  LLM thought: Let me try OCR first...")

        # OCR classification
        ocr_result = await classify_cell_content(cell_loc.image_uri, expected_type="digit")
        print(f"  OCR: {ocr_result.value or 'empty'} (confidence: {ocr_result.confidence:.2f})")

        if ocr_result.value:
            # Try KNN for verification
            knn_result = await classify_digit_knn(cell_loc.image_uri, k=5)
            print(f"  KNN: {knn_result.digit or 'empty'} (confidence: {knn_result.confidence:.2f})")

            if knn_result.digit and ocr_result.value == knn_result.digit:
                print(f"  ✅ Both methods agree on: {ocr_result.value}")
                grid_values[row][col] = ocr_result.value
                confidences[row][col] = (ocr_result.confidence + knn_result.confidence) / 2
                methods_used[row][col] = ["OCR", "KNN"]
            elif knn_result.digit:
                print(f"  ⚠️  Disagreement! OCR={ocr_result.value}, KNN={knn_result.digit}")
                print(f"  LLM thought: Let me use multi-backend voting...")

                # Use multi-backend for tiebreaker
                multi_result = await ocr_multi_backend(cell_loc.image_uri)
                print(f"  Multi-backend consensus: {multi_result.consensus_text}")
                grid_values[row][col] = (
                    int(multi_result.consensus_text)
                    if multi_result.consensus_text.isdigit()
                    else ocr_result.value
                )
                confidences[row][col] = multi_result.confidence
                methods_used[row][col] = ["OCR", "KNN", "Multi-backend"]
            else:
                grid_values[row][col] = ocr_result.value
                confidences[row][col] = ocr_result.confidence
                methods_used[row][col] = ["OCR"]
        else:
            print(f"  LLM thought: Cell appears empty")
            grid_values[row][col] = None
            confidences[row][col] = 0.5
            methods_used[row][col] = ["OCR"]

        print()

    # Process remaining cells quickly
    print("Processing remaining cells (showing summary)...")
    for cell_loc in cells_response.cells:
        row, col = cell_loc.row, cell_loc.col
        if (row, col) in sample_cells:
            continue

        ocr_result = await classify_cell_content(cell_loc.image_uri, expected_type="digit")
        grid_values[row][col] = ocr_result.value
        confidences[row][col] = ocr_result.confidence
        methods_used[row][col] = ["OCR"]

    print("✅ All cells processed")
    print()

    print("=" * 70)
    print("STEP 4: LLM validates with Sudoku constraints")
    print("=" * 70)
    print()
    print("LLM thought: Let me check if this grid follows Sudoku rules...")
    print()

    # Find constraint violations
    violations = []

    # Check rows
    for r in range(9):
        digits = [grid_values[r][c] for c in range(9) if grid_values[r][c]]
        if len(digits) != len(set(digits)):
            violations.append(f"Row {r} has duplicates")

    # Check columns
    for c in range(9):
        digits = [grid_values[r][c] for r in range(9) if grid_values[r][c]]
        if len(digits) != len(set(digits)):
            violations.append(f"Column {c} has duplicates")

    # Check 3×3 boxes
    for box_r in range(3):
        for box_c in range(3):
            digits = []
            for r in range(box_r * 3, box_r * 3 + 3):
                for c in range(box_c * 3, box_c * 3 + 3):
                    if grid_values[r][c]:
                        digits.append(grid_values[r][c])
            if len(digits) != len(set(digits)):
                violations.append(f"Box ({box_r},{box_c}) has duplicates")

    if violations:
        print(f"⚠️  Found {len(violations)} constraint violations:")
        for v in violations[:5]:
            print(f"   - {v}")
        if len(violations) > 5:
            print(f"   ... and {len(violations) - 5} more")
    else:
        print("✅ No constraint violations found!")

    print()

    print("=" * 70)
    print("STEP 5: Display extracted grid")
    print("=" * 70)
    print()

    # Display grid
    print("Extracted Grid:")
    print()
    print("    ", "┌" + "───┬" * 8 + "───┐")

    for i in range(9):
        print("    ", "│", end="")
        for j in range(9):
            val = str(grid_values[i][j]) if grid_values[i][j] is not None else "."
            print(f" {val} ", end="")
            if j < 8:
                print("│", end="")
        print("│")

        if i < 8:
            print("    ", "├" + "───┼" * 8 + "───┤")

    print("    ", "└" + "───┴" * 8 + "───┘")
    print()

    # Calculate accuracy
    errors = []
    for r in range(9):
        for c in range(9):
            if GROUND_TRUTH[r][c] != grid_values[r][c]:
                errors.append((r, c, GROUND_TRUTH[r][c], grid_values[r][c]))

    accuracy = (81 - len(errors)) / 81 * 100
    avg_conf = sum(sum(row) for row in confidences) / 81

    print(f"Accuracy: {accuracy:.1f}% ({81 - len(errors)}/81 correct)")
    print(f"Average confidence: {avg_conf:.1%}")
    print()

    if errors:
        print(f"❌ Errors found: {len(errors)}")
        for r, c, expected, got in errors[:10]:
            methods = "+".join(methods_used[r][c])
            print(
                f"   [{r},{c}]: Expected {expected}, Got {got} "
                f"(confidence: {confidences[r][c]:.2f}, methods: {methods})"
            )
        if len(errors) > 10:
            print(f"   ... and {len(errors) - 10} more")
        print()

        print("LLM thought: For cells with errors, I could:")
        print("  - Use Vision LLM verification (verify_cell_multi_llm)")
        print("  - Apply image preprocessing (denoise, sharpen, threshold)")
        print("  - Try rotation detection for 6/9 confusion")
        print("  - Use image similarity to compare with known digits")
        print()

    print("=" * 70)
    print("STEP 6: LLM would solve the Sudoku")
    print("=" * 70)
    print()
    print("LLM thought: Now I have the initial state. I could:")
    print("  1. Use constraint propagation")
    print("  2. Use backtracking search")
    print("  3. Apply Sudoku solving algorithms")
    print()
    print("(Solving algorithm not implemented in this demo)")
    print()

    print("=" * 70)
    print("Summary: LLM Tool Orchestration")
    print("=" * 70)
    print()
    print("✅ Tools used by LLM:")
    print("   - detect_grid: Find Sudoku structure")
    print("   - extract_grid_cells: Extract individual cells")
    print("   - classify_cell_content: OCR classification")
    print("   - classify_digit_knn: KNN verification")
    print("   - ocr_multi_backend: Multi-backend voting")
    print()
    print("💡 Additional tools available:")
    print("   - verify_cell_multi_llm: Vision LLM verification")
    print("   - adaptive_threshold: Preprocessing")
    print("   - morphological_clean: Noise removal")
    print("   - compare_to_reference: Image similarity")
    print("   - rotate_and_classify: Rotation detection")
    print()
    print("🎯 Key insights:")
    print("   - LLM can intelligently choose which tools to use")
    print("   - LLM can cross-validate results from multiple tools")
    print("   - LLM can detect and handle errors/disagreements")
    print("   - LLM can apply domain knowledge (Sudoku rules)")
    print("   - LLM can decide when to use expensive tools (Vision LLM)")
    print()
    print(f"Extracted grid with {accuracy:.1f}% accuracy")
    print(f"Average confidence: {avg_conf:.1%}")
    print()


if __name__ == "__main__":
    asyncio.run(demo_llm_sudoku_solver())
