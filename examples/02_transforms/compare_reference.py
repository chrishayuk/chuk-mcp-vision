#!/usr/bin/env python3
"""Example: Image Similarity Comparison - Find most similar reference image.

This example demonstrates the compare_to_reference tool which compares an
image against a set of reference images to find the best match.

Use cases:
- Font matching (find which font a character uses)
- Template matching (find which template matches)
- Outlier detection (find images dissimilar to all references)
- Validating OCR results

Tools used:
- compare_to_reference: Compare images using various similarity metrics
- Grid tools: For extracting cells
"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from chuk_mcp_vision.tools.transform.rotate import compare_to_reference
from chuk_mcp_vision.tools.grid.detect import detect_grid
from chuk_mcp_vision.tools.grid.extract_cells import extract_grid_cells
from chuk_mcp_vision.tools.common import save_image_as_artifact
import cv2
import numpy as np


async def demo_image_comparison():
    """Demonstrate image similarity comparison."""
    print("=" * 70)
    print("Image Similarity Comparison Demo")
    print("=" * 70)
    print()
    print("Compare images using different similarity metrics to find matches,")
    print("detect outliers, or validate against known references.")
    print()

    # Load Sudoku image
    sudoku_path = Path(__file__).parent.parent.parent / "assets" / "sudoku.jpeg"
    if not sudoku_path.exists():
        print(f"❌ Error: {sudoku_path} not found")
        return

    print(f"📸 Image: {sudoku_path.name}")
    print()

    # Extract cells to use as test images
    print("Step 1: Extract Sample Cells")
    print("-" * 70)

    grid = await detect_grid(str(sudoku_path))
    cells_response = await extract_grid_cells(str(sudoku_path), grid, margin=8, preprocess=True)

    print(f"✅ Extracted {cells_response.total_cells} cells")
    print()

    # Step 2: Create reference set (collect all '7' digits)
    print("Step 2: Create Reference Set")
    print("-" * 70)
    print()
    print("We'll create a reference set of digit '7' images by")
    print("extracting multiple instances from the Sudoku grid.")
    print()

    # For demo, let's manually select some cells that we know contain digits
    # In practice, you'd have pre-labeled references
    reference_uris = []
    query_uri = None

    # Use first 3 cells from row 0 as references, 4th as query
    for i, cell_loc in enumerate(cells_response.cells[:5]):
        if i < 3:
            reference_uris.append(cell_loc.image_uri)
            print(
                f"   Reference {i + 1}: [{cell_loc.row},{cell_loc.col}] - {cell_loc.image_uri[:50]}..."
            )
        elif i == 3:
            query_uri = cell_loc.image_uri
            print(f"   Query image: [{cell_loc.row},{cell_loc.col}] - {cell_loc.image_uri[:50]}...")

    print()
    print(f"✅ Created reference set with {len(reference_uris)} images")
    print()

    # Step 3: Compare with different methods
    print("Step 3: Similarity Metrics Comparison")
    print("-" * 70)
    print()

    methods = [
        ("ssim", "Structural Similarity Index (best for images)"),
        ("mse", "Mean Squared Error (pixel-wise difference)"),
        ("histogram", "Histogram Correlation (color/intensity distribution)"),
        ("orb", "ORB Feature Matching (keypoint-based)"),
    ]

    print("Comparing query image against references using different metrics:")
    print()
    print(f"{'Method':<15} {'Best Match':<15} {'Score':<10} {'Avg Similarity':<15} {'Outlier'}")
    print(f"{'-' * 15} {'-' * 15} {'-' * 10} {'-' * 15} {'-' * 10}")

    results_by_method = {}

    for method, description in methods:
        try:
            result = await compare_to_reference(query_uri, reference_uris, method=method)
            results_by_method[method] = result

            best_idx = reference_uris.index(result["best_match"]["reference_uri"]) + 1
            outlier_str = "Yes" if result["is_outlier"] else "No"

            print(
                f"{method:<15} {'Ref ' + str(best_idx):<15} "
                f"{result['best_score']:<10.3f} "
                f"{result['average_similarity']:<15.3f} "
                f"{outlier_str:<10}"
            )
        except Exception as e:
            print(f"{method:<15} ERROR: {str(e)[:40]}")

    print()
    print("📊 Metric Explanations:")
    print()
    for method, description in methods:
        print(f"   {method.upper()}: {description}")
    print()

    # Step 4: Detailed SSIM analysis
    print("Step 4: Detailed SSIM Analysis")
    print("-" * 70)
    print()

    if "ssim" in results_by_method:
        ssim_result = results_by_method["ssim"]

        print("SSIM (Structural Similarity) is the most reliable metric for images.")
        print("It considers luminance, contrast, and structure.")
        print()
        print("Similarity scores for each reference:")
        print()

        for i, sim in enumerate(ssim_result["similarities"]):
            ref_idx = reference_uris.index(sim["reference_uri"]) + 1
            bar_length = int(sim["score"] * 50)
            bar = "█" * bar_length + "░" * (50 - bar_length)
            print(f"   Ref {ref_idx}: {bar} {sim['score']:.3f}")

        print()
        print(
            f"   Best match: Reference {reference_uris.index(ssim_result['best_match']['reference_uri']) + 1}"
        )
        print(f"   Confidence: {ssim_result['confidence']:.1%}")
        print(f"   Average similarity: {ssim_result['average_similarity']:.3f}")
        print(f"   Outlier: {'Yes' if ssim_result['is_outlier'] else 'No'}")
    print()

    # Step 5: Outlier detection
    print("Step 5: Outlier Detection")
    print("-" * 70)
    print()
    print("Outliers are images that are dissimilar to ALL references.")
    print("Use case: Find incorrectly classified digits.")
    print()

    # Create a synthetic outlier (different content)
    print("Creating a synthetic outlier...")
    outlier_img = np.ones((60, 60, 3), dtype=np.uint8) * 255
    cv2.circle(outlier_img, (30, 30), 20, (0, 0, 0), -1)  # Black circle
    outlier_uri = await save_image_as_artifact(outlier_img, suffix=".png", category="test")

    outlier_result = await compare_to_reference(outlier_uri, reference_uris, method="ssim")

    print(f"   Outlier similarity: {outlier_result['average_similarity']:.3f}")
    print(f"   Is outlier: {'Yes' if outlier_result['is_outlier'] else 'No'}")
    print("   (Threshold: avg similarity < 0.5)")
    print()

    # Step 6: Practical use cases
    print("Step 6: Practical Use Cases")
    print("-" * 70)
    print()

    use_cases = [
        (
            "Font Matching",
            [
                "Create references for each font style",
                "Compare unknown character to font references",
                "Find best matching font",
                "Useful for OCR post-processing",
            ],
        ),
        (
            "Template Matching",
            [
                "Store template images of expected patterns",
                "Compare detected objects to templates",
                "Classify based on best template match",
                "Example: Icon recognition, symbol matching",
            ],
        ),
        (
            "Quality Control",
            [
                "Store references of correct items",
                "Compare production items to references",
                "Flag items with low similarity as defects",
                "Automatic defect detection",
            ],
        ),
        (
            "OCR Validation",
            [
                "Store correct examples of each digit",
                "After OCR, compare to reference set",
                "If similarity is low, flag for review",
                "Improve OCR accuracy",
            ],
        ),
        (
            "Anomaly Detection",
            [
                "Use normal samples as references",
                "Compare new samples to normal set",
                "Low similarity = potential anomaly",
                "Works for manufacturing, security, etc.",
            ],
        ),
    ]

    for title, steps in use_cases:
        print(f"📋 {title}:")
        for step in steps:
            print(f"   • {step}")
        print()

    # Step 7: Best practices
    print("Step 7: Best Practices")
    print("-" * 70)
    print()
    print("✨ Choosing the right similarity metric:")
    print()
    print("   SSIM (Recommended):")
    print("     ✅ Best for general image comparison")
    print("     ✅ Considers structure, not just pixels")
    print("     ✅ Robust to minor variations")
    print("     ⚠️  Requires similar image sizes")
    print()
    print("   MSE (Mean Squared Error):")
    print("     ✅ Simple and fast")
    print("     ✅ Good for exact pixel matching")
    print("     ⚠️  Sensitive to noise and shifts")
    print()
    print("   Histogram:")
    print("     ✅ Insensitive to spatial arrangement")
    print("     ✅ Good for color/intensity comparison")
    print("     ⚠️  Ignores structure")
    print()
    print("   ORB (Feature Matching):")
    print("     ✅ Rotation and scale invariant")
    print("     ✅ Good for complex scenes")
    print("     ⚠️  Slower, may fail on simple images")
    print()
    print("🎯 Tips:")
    print("   • Preprocess images consistently (same size, grayscale)")
    print("   • Use multiple references for better accuracy")
    print("   • Combine with confidence thresholds")
    print("   • Use outlier detection to flag uncertain cases")
    print()

    print("=" * 70)
    print("Summary")
    print("=" * 70)
    print()
    print("✅ Image comparison finds most similar reference")
    print("✅ Multiple metrics available for different use cases")
    print("✅ SSIM is recommended for most image comparison tasks")
    print("✅ Outlier detection identifies dissimilar images")
    print("✅ Useful for classification, validation, and quality control")
    print()


if __name__ == "__main__":
    asyncio.run(demo_image_comparison())
