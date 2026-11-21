#!/usr/bin/env python3
"""Example: Morphological Operations - Noise removal and shape enhancement.

This example demonstrates morphological operations which use structuring
elements to clean and enhance binary images.

Morphological operations are essential for:
- Removing noise (salt & pepper)
- Filling small holes
- Separating touching objects
- Enhancing edges

Tools used:
- morphological_clean: Apply morphological operations
"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from chuk_mcp_vision.tools.preprocess.morphology import morphological_clean
from chuk_mcp_vision.tools.preprocess.threshold import adaptive_threshold


async def demo_morphological_operations():
    """Demonstrate morphological operations for image cleaning."""
    print("=" * 70)
    print("Morphological Operations Demo")
    print("=" * 70)
    print()
    print("Morphological operations use structuring elements (kernels) to")
    print("modify image shapes - perfect for cleaning binary images!")
    print()

    # Load image
    image_path = Path(__file__).parent.parent.parent / "assets" / "sudoku.jpeg"
    if not image_path.exists():
        print(f"❌ Error: {image_path} not found")
        return

    print(f"📸 Image: {image_path.name}")
    print()

    # Step 1: Create binary image for demonstration
    print("Step 1: Create Binary Image")
    print("-" * 70)

    # Apply adaptive threshold to get binary image
    binary_result = await adaptive_threshold(
        str(image_path), method="gaussian", block_size=11, c_constant=2
    )

    print("✅ Created binary image using adaptive thresholding")
    print(f"   URI: {binary_result.output_image_uri}")
    print()

    # Step 2: Demonstrate each morphological operation
    print("Step 2: Morphological Operations")
    print("-" * 70)
    print()

    operations = [
        ("erode", "Shrink foreground (remove small white noise)"),
        ("dilate", "Expand foreground (fill small black holes)"),
        ("open", "Erosion then dilation (remove white noise)"),
        ("close", "Dilation then erosion (fill black holes)"),
        ("gradient", "Morphological edge detection"),
    ]

    results = {}

    for operation, description in operations:
        print(f"🔧 {operation.upper()}: {description}")

        result = await morphological_clean(
            binary_result.output_image_uri, operation=operation, kernel_size=3, iterations=1
        )

        results[operation] = result

        print(f"   ✅ Applied {operation}")
        print(f"      Estimated improvement: {result.improvement_estimate:.2f}")
        print(f"      Operation: {result.operation}")
        print(f"      URI: {result.output_image_uri}")
        print()

    # Step 3: Compare different kernel sizes
    print("Step 3: Effect of Kernel Size")
    print("-" * 70)
    print()
    print("Kernel size controls how aggressive the operation is:")
    print()

    print(f"{'Kernel':<10} {'Operation':<10} {'Description':<40}")
    print(f"{'-' * 10} {'-' * 10} {'-' * 40}")

    for kernel_size in [3, 5, 7]:
        result = await morphological_clean(
            binary_result.output_image_uri, operation="open", kernel_size=kernel_size, iterations=1
        )

        description = f"Removes noise up to {kernel_size}×{kernel_size} pixels"
        print(f"{kernel_size:<10} {'open':<10} {description:<40}")

    print()
    print("   💡 Larger kernel = more aggressive cleaning")
    print("      Small (3×3): Gentle, preserves detail")
    print("      Medium (5×5): Balanced")
    print("      Large (7×7): Strong cleaning, may lose detail")
    print()

    # Step 4: Demonstrate iterations
    print("Step 4: Effect of Iterations")
    print("-" * 70)
    print()
    print("Iterations control how many times the operation is applied:")
    print()

    print(f"{'Iterations':<12} {'Effect':<50}")
    print(f"{'-' * 12} {'-' * 50}")

    for iterations in [1, 2, 3]:
        result = await morphological_clean(
            binary_result.output_image_uri, operation="open", kernel_size=3, iterations=iterations
        )

        effect = f"Applied {iterations}× (progressively stronger)"
        print(f"{iterations:<12} {effect:<50}")

    print()
    print("   💡 More iterations = stronger effect")
    print("      Use 1 for subtle cleaning")
    print("      Use 2-3 for stronger noise removal")
    print("      Too many = over-processing")
    print()

    # Step 5: Practical use cases
    print("Step 5: Practical Use Cases")
    print("-" * 70)
    print()

    use_cases = [
        (
            "OPEN (erode→dilate)",
            [
                "Remove salt noise (white specks)",
                "Clean up after thresholding",
                "Separate thin connections",
                "Example: Clean Sudoku grid lines",
            ],
        ),
        (
            "CLOSE (dilate→erode)",
            [
                "Remove pepper noise (black specks)",
                "Fill small holes in digits",
                "Connect broken characters",
                "Example: Fix broken digit strokes",
            ],
        ),
        (
            "ERODE",
            [
                "Shrink foreground objects",
                "Remove thin lines",
                "Separate touching objects",
                "Example: Separate merged digits",
            ],
        ),
        (
            "DILATE",
            [
                "Expand foreground objects",
                "Thicken lines",
                "Fill small gaps",
                "Example: Make faint text bolder",
            ],
        ),
        (
            "GRADIENT",
            [
                "Extract object boundaries",
                "Edge detection",
                "Find contours",
                "Example: Detect grid cell edges",
            ],
        ),
    ]

    for operation, uses in use_cases:
        print(f"📋 {operation}:")
        for use in uses:
            print(f"   • {use}")
        print()

    # Step 6: Best practices
    print("Step 6: Best Practices")
    print("-" * 70)
    print()
    print("✨ General Guidelines:")
    print()
    print("   1. Always work with binary images (threshold first)")
    print("   2. Start with small kernels (3×3)")
    print("   3. Use 1 iteration initially, increase if needed")
    print("   4. OPEN for removing white noise")
    print("   5. CLOSE for filling black holes")
    print("   6. Test on sample images before processing batch")
    print()
    print("🎯 Common Sequences:")
    print()
    print("   For noisy scanned documents:")
    print("      1. Adaptive threshold → binary")
    print("      2. OPEN (3×3, 1 iteration) → remove noise")
    print("      3. CLOSE (3×3, 1 iteration) → fill holes")
    print()
    print("   For low-quality images:")
    print("      1. Denoise (Gaussian blur)")
    print("      2. Adaptive threshold")
    print("      3. OPEN (5×5, 2 iterations)")
    print()
    print("   For OCR preprocessing:")
    print("      1. Threshold to binary")
    print("      2. OPEN to remove noise")
    print("      3. DILATE slightly to thicken text")
    print()

    print("=" * 70)
    print("Summary")
    print("=" * 70)
    print()
    print("✅ Morphological operations are powerful for binary image cleaning")
    print("✅ Each operation has specific use cases")
    print("✅ Kernel size and iterations control strength")
    print("✅ Usually applied after thresholding")
    print()
    print("🔗 Combine with other preprocessing:")
    print("   threshold → morphology → OCR/classification")
    print()


if __name__ == "__main__":
    asyncio.run(demo_morphological_operations())
