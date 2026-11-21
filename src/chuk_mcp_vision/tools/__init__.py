"""Vision tools organized by category."""

# Analysis tools
from .analyze.tool import analyze

# Detection tools
from .detection.contours import detect_contours
from .detection.lines import detect_lines

# Embedding tools
from .embeddings.tool import embed_image

# Transform tools
from .transform.crop import extract_region
from .transform.perspective import perspective_transform
from .transform.rotate import rotate_and_classify

# OCR tools
from .ocr.tool import ocr_region
from .ocr.multi_backend import ocr_multi_backend

# Grid tools
from .grid.detect import detect_grid
from .grid.extract_cells import extract_grid_cells
from .grid.classify_cell import classify_cell_content

# LLM tools
from .llm.consensus import verify_cell_multi_llm, verify_digit_rotation_consensus

# Classification tools
from .classify.digit_knn import classify_digit_knn

# Preprocessing tools
from .preprocess.enhance import enhance_contrast, sharpen_image, upscale_image
from .preprocess.threshold import adaptive_threshold, otsu_threshold
from .preprocess.morphology import morphological_clean, remove_noise

__all__ = [
    # Analysis
    "analyze",
    # Detection
    "detect_lines",
    "detect_contours",
    # Embeddings
    "embed_image",
    # Transforms
    "perspective_transform",
    "extract_region",
    "rotate_and_classify",
    # OCR
    "ocr_region",
    "ocr_multi_backend",
    # Grid
    "detect_grid",
    "extract_grid_cells",
    "classify_cell_content",
    # LLM
    "verify_cell_multi_llm",
    "verify_digit_rotation_consensus",
    # Classification
    "classify_digit_knn",
    # Preprocessing
    "enhance_contrast",
    "sharpen_image",
    "upscale_image",
    "adaptive_threshold",
    "otsu_threshold",
    "morphological_clean",
    "remove_noise",
]
