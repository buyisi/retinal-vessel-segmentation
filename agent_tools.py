"""A small, local tool that lets an LLM request DRIVE vessel segmentation."""

from drive_protocol import THRESHOLD
from pathlib import Path



PROJECT_ROOT = Path(__file__).resolve().parent
DRIVE_IMAGE_DIRS = (
    PROJECT_ROOT / "data" / "DRIVE" / "test" / "images",
    PROJECT_ROOT / "data" / "DRIVE" / "training" / "images",
)

SEGMENT_IMAGE_TOOL = {
    "name": "segment_image",
    "description": (
        "Run the local U-Net vessel-segmentation model on the one DRIVE image "
        "selected by the user when starting the program."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "threshold": {
                "type": "number",
                "description": (
                    "Probability threshold from 0 to 1. Use 0.35 unless the "
                    "user requests a different threshold."
                ),
            },
        },
        "required": ["threshold"],
        "additionalProperties": False,
    },
}


def resolve_drive_image_path(image_path):
    """Accept only existing TIFF files inside this project's DRIVE image folders."""
    path = Path(image_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    path = path.resolve()

    if path.suffix.lower() not in {".tif", ".tiff"}:
        raise ValueError("The selected image must be a .tif or .tiff file.")

    allowed_dirs = [directory.resolve() for directory in DRIVE_IMAGE_DIRS]
    is_allowed = False
    for directory in allowed_dirs:
        try:
            path.relative_to(directory)
            is_allowed = True
            break
        except ValueError:
            continue

    if not is_allowed:
        raise ValueError(
            "For this learning version, choose an image inside "
            "data/DRIVE/test/images or data/DRIVE/training/images."
        )
    if not path.is_file():
        raise FileNotFoundError(f"DRIVE image not found: {path}")
    return path


def execute_tool(tool_name, arguments, image_path):
    """Validate a model-requested tool call and run it on the selected image."""
    if tool_name != SEGMENT_IMAGE_TOOL["name"]:
        raise ValueError(f"Unknown tool: {tool_name}")
    if not isinstance(arguments, dict):
        raise TypeError("Tool arguments must be a JSON object.")

    threshold = arguments.get("threshold", THRESHOLD)
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise TypeError("threshold must be a number.")
    if not 0.0 < float(threshold) < 1.0:
        raise ValueError("threshold must be between 0 and 1.")

    selected_image = resolve_drive_image_path(image_path)
    from predict_drive import segment_image

    return segment_image(image_path=selected_image, threshold=float(threshold))

