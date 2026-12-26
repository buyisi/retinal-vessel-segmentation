"""Run the trained U-Net on a DRIVE .tif image.

Adapted for DRIVE inputs from DIAGNijmegen/drive-vessels-unet (Apache-2.0).
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from drive_protocol import THRESHOLD, input_tensor, restore, binary, mask
from evaluate_drive import make_model


PROJECT_ROOT = Path(__file__).resolve().parent


def segment_image(image_path, output_path=None, weights_path=None, threshold=THRESHOLD):
    """Segment vessels in one image and return paths plus run information."""
    image_path = Path(image_path)
    if not image_path.is_absolute():
        image_path = PROJECT_ROOT / image_path

    if weights_path is None:
        weights_path = PROJECT_ROOT / "best_metric_model_segmentation2d_dict.pth"
    else:
        weights_path = Path(weights_path)
        if not weights_path.is_absolute():
            weights_path = PROJECT_ROOT / weights_path

    threshold = float(threshold)
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")
    if not weights_path.is_file():
        raise FileNotFoundError(f"Model weights not found: {weights_path}")
    if not 0.0 < threshold < 1.0:
        raise ValueError("threshold must be between 0 and 1")

    if output_path is None:
        output_path = PROJECT_ROOT / "outputs" / f"{image_path.stem}_prediction.png"
    else:
        output_path = Path(output_path)
        if not output_path.is_absolute():
            output_path = PROJECT_ROOT / output_path

    probability_path = output_path.with_name(f"{output_path.stem}_probability.png")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    image = Image.open(image_path).convert("RGB")
    original_size = image.size
    image_tensor = input_tensor(image).unsqueeze(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = make_model(device)
    state = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()

    with torch.inference_mode():
        logits = model(image_tensor.to(device))
        probability = torch.sigmoid(logits)[0, 0].cpu().numpy()

    probability_array = restore(probability, original_size)
    possible_masks = [
        PROJECT_ROOT / "data" / "DRIVE" / "test" / "mask" / f"{image_path.stem}_mask.gif",
        PROJECT_ROOT / "data" / "DRIVE" / "training" / "mask" / f"{image_path.stem}_mask.gif",
    ]
    fov_path = next((path for path in possible_masks if path.is_file()), None)
    if fov_path is not None:
        field_of_view = mask(fov_path)
        if field_of_view.shape != probability_array.shape:
            raise ValueError("FOV size mismatch")
        probability_array = np.where(field_of_view, probability_array, 0)

    prediction_array = binary(probability_array, threshold).astype(np.uint8) * 255
    Image.fromarray(np.uint8(np.clip(probability_array, 0, 1) * 255)).save(probability_path)
    Image.fromarray(prediction_array).save(output_path)
    vessel_percent = float(100 * np.count_nonzero(prediction_array) / (field_of_view.sum() if fov_path else prediction_array.size))

    return {
        "input_image": str(image_path),
        "prediction_path": str(output_path),
        "probability_path": str(probability_path),
        "weights_path": str(weights_path),
        "device": str(device),
        "threshold": threshold,
        "predicted_vessel_pixel_percent": vessel_percent,
        "fov_mask_applied": fov_path is not None,
        "fov_mask_path": str(fov_path) if fov_path is not None else None,
    }


def main():
    parser = argparse.ArgumentParser(description="Predict retinal vessels in a DRIVE TIFF image.")
    parser.add_argument("image", type=Path, help="Path to a DRIVE image, for example 01_test.tif")
    parser.add_argument("--output", type=Path, default=None, help="Path for the binary prediction PNG")
    parser.add_argument("--weights", type=Path, default=None, help="Optional model-weight file")
    parser.add_argument("--threshold", type=float, default=THRESHOLD)
    args = parser.parse_args()

    result = segment_image(
        image_path=args.image,
        output_path=args.output,
        weights_path=args.weights,
        threshold=args.threshold,
    )
    print(f"Device: {result['device']}")
    print(f"Input image: {result['input_image']}")
    print(f"Binary prediction: {result['prediction_path']}")
    print(f"Probability map: {result['probability_path']}")
    print(f"Threshold: {result['threshold']:.2f}")
    print(f"Predicted vessel pixels: {result['predicted_vessel_pixel_percent']:.2f}%")
    if result["fov_mask_applied"]:
        print(f"Applied field-of-view mask: {result['fov_mask_path']}")


if __name__ == "__main__":
    main()