import numpy as np
from PIL import Image
from torchvision.transforms import _functional_pil


def adjust_hue_compat(
    img: Image.Image, hue_factor: float
) -> Image.Image:
    if not -0.5 <= hue_factor <= 0.5:
        raise ValueError("Invalid hue factor")

    mode = img.mode

    if mode in {"L", "1", "I", "F"}:
        return img

    h, s, v = img.convert("HSV").split()

    np_h = np.array(h, dtype=np.uint8)
    np_h += np.int32(hue_factor * 255).astype(np.uint8)

    h = Image.fromarray(np_h)

    return Image.merge("HSV", (h, s, v)).convert(mode)


def apply_fix() -> None:
    try:
        _functional_pil.adjust_hue(
            Image.new("RGB", (4, 4)), -0.05
        )
    except OverflowError:
        _functional_pil.adjust_hue = adjust_hue_compat


apply_fix()
