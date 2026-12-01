from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

cv2.setNumThreads(0)
RGBImage = np.ndarray

@dataclass(frozen=True)
class FOVDetection:
    box: tuple[int, int, int, int]
    ok: bool
    reason: str
    width_ratio: float
    height_ratio: float
    fill_ratio: float
    coverage_ratio: float
    components: int

class RetinaCropResizePad:

    def __init__(
        self,
        size: int = 384,
        threshold: int = 8,
        margin: float = 0.02,
        min_component_fraction: float = 0.01,
        min_width_ratio: float = 0.50,
        min_height_ratio: float = 0.60,
        min_fill_ratio: float = 0.60,
        min_coverage_ratio: float = 0.35,
        min_aspect_ratio: float = 0.90,
    ) -> None:
        if size <= 0:
            raise ValueError("size must be positive")
        if not 0 <= threshold <= 255:
            raise ValueError("threshold must be in [0,255]")
        if not 0 <= margin < 0.5:
            raise ValueError("margin must be in [0,0.5)")
        if not 0 < min_aspect_ratio <= 1:
            raise ValueError("min_aspect_ratio must be in (0,1]")
        self.size = size
        self.threshold = threshold
        self.margin = margin
        self.min_component_fraction = min_component_fraction
        self.min_width_ratio = min_width_ratio
        self.min_height_ratio = min_height_ratio
        self.min_fill_ratio = min_fill_ratio
        self.min_coverage_ratio = min_coverage_ratio
        self.min_aspect_ratio = min_aspect_ratio

    @staticmethod
    def _failed(
        full_box: tuple[int, int, int, int],
        reason: str,
        *,
        width_ratio: float = 0.0,
        height_ratio: float = 0.0,
        fill_ratio: float = 0.0,
        coverage_ratio: float = 0.0,
        components: int = 0,
    ) -> FOVDetection:
        return FOVDetection(
            box=full_box,
            ok=False,
            reason=reason,
            width_ratio=width_ratio,
            height_ratio=height_ratio,
            fill_ratio=fill_ratio,
            coverage_ratio=coverage_ratio,
            components=components,
        )

    def detect(self, pixels: np.ndarray) -> FOVDetection:

        if pixels.ndim != 3 or pixels.shape[2] != 3:
            raise ValueError("Expected H x W x 3 RGB image")

        height, width = pixels.shape[:2]
        full_box = (0, 0, width, height)

        mask = (pixels.max(axis=2) > self.threshold).astype(np.uint8)
        kernel = np.ones((5, 5), dtype=np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(
            mask, connectivity=8
        )
        if num_labels <= 1:
            return self._failed(full_box, "empty_mask")

        minimum_pixels = max(1, int(np.ceil(height * width * self.min_component_fraction)))
        significant = stats[1:][stats[1:, cv2.CC_STAT_AREA] >= minimum_pixels]
        if len(significant) == 0:
            return self._failed(full_box, "no_significant_components")

        x0 = int(significant[:, cv2.CC_STAT_LEFT].min())
        y0 = int(significant[:, cv2.CC_STAT_TOP].min())
        x1 = int((significant[:, cv2.CC_STAT_LEFT] + significant[:, cv2.CC_STAT_WIDTH]).max())
        y1 = int((significant[:, cv2.CC_STAT_TOP] + significant[:, cv2.CC_STAT_HEIGHT]).max())

        box_width, box_height = x1 - x0, y1 - y0
        area = int(significant[:, cv2.CC_STAT_AREA].sum())
        width_ratio = box_width / width
        height_ratio = box_height / height
        fill_ratio = area / (box_width * box_height)
        coverage_ratio = area / (width * height)
        components = len(significant)

        reason = "ok"
        if width_ratio < self.min_width_ratio:
            reason = "box_too_narrow"
        elif height_ratio < self.min_height_ratio:
            reason = "box_too_short"
        elif fill_ratio < self.min_fill_ratio:
            reason = "fragmented_or_sparse_fov"
        elif coverage_ratio < self.min_coverage_ratio:
            reason = "low_fov_coverage"
        elif box_width / box_height < self.min_aspect_ratio:

            reason = "box_truncated"

        return FOVDetection(
            box=(x0, y0, x1, y1),
            ok=(reason == "ok"),
            reason=reason,
            width_ratio=width_ratio,
            height_ratio=height_ratio,
            fill_ratio=fill_ratio,
            coverage_ratio=coverage_ratio,
            components=components,
        )

    def __call__(self, image: Image.Image, *, detection: FOVDetection | None = None) -> Image.Image:
        image = image.convert("RGB")
        if detection is None:
            detection = self.detect(np.asarray(image))

        if detection.ok:
            x0, y0, x1, y1 = detection.box
            pad = round(max(x1 - x0, y1 - y0) * self.margin)
            x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
            x1, y1 = min(image.width, x1 + pad), min(image.height, y1 + pad)
            image = image.crop((x0, y0, x1, y1))

        scale = self.size / max(image.size)
        new_size = (
            max(1, min(self.size, round(image.width * scale))),
            max(1, min(self.size, round(image.height * scale))),
        )
        image = image.resize(new_size, Image.Resampling.LANCZOS)

        canvas = Image.new("RGB", (self.size, self.size), (0, 0, 0))
        offset = (
            (self.size - image.width) // 2,
            (self.size - image.height) // 2,
        )
        canvas.paste(image, offset)
        return canvas

def visible_fov_mask(rgb: RGBImage, threshold: int = 8) -> np.ndarray:

    gray_max = rgb.max(axis=2)
    binary = np.uint8(gray_max > threshold)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )
    if n_labels <= 1:
        return np.ones(rgb.shape[:2], dtype=bool)

    largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    selected = np.uint8(labels == largest_label)
    contours, _ = cv2.findContours(
        selected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    filled = np.zeros(rgb.shape[:2], dtype=np.uint8)
    cv2.drawContours(filled, contours, -1, 1, thickness=cv2.FILLED)
    filled = cv2.dilate(filled, kernel, iterations=1)
    return filled.astype(bool)

def green_channel(rgb: RGBImage) -> np.ndarray:

    return rgb[..., 1].copy()

def gaussian_denoise(
    rgb: RGBImage,
    mask: np.ndarray,
    sigma: float = 1.0,
) -> RGBImage:

    blurred = cv2.GaussianBlur(rgb, (0, 0), sigmaX=sigma, sigmaY=sigma)
    return np.where(mask[..., None], blurred, rgb).astype(np.uint8)

def clahe_luminance(
    rgb: RGBImage,
    mask: np.ndarray,
    clip_limit: float = 2.0,
    tiles: tuple[int, int] = (8, 8),
) -> RGBImage:

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lightness = lab[..., 0]
    if not np.any(mask):
        return rgb.copy()
    fill_l = int(np.median(lightness[mask]))
    prepared = lightness.copy()
    prepared[~mask] = fill_l

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tiles)
    enhanced_l = clahe.apply(prepared)
    lab[..., 0] = np.where(mask, enhanced_l, lightness)
    result = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    result[~mask] = rgb[~mask]
    return result

def sobel_green(rgb: RGBImage, mask: np.ndarray) -> np.ndarray:

    green = rgb[..., 1].astype(np.float32)
    dx = cv2.Sobel(green, cv2.CV_32F, 1, 0, ksize=3)
    dy = cv2.Sobel(green, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(dx, dy)
    reference = magnitude[mask]
    p99 = float(np.percentile(reference, 99)) if reference.size else 0.0
    if p99 <= 0:
        return np.zeros_like(rgb[..., 1])
    output = np.uint8(np.clip(magnitude / p99 * 255.0, 0, 255))
    output[~mask] = 0
    return output

def gamma_luminance(
    rgb: RGBImage, mask: np.ndarray, gamma: float = 0.7
) -> RGBImage:

    if gamma <= 0:
        raise ValueError("Gamma must be positive")
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lut = np.uint8(
        np.clip(255.0 * (np.arange(256, dtype=np.float64) / 255.0) ** gamma,
                0, 255)
    )
    lightness = lab[..., 0]
    lab[..., 0] = np.where(mask, cv2.LUT(lightness, lut), lightness)
    output = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    output[~mask] = rgb[~mask]
    return output

def gaussian_background_subtraction(
    rgb: RGBImage,
    mask: np.ndarray,
    sigma: float = 10.0,
    gain: float = 4.0,
) -> RGBImage:

    if not np.any(mask):
        return rgb.copy()
    original = rgb.astype(np.float32)
    work = original.copy()
    fill_rgb = np.median(work[mask], axis=0)
    work[~mask] = fill_rgb
    background = cv2.GaussianBlur(
        work, (0, 0), sigmaX=sigma, sigmaY=sigma
    )
    corrected = np.clip(gain * (work - background) + 128.0, 0, 255)
    output = corrected.astype(np.uint8)
    output[~mask] = rgb[~mask]
    return output

def percentile_luminance_stretch(
    rgb: RGBImage, mask: np.ndarray, low: float = 2.0, high: float = 98.0
) -> RGBImage:

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lightness = lab[..., 0]
    tissue = lightness[mask]
    if tissue.size == 0:
        return rgb.copy()
    lower, upper = np.percentile(tissue, [low, high])
    if upper - lower < 1:
        return rgb.copy()
    stretched = np.clip(
        (lightness.astype(np.float32) - lower) * 255.0 / (upper - lower),
        0,
        255,
    ).astype(np.uint8)
    lab[..., 0] = np.where(mask, stretched, lightness)
    output = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    output[~mask] = rgb[~mask]
    return output

ENHANCEMENT_PARAMS = {
    "none": {},
    "clahe": {"clip_limit": 2.0, "tiles": [8, 8]},
    "gaussian": {"sigma": 1.0},
    "ben_graham": {"sigma": 10.0, "gain": 4.0},
    "gamma": {"gamma": 0.7},
    "stretch": {"low": 2.0, "high": 98.0},
}

def enhancement_config(mode: str) -> dict:
    if mode not in ENHANCEMENT_PARAMS:
        raise ValueError(f"Metoda necunoscuta: {mode}")
    return {"mode": mode, **ENHANCEMENT_PARAMS[mode]}

class RetinaEnhancement:
    def __init__(self, config: dict, threshold: int = 8) -> None:
        self.mode = config.get("mode", "none")
        if self.mode not in ENHANCEMENT_PARAMS:
            raise ValueError(f"Metoda necunoscuta: {self.mode}")
        self.params = {k: v for k, v in config.items() if k != "mode"}
        self.threshold = threshold

    def __call__(self, image: Image.Image) -> Image.Image:
        if self.mode == "none":
            return image
        rgb = np.asarray(image.convert("RGB"))
        mask = visible_fov_mask(rgb, threshold=self.threshold)
        methods = {
            "clahe": clahe_luminance,
            "gaussian": gaussian_denoise,
            "ben_graham": gaussian_background_subtraction,
            "gamma": gamma_luminance,
            "stretch": percentile_luminance_stretch,
        }
        params = self.params.copy()
        if "tiles" in params:
            params["tiles"] = tuple(params["tiles"])
        pixels = methods[self.mode](rgb, mask, **params)
        return Image.fromarray(pixels)
