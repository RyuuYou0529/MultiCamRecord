from functools import lru_cache
import numpy as np


def gray8(image: np.ndarray) -> np.ndarray:
    if image.dtype == np.uint16:
        return (image >> 8).astype(np.uint8)
    return np.ascontiguousarray(image, dtype=np.uint8)


@lru_cache(maxsize=64)
def _mono8_lut_cached(black: int, white: int, gamma_milli: int) -> np.ndarray:
    if (black, white, gamma_milli) == (0, 65535, 1000):
        return (np.arange(65536, dtype=np.uint16) >> 8).astype(np.uint8)
    norm = np.clip((np.arange(65536, dtype=np.float32) - black) / (white - black), 0.0, 1.0)
    if gamma_milli != 1000:
        norm = np.power(norm, gamma_milli / 1000.0)
    return np.rint(norm * 255.0).astype(np.uint8)


def mono8_lut(black: int, white: int, gamma: float = 1.0) -> np.ndarray:
    b = max(0, min(65534, int(black)))
    w = max(b + 1, min(65535, int(white)))
    g_milli = max(100, min(4000, int(round(float(gamma) * 1000.0))))
    return _mono8_lut_cached(b, w, g_milli)


def display_gray8(
    image: np.ndarray,
    black: int = 0,
    white: int = 65535,
    gamma: float = 1.0,
) -> np.ndarray:
    """Map either Mono16 or Mono8 pixels to display uint8 using [black, white] and gamma."""
    if image.dtype == np.uint8:
        return np.ascontiguousarray(image, dtype=np.uint8)
    return mono8_lut(black, white, gamma)[image]


def process_frame(image: np.ndarray, cfg, frame_hook=None) -> np.ndarray:
    """Apply optional post-capture hook and map pixels to the configured saved bit depth."""
    if frame_hook is not None:
        image = frame_hook(image, cfg)
    if cfg.bits == 16:
        return image
    if cfg.bits == 8:
        return mono8_lut(cfg.black, cfg.white, getattr(cfg, "gamma", 1.0))[image]
    raise ValueError("Bit depth must be 8 or 16")


def sample_histogram(image: np.ndarray) -> dict:
    """Compute a fast 256-bin histogram and auto-contrast percentiles from a frame."""
    step = max(1, min(image.shape[0], image.shape[1]) // 256)
    sub = image[::step, ::step]
    max_val = int(np.iinfo(sub.dtype).max)
    counts, _ = np.histogram(sub, bins=256, range=(0, max_val + 1))
    p_low, p_high = np.percentile(sub, (0.5, 99.5))
    low_dn = max(0, min(max_val - 1, int(round(p_low))))
    high_dn = max(low_dn + 1, min(max_val, int(round(p_high))))
    return {
        "counts": counts,
        "max_domain": max_val,
        "min_val": int(sub.min()),
        "max_val": int(sub.max()),
        "auto_black": low_dn if max_val == 65535 else low_dn * 257,
        "auto_white": high_dn if max_val == 65535 else max(low_dn * 257 + 1, high_dn * 257),
    }
