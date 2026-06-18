"""Perceptual hashing for video frames."""

import cv2
import numpy as np
from dataclasses import dataclass, field
from PIL import Image
import imagehash


@dataclass
class FrameHash:
    """Hashes and metadata for a single video frame."""
    frame_idx: int
    timestamp: float
    dhash: imagehash.ImageHash
    phash: imagehash.ImageHash
    hist: np.ndarray = field(repr=False)

    @property
    def dhash_hex(self) -> str:
        return str(self.dhash)

    @property
    def phash_hex(self) -> str:
        return str(self.phash)


def compute_hashes(frame: np.ndarray) -> FrameHash:
    """Compute dHash, pHash, and HSV histogram for a frame.

    Args:
        frame: BGR image array from OpenCV.

    Returns:
        FrameHash with computed hashes and histogram.
    """
    # Convert BGR to RGB for PIL
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(rgb)

    # Resize for consistent hash computation (faster, more stable)
    pil_small = pil_image.resize((256, 256), Image.LANCZOS)

    # dHash: difference hash, 16x16 = 256 bits — catches structural changes
    dhash = imagehash.dhash(pil_small, hash_size=16)

    # pHash: perceptual hash, 8x8 = 64 bits — DCT-based, resists compression noise
    phash = imagehash.phash(pil_small, hash_size=8)

    # HSV histogram: content-aware comparison (8x8x8 bins = 512-dim)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist(
        [hsv], [0, 1, 2], None,
        [8, 8, 8],
        [0, 180, 0, 256, 0, 256],
    )
    hist = cv2.normalize(hist, hist).flatten()

    return FrameHash(
        frame_idx=0,
        timestamp=0.0,
        dhash=dhash,
        phash=phash,
        hist=hist,
    )


def hash_distance(h1: imagehash.ImageHash, h2: imagehash.ImageHash) -> int:
    """Hamming distance between two perceptual hashes."""
    return h1 - h2
