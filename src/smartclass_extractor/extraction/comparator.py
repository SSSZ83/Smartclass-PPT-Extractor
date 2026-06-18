"""Frame comparison functions using histograms and hash distances."""

import cv2
import numpy as np
from imagehash import ImageHash


def histogram_similarity(frame1: np.ndarray, frame2: np.ndarray, bins: int = 32) -> float:
    """Compare two frames using HSV multi-channel histogram correlation.

    Args:
        frame1: BGR image array.
        frame2: BGR image array.
        bins: Number of histogram bins per channel.

    Returns:
        Correlation score: 1.0 = identical, 0.0 = completely different.
    """
    hsv1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2HSV)
    hsv2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2HSV)

    scores = []
    for ch in [0, 1, 2]:  # H, S, V
        h1 = cv2.calcHist([hsv1], [ch], None, [bins], [0, 256])
        h2 = cv2.calcHist([hsv2], [ch], None, [bins], [0, 256])
        cv2.normalize(h1, h1, 0, 1, cv2.NORM_MINMAX)
        cv2.normalize(h2, h2, 0, 1, cv2.NORM_MINMAX)
        scores.append(cv2.compareHist(h1, h2, cv2.HISTCMP_CORREL))

    return float(np.mean(scores))


def hash_hamming_distance(h1: ImageHash, h2: ImageHash) -> int:
    """Hamming distance between two ImageHash objects."""
    return h1 - h2


def is_frame_different(
    dhash1: ImageHash, dhash2: ImageHash,
    phash1: ImageHash, phash2: ImageHash,
    dhash_threshold: int = 12,
    phash_threshold: int = 8,
) -> bool:
    """Check if two frames are significantly different.

    Uses OR logic: either hash signaling "different" is enough.
    This avoids missing slide transitions.

    Args:
        dhash1, dhash2: Difference hashes.
        phash1, phash2: Perceptual hashes.
        dhash_threshold: Hamming distance threshold for dHash.
        phash_threshold: Hamming distance threshold for pHash.

    Returns:
        True if frames are considered different (likely a new slide).
    """
    d_dist = hash_hamming_distance(dhash1, dhash2)
    p_dist = hash_hamming_distance(phash1, phash2)
    return d_dist > dhash_threshold or p_dist > phash_threshold
