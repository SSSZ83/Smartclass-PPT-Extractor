"""Slide extraction via stability detection.

Algorithm:
  1. Read frames continuously.
  2. Keep a buffer of the last N frames.
  3. When buffered ADJACENT frames are all near-identical → slide has "settled" → save.
  4. Enter cooldown after saving.
  5. After cooldown, only resume detection when the frame actually differs
     from the last saved slide (prevents re-capturing the same slide).
  6. Difference detection uses BOTH histogram AND dHash to catch similar-template slides.
"""

from collections import deque
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .hashing import FrameHash, hash_distance


class SettleDetector:
    """Detect stable slides, skipping transitions and avoiding duplicates."""

    def __init__(
        self,
        settle_frames: int = 3,
        settle_similarity: float = 0.85,
        settle_tail_similarity: float = 0.78,
        change_similarity: float = 0.94,
        change_dhash: int = 15,
        cooldown_seconds: float = 1.5,
    ):
        """
        Args:
            settle_frames: Consecutive near-identical frames needed to confirm stable.
            settle_similarity: Adjacent-frame histogram correlation for "stable".
            settle_tail_similarity: First-vs-last frame correlation (catches slow fades).
            change_similarity: Below this histogram corr = frame changed vs last saved slide.
            change_dhash: Above this dHash distance = frame changed vs last saved slide.
            cooldown_seconds: Skip this long after capturing a slide before looking again.
        """
        self.settle_frames = settle_frames
        self.settle_similarity = settle_similarity
        self.settle_tail_similarity = settle_tail_similarity
        self.change_similarity = change_similarity
        self.change_dhash = change_dhash
        self.cooldown_seconds = cooldown_seconds

        self._buffer: deque[Tuple[FrameHash, np.ndarray]] = deque(maxlen=settle_frames)
        self._accepted: List[FrameHash] = []
        self._last_saved_hash: Optional[FrameHash] = None
        self._last_saved_image: Optional[np.ndarray] = None
        self._last_capture_time: float = -999.0

    def feed(self, frame_hash: FrameHash, image: np.ndarray) -> Optional[np.ndarray]:
        """Feed a new frame. Returns captured image or None.

        Detection is suppressed during cooldown and when the frame is still
        the same slide as the last saved one.
        """
        # --- Cooldown check ---
        in_cooldown = (frame_hash.timestamp - self._last_capture_time) < self.cooldown_seconds

        if in_cooldown:
            return None

        # --- Same-slide guard: is this frame different from the last saved slide? ---
        if self._last_saved_hash is not None:
            # Check 1: dHash structural difference
            dhash_dist = hash_distance(frame_hash.dhash, self._last_saved_hash.dhash)

            # Check 2: Histogram correlation (coarse content similarity)
            gray1 = cv2.cvtColor(self._last_saved_image, cv2.COLOR_BGR2GRAY)
            gray2 = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            hist1 = cv2.calcHist([gray1], [0], None, [64], [0, 256])
            hist2 = cv2.calcHist([gray2], [0], None, [64], [0, 256])
            cv2.normalize(hist1, hist1, 0, 1, cv2.NORM_MINMAX)
            cv2.normalize(hist2, hist2, 0, 1, cv2.NORM_MINMAX)
            corr = cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL)

            # AND logic: only skip if BOTH checks say "same slide"
            # Different slides with same template may have similar histogram
            # but different dHash (text/graphics moved). Single-check OR would
            # miss these.
            if dhash_dist <= self.change_dhash and corr >= self.change_similarity:
                return None

        # --- Stability check: buffer N consecutive frames ---
        self._buffer.append((frame_hash, image))

        if len(self._buffer) < self.settle_frames:
            return None

        if not self._is_stable():
            self._buffer.popleft()
            return None

        # Stable and different from last saved → capture
        _, captured_image = self._buffer[-1]
        self._last_capture_time = frame_hash.timestamp
        self._last_saved_image = captured_image.copy()
        self._last_saved_hash = self._buffer[-1][0]
        self._accepted.append(frame_hash)
        self._buffer.clear()
        return captured_image

    def _is_stable(self) -> bool:
        """Check that buffered frames are stable — both locally and end-to-end.

        Adjacent pairs catch fast changes. First-vs-last catches slow fades
        where adjacent frames look similar but the scene is gradually changing.
        """
        n = len(self._buffer)

        # Adjacent pairs (0.4s apart) — strict threshold
        for i in range(n - 1):
            if self._frame_corr(i, i + 1) < self.settle_similarity:
                return False

        # First vs last (1.2s+ apart) — looser threshold, catches slow fades
        if n >= 3 and self._frame_corr(0, n - 1) < self.settle_tail_similarity:
            return False

        return True

    def _frame_corr(self, i: int, j: int) -> float:
        """Compute grayscale histogram correlation between buffer frames i and j."""
        _, img1 = self._buffer[i]
        _, img2 = self._buffer[j]
        gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
        hist1 = cv2.calcHist([gray1], [0], None, [64], [0, 256])
        hist2 = cv2.calcHist([gray2], [0], None, [64], [0, 256])
        cv2.normalize(hist1, hist1, 0, 1, cv2.NORM_MINMAX)
        cv2.normalize(hist2, hist2, 0, 1, cv2.NORM_MINMAX)
        return cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL)

    @property
    def accepted_count(self) -> int:
        return len(self._accepted)

    @property
    def accepted_indices(self) -> List[int]:
        return [fh.frame_idx for fh in self._accepted]
