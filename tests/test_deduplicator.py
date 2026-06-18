"""Tests for the sliding window deduplicator."""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
import cv2
from smartclass_extractor.extraction.hashing import compute_hashes, FrameHash
from smartclass_extractor.extraction.deduplicator import SlidingWindowDeduplicator


def _make_frame_hash(image: np.ndarray, frame_idx: int = 0, timestamp: float = 0.0) -> FrameHash:
    """Helper to create a FrameHash from a numpy image."""
    fh = compute_hashes(image)
    fh.frame_idx = frame_idx
    fh.timestamp = timestamp
    return fh


def make_test_image(width=640, height=480) -> np.ndarray:
    """Create a test image (solid gray)."""
    return np.full((height, width, 3), 128, dtype=np.uint8)


def make_text_image(seed: int, width=640, height=480) -> np.ndarray:
    """Create a synthetic 'slide' image with varying content."""
    img = np.full((height, width, 3), 255, dtype=np.uint8)  # White background
    # Add some rectangles based on seed
    rng = np.random.RandomState(seed)
    for _ in range(15):
        x1 = rng.randint(0, width // 2)
        y1 = rng.randint(0, height // 2)
        x2 = x1 + rng.randint(50, 300)
        y2 = y1 + rng.randint(20, 150)
        color = tuple(rng.randint(0, 200, 3).tolist())
        cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)
    # Also add some line-like shapes to simulate text
    for _ in range(20):
        x1 = rng.randint(0, width - 100)
        y1 = rng.randint(0, height - 10)
        x2 = x1 + rng.randint(30, 150)
        cv2.line(img, (x1, y1), (x2, y1 + rng.randint(0, 5)),
                 (0, 0, 0), 2)
    return img


class TestSlidingWindowDeduplicator:
    """Tests for SlidingWindowDeduplicator."""

    def test_first_frame_always_accepted(self):
        """The very first frame must always be kept."""
        dedup = SlidingWindowDeduplicator(window_size=5)
        img = make_test_image()
        fh = _make_frame_hash(img, frame_idx=0, timestamp=0.0)

        assert dedup.should_keep(fh) is True
        assert dedup.accepted_count == 1

    def test_identical_frames_rejected(self):
        """Identical frames should be rejected."""
        dedup = SlidingWindowDeduplicator(
            window_size=5,
            dhash_threshold=8,
            phash_threshold=5,
            hist_threshold=0.95,
        )

        img1 = make_text_image(seed=42)
        img2 = make_text_image(seed=42)  # Same content

        fh1 = _make_frame_hash(img1, frame_idx=0, timestamp=0.0)
        fh2 = _make_frame_hash(img2, frame_idx=30, timestamp=3.0)  # After min_gap

        assert dedup.should_keep(fh1) is True
        # Identical frames => should be rejected
        assert dedup.should_keep(fh2) is False

    def test_different_frames_accepted(self):
        """Visibly different frames should be accepted."""
        dedup = SlidingWindowDeduplicator(
            window_size=5,
            dhash_threshold=10,
            phash_threshold=6,
            hist_threshold=0.85,
            min_gap_seconds=1.0,
        )

        img1 = make_text_image(seed=1)
        img2 = make_text_image(seed=999)  # Very different content

        fh1 = _make_frame_hash(img1, frame_idx=0, timestamp=0.0)
        fh2 = _make_frame_hash(img2, frame_idx=30, timestamp=3.0)

        assert dedup.should_keep(fh1) is True
        assert dedup.should_keep(fh2) is True
        assert dedup.accepted_count == 2

    def test_min_gap_enforced(self):
        """Frames within min_gap_seconds should be rejected regardless of content."""
        dedup = SlidingWindowDeduplicator(
            min_gap_seconds=2.0,
        )

        img1 = make_text_image(seed=1)
        img2 = make_text_image(seed=999)  # Very different but too close

        fh1 = _make_frame_hash(img1, frame_idx=0, timestamp=0.0)
        fh2 = _make_frame_hash(img2, frame_idx=1, timestamp=0.5)  # Within 2s gap

        assert dedup.should_keep(fh1) is True
        assert dedup.should_keep(fh2) is False  # Too close in time


class TestFrameHashing:
    """Tests for hash computation."""

    def test_compute_hashes_returns_valid_data(self):
        """Hash computation should return valid FrameHash."""
        img = make_text_image(seed=42)
        fh = compute_hashes(img)

        assert fh.dhash is not None
        assert fh.phash is not None
        assert fh.hist is not None
        assert len(fh.hist) == 512  # 8*8*8 = 512

    def test_identical_images_have_zero_hash_distance(self):
        """Identical images should have zero hash distance."""
        img1 = make_text_image(seed=42)
        img2 = make_text_image(seed=42)

        fh1 = compute_hashes(img1)
        fh2 = compute_hashes(img2)

        assert (fh1.dhash - fh2.dhash) == 0
        assert (fh1.phash - fh2.phash) == 0

    def test_different_images_have_nonzero_hash_distance(self):
        """Different images should have non-zero hash distance."""
        img1 = make_text_image(seed=1)
        img2 = make_text_image(seed=999)

        fh1 = compute_hashes(img1)
        fh2 = compute_hashes(img2)

        d_dist = fh1.dhash - fh2.dhash
        p_dist = fh1.phash - fh2.phash

        # At least one should indicate difference
        assert d_dist > 0 or p_dist > 0
