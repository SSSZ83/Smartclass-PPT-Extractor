"""End-to-end slide extraction pipeline.

Orchestrates: reader → hashing → settle detection → output.
"""

import os
import time
from typing import List, Tuple

import numpy as np
from tqdm import tqdm

from .reader import VideoReader, Frame
from .hashing import compute_hashes, FrameHash
from .deduplicator import SettleDetector
from ..config import ExtractionConfig


class ExtractionPipeline:
    """Orchestrates the full frame extraction pipeline."""

    def __init__(self, config: ExtractionConfig = None):
        self.config = config or ExtractionConfig()
        self._slides: List[Tuple[int, np.ndarray]] = []  # (frame_idx, image)

    def run(self, video_path: str) -> List[Tuple[int, np.ndarray]]:
        """Run the extraction pipeline on a video.

        Reads frames at the configured sample rate, feeds them into the
        SettleDetector, and collects slides once they become stable.

        Args:
            video_path: Path to the video file.

        Returns:
            List of (frame_index, image_array) for each extracted unique slide.
        """
        reader = VideoReader(
            video_path=video_path,
            sample_rate=self.config.sample_rate,
            skip_start_seconds=self.config.skip_start_seconds,
            resize_width=self.config.resize_width,
        )

        video_info = reader.info
        estimated_frames = max(1, int(
            video_info["duration_seconds"] / self.config.sample_rate
        ))

        detector = SettleDetector(
            settle_frames=self.config.settle_frames,
            settle_similarity=self.config.settle_similarity,
            settle_tail_similarity=self.config.settle_tail_similarity,
            change_similarity=self.config.change_similarity,
            change_dhash=self.config.change_dhash,
            cooldown_seconds=self.config.cooldown_seconds,
        )

        self._slides = []

        with tqdm(
            total=estimated_frames,
            desc="Processing frames",
            unit="frames",
            ncols=100,
        ) as pbar:
            for frame in reader.frames():
                # Compute hashes
                fh = compute_hashes(frame.image)
                fh.frame_idx = frame.index
                fh.timestamp = frame.timestamp

                # Feed to settle detector
                captured = detector.feed(fh, frame.image)
                if captured is not None:
                    self._slides.append((frame.index, captured))

                pbar.update(1)
                pbar.set_postfix({"slides": detector.accepted_count})

        return self._slides

    def summary(self) -> dict:
        """Return a summary of the last extraction run."""
        if not self._slides:
            return {"error": "No extraction run yet"}

        indices = [s[0] for s in self._slides]
        gaps = [indices[i] - indices[i - 1] for i in range(1, len(indices))]

        return {
            "total_slides": len(self._slides),
            "frame_indices": indices,
            "mean_gap_frames": float(np.mean(gaps)) if gaps else 0,
            "min_gap_frames": int(np.min(gaps)) if gaps else 0,
            "max_gap_frames": int(np.max(gaps)) if gaps else 0,
        }
