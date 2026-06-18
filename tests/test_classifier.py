"""Tests for the VideoClassifier."""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
import cv2
import tempfile
import os
from smartclass_extractor.extraction.classifier import VideoClassifier


def _create_test_video(
    path: str,
    duration_seconds: int = 10,
    fps: int = 10,
    is_ppt: bool = True,
) -> str:
    """Create a synthetic test video for classification.

    Args:
        path: Output path.
        duration_seconds: Duration in seconds.
        fps: Frames per second.
        is_ppt: If True, simulate PPT-like content (static white with text-like shapes).
                If False, simulate camera-like content (more varied colors, motion).

    Returns:
        Path to the created video.
    """
    width, height = 640, 480
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(path, fourcc, fps, (width, height))

    total_frames = duration_seconds * fps

    for i in range(total_frames):
        if is_ppt:
            # PPT-like: white background with dense text/diagram content
            frame = np.full((height, width, 3), 255, dtype=np.uint8)

            # Title bar
            cv2.rectangle(frame, (20, 20), (620, 60), (200, 220, 255), -1)
            cv2.rectangle(frame, (20, 20), (620, 60), (0, 0, 0), 2)

            # Multiple text lines to create edge density
            rng = np.random.RandomState(42)
            for line in range(15):
                y = 80 + line * 25
                x1 = 30
                x2 = 30 + rng.randint(200, 500)
                cv2.line(frame, (x1, y), (x2, y), (0, 0, 0), 2)

            # Bullet points (small rectangles)
            for bullet in range(8):
                y = 100 + bullet * 40
                cv2.rectangle(frame, (30, y - 4), (40, y + 4), (0, 0, 0), -1)

            # A chart/diagram box
            cv2.rectangle(frame, (350, 150), (600, 400), (0, 0, 0), 2)
            cv2.rectangle(frame, (370, 180), (430, 380), (255, 100, 100), -1)
            cv2.rectangle(frame, (450, 250), (510, 380), (100, 255, 100), -1)
            cv2.rectangle(frame, (530, 200), (590, 380), (100, 100, 255), -1)

            # Occasional slide number change
            slide_num = i // (fps * 5)
            cv2.putText(frame, f"Slide {slide_num + 1}", (500, 440),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 100, 100), 1)
        else:
            # Camera-like: more varied colors, gradual changes, more noise
            rng = np.random.RandomState(i)
            frame = rng.randint(40, 180, (height, width, 3), dtype=np.uint8)
            # Simulate slow motion
            offset = int(np.sin(i * 0.1) * 15)
            frame = np.roll(frame, offset, axis=1)
            # Less structured content
            cv2.GaussianBlur(frame, (5, 5), 0, dst=frame)

        out.write(frame)

    out.release()
    return path


class TestVideoClassifier:
    """Tests for VideoClassifier."""

    def test_metadata_classification_ppt_keywords(self):
        """Metadata with PPT keywords should classify as PPT."""
        classifier = VideoClassifier()
        result = classifier.classify_by_metadata("课件录屏", 1920, 1080)
        assert result == "ppt"

    def test_metadata_classification_camera_keywords(self):
        """Metadata with camera keywords should classify as camera."""
        classifier = VideoClassifier()
        result = classifier.classify_by_metadata("教师摄像头", 1280, 720)
        assert result == "camera"

    def test_metadata_classification_resolution(self):
        """High resolution 16:9 video without keywords should lean PPT."""
        classifier = VideoClassifier()
        result = classifier.classify_by_metadata("视频1", 1920, 1080)
        assert result == "ppt"

    def test_metadata_classification_uncertain(self):
        """Unknown resolution without keywords should return empty."""
        classifier = VideoClassifier()
        result = classifier.classify_by_metadata("视频1", 640, 480)
        assert result == ""

    def test_content_classification_ppt_video(self):
        """PPT-simulated video should be classified as PPT."""
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
            path = f.name

        try:
            _create_test_video(path, duration_seconds=10, is_ppt=True)
            # Use slightly relaxed thresholds for synthetic test data
            from smartclass_extractor.config import ClassifierConfig
            config = ClassifierConfig(
                sample_duration=60,
                avg_similarity_threshold=0.80,
                edge_density_threshold=0.03,
                white_ratio_threshold=0.25,
            )
            classifier = VideoClassifier(config)
            result = classifier.classify_by_content(path)
            assert result == "ppt", f"Expected 'ppt' but got '{result}'"
        finally:
            if os.path.exists(path):
                os.unlink(path)

    def test_content_classification_camera_video(self):
        """Camera-simulated video should be classified as camera."""
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
            path = f.name

        try:
            _create_test_video(path, duration_seconds=10, is_ppt=False)
            classifier = VideoClassifier()
            result = classifier.classify_by_content(path)
            # Camera video with lots of random noise should NOT be PPT
            assert result == "camera"
        finally:
            if os.path.exists(path):
                os.unlink(path)
