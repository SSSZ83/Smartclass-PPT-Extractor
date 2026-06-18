"""Video type classifier: distinguish PPT screen recordings from classroom camera footage.

Analyzes the first N seconds of a video to determine whether it's a PPT/slide
recording or a classroom/teacher camera recording.
"""

import cv2
import numpy as np
from typing import Tuple

from ..config import ClassifierConfig


class VideoClassifier:
    """Classify video type based on content analysis.

    PPT/screen recordings have:
    - High inter-frame similarity (slides stay static for seconds)
    - High edge density (lots of text/diagram edges)
    - High white/light background ratio

    Classroom camera footage has:
    - Lower inter-frame similarity (people move continuously)
    - Lower edge density (natural scenes)
    - Warmer, more varied color distribution
    """

    PPT_LABEL = "ppt"
    CAMERA_LABEL = "camera"

    # Keywords for metadata-based classification
    PPT_KEYWORDS = ["ppt", "课件", "屏幕", "screen", "录屏", "slide", "课件录屏",
                     "演示", "presentation", "讲稿"]
    CAMERA_KEYWORDS = ["教师", "教室", "摄像头", "camera", "teacher", "老师",
                        "课堂", "classroom", "板书"]

    def __init__(self, config: ClassifierConfig = None):
        self.config = config or ClassifierConfig()

    def classify_by_metadata(self, name: str, width: int, height: int) -> str:
        """Attempt classification based on video name and resolution.

        Args:
            name: Video name/title from metadata.
            width: Video width in pixels.
            height: Video height in pixels.

        Returns:
            'ppt', 'camera', or empty string if uncertain.
        """
        name_lower = name.lower()

        # Check keywords
        for kw in self.PPT_KEYWORDS:
            if kw in name_lower:
                return self.PPT_LABEL
        for kw in self.CAMERA_KEYWORDS:
            if kw in name_lower:
                return self.CAMERA_LABEL

        # Check aspect ratio: PPT typically 16:9
        if width > 0 and height > 0:
            ratio = width / height
            if 1.6 <= ratio <= 1.85:
                # 16:9-ish — could be either, but more likely PPT
                # If resolution is 1920x1080 or 1280x720, lean PPT
                if width >= 1280:
                    return self.PPT_LABEL

        return ""  # Uncertain

    def classify_by_content(self, video_path: str) -> str:
        """Analyze video content to determine type.

        Downloads/samples the first sample_duration seconds and computes
        frame similarity, edge density, and white ratio features.

        Args:
            video_path: Path to the video file.

        Returns:
            'ppt' or 'camera'.
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise IOError(f"Cannot open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        max_frames = int(self.config.sample_duration * fps) if fps > 0 else 1500

        similarities = []
        edge_densities = []
        white_ratios = []

        prev_gray = None
        frame_count = 0

        while frame_count < max_frames:
            ret, frame = cap.read()
            if not ret:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            frame_count += 1

            # Feature 1: Frame similarity (histogram correlation)
            if prev_gray is not None and frame_count % 5 == 0:  # every 5th frame
                sim = self._hist_correlation(prev_gray, gray)
                similarities.append(sim)

            # Feature 2: Edge density (Canny)
            if frame_count % 10 == 0:
                edges = cv2.Canny(gray, 50, 150)
                edge_densities.append(np.mean(edges > 0))

            # Feature 3: White/light region ratio
            if frame_count % 10 == 0:
                white_mask = gray > 200
                white_ratios.append(np.mean(white_mask))

            prev_gray = gray.copy()

        cap.release()

        if not similarities:
            return self.CAMERA_LABEL  # Default conservative

        avg_similarity = float(np.mean(similarities))
        avg_edge_density = float(np.mean(edge_densities)) if edge_densities else 0
        avg_white_ratio = float(np.mean(white_ratios)) if white_ratios else 0

        # Apply thresholds from config
        is_ppt = (
            avg_similarity > self.config.avg_similarity_threshold
            and avg_edge_density > self.config.edge_density_threshold
            and avg_white_ratio > self.config.white_ratio_threshold
        )

        return self.PPT_LABEL if is_ppt else self.CAMERA_LABEL

    def _hist_correlation(self, gray1: np.ndarray, gray2: np.ndarray) -> float:
        """Compute histogram correlation between two grayscale images."""
        hist1 = cv2.calcHist([gray1], [0], None, [64], [0, 256])
        hist2 = cv2.calcHist([gray2], [0], None, [64], [0, 256])
        cv2.normalize(hist1, hist1, 0, 1, cv2.NORM_MINMAX)
        cv2.normalize(hist2, hist2, 0, 1, cv2.NORM_MINMAX)
        return float(cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL))
