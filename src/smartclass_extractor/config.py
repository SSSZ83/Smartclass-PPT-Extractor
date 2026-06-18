"""Configuration management for the smartclass extractor."""

import os
import yaml
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class ExtractionConfig:
    """Frame extraction parameters."""
    sample_rate: float = 0.8            # Seconds between frames for detection (0.8s ≈ 1.25 fps)
    skip_start_seconds: float = 3.0     # Skip intro
    resize_width: int = 1280            # Resize for processing
    settle_frames: int = 3              # Consecutive stable frames to confirm slide settled
    settle_similarity: float = 0.85     # Adjacent-frame histogram correlation for "stable"
    settle_tail_similarity: float = 0.78 # First-vs-last frame correlation (catches slow fades)
    change_similarity: float = 0.94     # Below this = frame changed vs last saved slide (higher = easier to detect change)
    change_dhash: int = 15              # Above this dHash distance = frame changed vs last saved slide
    cooldown_seconds: float = 1.5       # Skip N seconds after capturing a slide


@dataclass
class ClassifierConfig:
    """Video classification parameters."""
    sample_duration: int = 60           # Seconds to sample for classification
    avg_similarity_threshold: float = 0.90
    edge_density_threshold: float = 0.05
    white_ratio_threshold: float = 0.30


@dataclass
class AppConfig:
    """Top-level application configuration."""
    cookie_file: str = "./cookies.txt"
    output_dir: str = "./output"
    extraction: ExtractionConfig = field(default_factory=ExtractionConfig)
    classifier: ClassifierConfig = field(default_factory=ClassifierConfig)
    # Whether to auto-accept the detected PPT video (skip confirmation prompt)
    auto_confirm: bool = False

    @classmethod
    def from_yaml(cls, path: str) -> "AppConfig":
        """Load configuration from a YAML file."""
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}

        extraction_data = data.get("extraction", {})
        classifier_data = data.get("classifier", {})

        return cls(
            cookie_file=data.get("cookie_file", "./cookies.txt"),
            output_dir=data.get("output_dir", "./output"),
            auto_confirm=data.get("auto_confirm", False),
            extraction=ExtractionConfig(
                sample_rate=extraction_data.get("sample_rate", 1.0),
                skip_start_seconds=extraction_data.get("skip_start_seconds", 3.0),
                resize_width=extraction_data.get("resize_width", 1280),
                dhash_threshold=extraction_data.get("dhash_threshold", 12),
                phash_threshold=extraction_data.get("phash_threshold", 8),
                hist_threshold=extraction_data.get("hist_threshold", 0.85),
                window_size=extraction_data.get("window_size", 5),
                min_gap_seconds=extraction_data.get("min_gap_seconds", 2.0),
            ),
            classifier=ClassifierConfig(
                sample_duration=classifier_data.get("sample_duration", 60),
                avg_similarity_threshold=classifier_data.get("avg_similarity_threshold", 0.90),
                edge_density_threshold=classifier_data.get("edge_density_threshold", 0.05),
                white_ratio_threshold=classifier_data.get("white_ratio_threshold", 0.30),
            ),
        )

    @classmethod
    def default(cls) -> "AppConfig":
        """Return default configuration."""
        return cls()

    def to_yaml(self, path: str) -> None:
        """Save configuration to a YAML file."""
        data = {
            "cookie_file": self.cookie_file,
            "output_dir": self.output_dir,
            "auto_confirm": self.auto_confirm,
            "extraction": {
                "sample_rate": self.extraction.sample_rate,
                "skip_start_seconds": self.extraction.skip_start_seconds,
                "resize_width": self.extraction.resize_width,
                "dhash_threshold": self.extraction.dhash_threshold,
                "phash_threshold": self.extraction.phash_threshold,
                "hist_threshold": self.extraction.hist_threshold,
                "window_size": self.extraction.window_size,
                "min_gap_seconds": self.extraction.min_gap_seconds,
            },
            "classifier": {
                "sample_duration": self.classifier.sample_duration,
                "avg_similarity_threshold": self.classifier.avg_similarity_threshold,
                "edge_density_threshold": self.classifier.edge_density_threshold,
                "white_ratio_threshold": self.classifier.white_ratio_threshold,
            },
        }
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(data, f, default_flow_style=False, allow_unicode=True)
