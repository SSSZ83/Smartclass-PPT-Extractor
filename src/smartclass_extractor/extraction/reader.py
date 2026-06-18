"""Video frame reader with configurable sampling rate."""

import cv2
from typing import Generator, NamedTuple


class Frame(NamedTuple):
    """A sampled frame from a video."""
    index: int           # Frame index in the video
    timestamp: float     # Timestamp in seconds
    image: any           # numpy array (BGR)


class VideoReader:
    """Reads video frames at a configurable sampling rate using OpenCV."""

    def __init__(
        self,
        video_path: str,
        sample_rate: float = 1.0,
        skip_start_seconds: float = 3.0,
        resize_width: int = 1280,
    ):
        """
        Args:
            video_path: Path to the video file.
            sample_rate: Sample 1 frame every N seconds. Default 1.0 = 1 FPS.
            skip_start_seconds: Skip the first N seconds (e.g., intro/black screen).
            resize_width: Resize frame width for consistent processing (keeps aspect ratio).
        """
        self.video_path = video_path
        self.sample_rate = sample_rate
        self.skip_start_seconds = skip_start_seconds
        self.resize_width = resize_width

    def frames(self) -> Generator[Frame, None, None]:
        """Yield sampled frames from the video at the configured rate."""
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            raise IOError(f"Cannot open video: {self.video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps if fps > 0 else 0

        # Calculate frame interval
        frame_interval = max(1, int(fps * self.sample_rate))
        start_frame = int(self.skip_start_seconds * fps)

        for idx in range(start_frame, total_frames, frame_interval):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret:
                break

            # Resize for consistent processing
            if self.resize_width and frame.shape[1] > self.resize_width:
                h, w = frame.shape[:2]
                new_h = int(h * self.resize_width / w)
                frame = cv2.resize(frame, (self.resize_width, new_h))

            yield Frame(
                index=idx,
                timestamp=idx / fps if fps > 0 else 0.0,
                image=frame,
            )

        cap.release()

    @property
    def info(self) -> dict:
        """Get video metadata without iterating frames."""
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            raise IOError(f"Cannot open video: {self.video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration = total_frames / fps if fps > 0 else 0

        cap.release()

        return {
            "fps": fps,
            "total_frames": total_frames,
            "duration_seconds": duration,
            "width": width,
            "height": height,
        }
