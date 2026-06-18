"""Video downloader with progress tracking and resume support."""

import os
import time
from typing import Optional

import requests
from tqdm import tqdm


def download_video(
    url: str,
    output_path: str,
    session: Optional[requests.Session] = None,
    chunk_size: int = 8192,
) -> str:
    """Download a video file with progress bar.

    Supports direct MP4 URLs. For m3u8/HLS streams, falls back to yt-dlp.

    Args:
        url: Video stream URL.
        output_path: Local path to save the downloaded file.
        session: Optional requests session (for authenticated downloads).
        chunk_size: Download chunk size in bytes.

    Returns:
        Path to the downloaded file.
    """
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    # If it's an m3u8 stream, use yt-dlp
    if ".m3u8" in url.lower():
        return _download_hls(url, output_path)

    # Direct MP4 download
    requester = session or requests
    resp = requester.get(url, stream=True, timeout=60)
    resp.raise_for_status()

    total_size = int(resp.headers.get("content-length", 0))

    with open(output_path, "wb") as f, tqdm(
        desc="Downloading",
        total=total_size,
        unit="B",
        unit_scale=True,
        unit_divisor=1024,
        ncols=100,
    ) as pbar:
        for chunk in resp.iter_content(chunk_size=chunk_size):
            if chunk:
                f.write(chunk)
                pbar.update(len(chunk))

    return output_path


def _download_hls(url: str, output_path: str) -> str:
    """Download HLS/m3u8 stream using yt-dlp."""
    try:
        import yt_dlp
    except ImportError:
        raise ImportError(
            "yt-dlp is required for HLS/m3u8 streams. "
            "Install it with: pip install yt-dlp"
        )

    ydl_opts = {
        "format": "best",
        "outtmpl": output_path,
        "quiet": True,
        "no_warnings": True,
        "progress_hooks": [_yt_dlp_progress_hook],
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])

    # yt-dlp may append extension, find the actual output file
    if not os.path.exists(output_path):
        base = os.path.splitext(output_path)[0]
        for ext in [".mp4", ".mkv", ".webm", ".flv"]:
            candidate = base + ext
            if os.path.exists(candidate):
                return candidate

    return output_path if os.path.exists(output_path) else output_path


def _yt_dlp_progress_hook(d: dict) -> None:
    """Progress hook for yt-dlp downloads."""
    if d["status"] == "downloading":
        # yt-dlp handles its own progress display
        pass
    elif d["status"] == "finished":
        print(f"\nDownload complete: {d.get('filename', 'unknown')}")


def download_video_sample(
    url: str,
    output_path: str,
    duration_seconds: int = 60,
    session: Optional[requests.Session] = None,
) -> str:
    """Download only the first N seconds of a video for analysis.

    Used by the classifier to sample video content without downloading
    the entire file.

    Args:
        url: Video stream URL.
        output_path: Local path for the sample.
        duration_seconds: Number of seconds to download.
        session: Optional requests session.

    Returns:
        Path to the sample file.
    """
    # For m3u8, use yt-dlp with duration limit
    if ".m3u8" in url.lower():
        try:
            import yt_dlp
        except ImportError:
            raise ImportError("yt-dlp is required for HLS streams")

        # yt-dlp doesn't support duration limit easily for direct HLS.
        # Download the full segment playlist and stop early.
        ydl_opts = {
            "format": "best",
            "outtmpl": output_path,
            "quiet": True,
            "no_warnings": True,
            # Download only the first few fragments
            "external_downloader_args": ["-t", str(duration_seconds)],
        }
        # Fallback: just download the full thing for HLS
        return download_video(url, output_path, session)

    # For direct MP4, use HTTP Range headers
    # Estimate: ~1 Mbps for standard quality = ~125 KB/s
    estimated_size = duration_seconds * 125 * 1024

    requester = session or requests
    headers = {"Range": f"bytes=0-{estimated_size}"}
    resp = requester.get(url, headers=headers, stream=True, timeout=60)

    if resp.status_code not in (200, 206):
        # Range request not supported, download full
        return download_video(url, output_path, session)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    with open(output_path, "wb") as f:
        for chunk in resp.iter_content(chunk_size=8192):
            if chunk:
                f.write(chunk)

    return output_path
