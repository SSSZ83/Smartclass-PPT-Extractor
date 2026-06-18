"""Video URL discovery and dual-video filtering for smartclass.cn.

Uses the GetVideoInfoDtoByID API + Index.json to find all video files.
"""

import re
import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup


@dataclass
class VideoInfo:
    """Information about a discovered video."""
    url: str
    title: str = ""
    name: str = ""
    resolution: str = ""          # e.g., "1920x1080"
    width: int = 0
    height: int = 0
    url_type: str = "mp4"         # "mp4" or "m3u8"
    metadata: dict = field(default_factory=dict)

    @property
    def is_ppt(self) -> bool:
        """Check if this video is a PPT/screen recording."""
        return self.metadata.get("is_ppt", False)


def discover_videos(session, page_url: str, newid: str) -> List[VideoInfo]:
    """Discover all videos on a smartclass.cn Video.aspx page.

    Uses the GetVideoInfoDtoByID API + Index.json to find video files.

    Args:
        session: Authenticated SmartClassSession.
        page_url: Full URL of the Video.aspx page.
        newid: The NewID parameter value.

    Returns:
        List of discovered VideoInfo, with VGA marked as PPT.
    """
    base_url = f"{urlparse(page_url).scheme}://{urlparse(page_url).netloc}"

    # Step 1: Call the main video info API
    api_url = urljoin(base_url, "/Video/GetVideoInfoDtoByID")
    params = {
        "NewId": newid,
        "isGetLink": "true",
        "VideoPwd": "",
        "Answer": "",
        "isloadstudent": "true",
    }
    resp = session.api_get(api_url, params=params, timeout=15)
    if resp.status_code != 200:
        raise RuntimeError(f"API returned {resp.status_code}")

    data = resp.json()
    if not data.get("Success"):
        msg = data.get("Message", "Unknown error")
        if "无权限" in msg:
            raise RuntimeError(
                f"你没有权限访问此视频。\n"
                f"可能原因：未选此课程、视频未对你开放、或 NewID 无效。\n"
                f"NewID: {newid}"
            )
        elif "验证" in msg or "认证" in msg:
            raise RuntimeError(
                f"CSRF Token 验证失败。Token 可能已过期（30 分钟有效）。\n"
                f"重新获取：F12 → Network → 搜索 GetVideoInfo → 复制 csrkToken= 的值"
            )
        else:
            raise RuntimeError(f"API 返回错误: {msg}")

    value = data["Value"]
    segment_info = value.get("VideoSegmentInfo", [])
    if not segment_info:
        raise RuntimeError("No video segments found")

    segment = segment_info[0]
    vod_base = segment.get("HttpsAddress", "")
    index_url = segment.get("IndexJsonFileUri", "")

    if not index_url:
        raise RuntimeError("No Index.json URL in API response")

    # Step 2: Fetch Index.json to get actual video file names
    idx_resp = session.get(index_url, timeout=15)
    if idx_resp.status_code != 200:
        raise RuntimeError(f"视频索引文件访问失败 (HTTP {idx_resp.status_code})")

    idx_text = idx_resp.text.strip()
    if not idx_text:
        raise RuntimeError("视频索引文件为空，可能 VOD 服务器暂时不可用，请稍后重试")

    # Strip "var Info=" or "var Info =" prefix (handles both spacing variants)
    idx_text = idx_text.strip()
    if idx_text.startswith("var Info"):
        idx_text = idx_text.split("=", 1)[1].strip()
    try:
        idx_data = json.loads(idx_text)
    except json.JSONDecodeError:
        raise RuntimeError(f"视频索引文件格式异常: {idx_text[:200]}")

    # Step 3: Build video URLs from Index.json
    m = re.search(r'(/[^/]+/\d{4}/\d{2}/\d{2}/\d+/\d+/)', index_url)
    vod_path = m.group(1) if m else "/"

    video_keys = {
        "VGA": {"name": "PPT录屏", "is_ppt": True},
        "Video1": {"name": "摄像头1", "is_ppt": False},
        "Video2": {"name": "摄像头2", "is_ppt": False},
        "Video3": {"name": "摄像头3", "is_ppt": False},
        "Video4": {"name": "摄像头4", "is_ppt": False},
    }

    course_name = value.get("CourseName", "")
    title = value.get("Title", "")

    videos = []
    for key, info in video_keys.items():
        vdata = idx_data.get(key, {})
        src = vdata.get("Src", "")
        if src and src.endswith(".mp4"):
            full_url = urljoin(vod_base, vod_path + src)
            videos.append(VideoInfo(
                url=full_url,
                title=title,
                name=f"{course_name} - {info['name']}" if course_name else info['name'],
                resolution=f"{vdata.get('Width', 0)}x{vdata.get('Height', 0)}",
                width=vdata.get("Width", 0),
                height=vdata.get("Height", 0),
                url_type="mp4",
                metadata={
                    "vod_key": key,
                    "is_ppt": info["is_ppt"],
                    "duration": segment.get("Duration", 0),
                    "size": segment.get("Size", 0),
                    "vod_base": vod_base,
                    "course_name": course_name,
                },
            ))

    return videos


# ---- Legacy helpers (kept for non-VOD deployments) ----

def _guess_type(url: str) -> str:
    url_lower = url.lower()
    if ".m3u8" in url_lower:
        return "m3u8"
    if ".mp4" in url_lower:
        return "mp4"
    if ".flv" in url_lower:
        return "flv"
    return "unknown"
