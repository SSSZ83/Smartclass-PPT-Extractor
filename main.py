#!/usr/bin/env python3
"""Smartclass PPT Extractor CLI.

Usage examples:
    # Full pipeline: login → discover → download → extract → PDF
    python main.py full \\
        --url "https://njupt.smartclass.cn/PlayPages/Video.aspx?NewID=..." \\
        --cookie ./cookies.txt

    # Step by step
    python main.py discover --url "..." --cookie ./cookies.txt
    python main.py extract --video ./lecture.mp4 --output ./slides.pdf
"""

import os
import sys
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse, parse_qs

import click

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from smartclass_extractor.config import AppConfig, ExtractionConfig, ClassifierConfig
from smartclass_extractor.web.session import SmartClassSession
from smartclass_extractor.web.auth import auth_from_cookie_file, AuthenticationError
from smartclass_extractor.web.discovery import discover_videos, VideoInfo
from smartclass_extractor.web.downloader import download_video
from smartclass_extractor.extraction.classifier import VideoClassifier
from smartclass_extractor.extraction.pipeline import ExtractionPipeline
from smartclass_extractor.output.pdf_gen import slides_to_pdf, save_individual_slides


@click.group()
@click.version_option(version="0.1.0")
def cli():
    """Smartclass PPT Extractor — extract PPT slides from smartclass.cn videos."""
    pass


@cli.command()
def token_help():
    """Show how to get the CSRF token from browser."""
    click.echo("""
=== How to get the CSRF Token ===

1. Open the video page in your browser and log in:
   https://njupt.smartclass.cn/PlayPages/Video.aspx?NewID=b0de9e6fed834ed596991980ac000e75

2. Press F12 to open Developer Tools

3. Go to the Console tab

4. Run this command:
   JSON.parse(localStorage.getItem('csrkKeyNew')).val

5. Copy the output value (a long string)

6. Pass it to commands with --token:
   python main.py check --url "..." --cookie ./cookies.txt --token "<paste_here>"
   python main.py discover --url "..." --cookie ./cookies.txt --token "<paste_here>"
   python main.py full --url "..." --cookie ./cookies.txt --token "<paste_here>"
""")

@cli.command()
@click.option("--url", required=True, help="Video.aspx page URL")
@click.option("--cookie", default="./cookies.txt", help="Path to cookie file")
@click.option("--token", default="", help="CSRF token (csrkToken from browser localStorage)")
@click.option("--debug", is_flag=True, help="Save page HTML and show debug info")
def check(url: str, cookie: str, token: str, debug: bool):
    """Check connectivity and authentication status."""
    newid = _extract_newid(url)

    click.echo(f"Target URL: {url}")
    click.echo(f"NewID: {newid}")
    click.echo(f"Cookie file: {cookie}")

    try:
        session = auth_from_cookie_file(cookie, url)
        if token:
            session.set_csrf_token(token)
        click.echo("✓ Authentication successful")

        # Try to discover videos
        videos = discover_videos(session, url, newid)
        click.echo(f"\nDiscovered {len(videos)} video(s):")
        for i, v in enumerate(videos):
            click.echo(f"  [{i + 1}] {v.name or 'Unnamed'}")
            click.echo(f"      URL: {v.url}")
            click.echo(f"      Type: {v.url_type}")
            if v.resolution:
                click.echo(f"      Resolution: {v.resolution}")

        # Debug: fetch and analyze the page HTML
        if debug:
            import os, re
            resp = session.get(url)
            html = resp.text

            # Save full HTML
            debug_path = "debug_page.html"
            with open(debug_path, "w", encoding="utf-8") as f:
                f.write(html)
            click.echo(f"\n[DEBUG] Page HTML saved to: {debug_path} ({len(html)} chars)")

            # Show title
            import re
            title_match = re.search(r'<title>(.*?)</title>', html, re.IGNORECASE)
            if title_match:
                click.echo(f"[DEBUG] Page title: {title_match.group(1)}")

            # Show all script src
            scripts = re.findall(r'<script[^>]*src=["\']([^"\']+)["\']', html, re.IGNORECASE)
            click.echo(f"\n[DEBUG] Script sources ({len(scripts)}):")
            for s in scripts[:20]:
                click.echo(f"  {s}")

            # Show inline scripts (first 200 chars each)
            inline_scripts = re.findall(r'<script[^>]*>(.*?)</script>', html, re.DOTALL | re.IGNORECASE)
            click.echo(f"\n[DEBUG] Inline scripts ({len(inline_scripts)}):")
            for i, s in enumerate(inline_scripts[:10]):
                snippet = s.strip()[:300]
                if snippet:
                    click.echo(f"  --- Script #{i+1} ---")
                    click.echo(f"  {snippet}")

            # Look for video-related patterns
            patterns = [
                r'video', r'mp4', r'm3u8', r'player', r'Player',
                r'VideoUrl', r'PlayUrl', r'VideoPath', r'Src',
                r'\.ashx', r'/api/', r'newID', r'NewID',
                r'iframe', r'\.swf',
            ]
            click.echo(f"\n[DEBUG] Video-related content search:")
            for pat in patterns:
                matches = re.findall(r'.{0,50}' + pat + r'.{0,50}', html, re.IGNORECASE)
                if matches:
                    click.echo(f"  Pattern '{pat}': {len(matches)} match(es)")
                    for m in matches[:3]:
                        click.echo(f"    ...{m.strip()}...")

    except AuthenticationError as e:
        click.echo(f"✗ Authentication failed: {e}", err=True)
        sys.exit(1)


@cli.command()
@click.option("--url", required=True, help="Video.aspx page URL")
@click.option("--cookie", default="./cookies.txt", help="Path to cookie file")
@click.option("--token", default="", help="CSRF token (csrkToken from browser localStorage)")
def discover(url: str, cookie: str, token: str):
    """Discover video URLs from a smartclass.cn page."""
    newid = _extract_newid(url)

    try:
        session = auth_from_cookie_file(cookie, url)
        if token:
            session.set_csrf_token(token)
    except AuthenticationError as e:
        click.echo(f"Authentication failed: {e}", err=True)
        sys.exit(1)

    click.echo("Discovering videos...")
    videos = discover_videos(session, url, newid)

    if not videos:
        click.echo("No videos found. The page may require JavaScript rendering.")
        click.echo("Try opening the page in your browser, press F12 → Network tab,")
        click.echo("play the video, and look for .mp4 or .m3u8 requests.")
        click.echo(f"\nThen run: python main.py download --video-url <URL>")
        sys.exit(1)

    click.echo(f"\nFound {len(videos)} video(s):\n")
    for i, v in enumerate(videos):
        click.echo(f"  [{i + 1}] {v.name or 'Unnamed'}")
        click.echo(f"      URL: {v.url}")
        click.echo(f"      Type: {v.url_type}")
        if v.resolution:
            click.echo(f"      Resolution: {v.resolution}")
        click.echo()


@cli.command()
@click.option("--file", "-f", required=True, help="File with one URL (or NewID) per line")
@click.option("--cookie", default="./cookies.txt", help="Path to cookie file")
@click.option("--token", default="", help="CSRF token (csrkToken from browser)")
@click.option("--output", "-o", default="./output", help="Output directory")
@click.option("--auto", is_flag=True, help="Auto-select PPT video (skip confirmation)")
def batch(file: str, cookie: str, token: str, output: str, auto: bool):
    """Batch process multiple videos from a URL list file.

    File format: one URL (or NewID) per line. Lines starting with # are ignored.

    \b
    Example batch.txt:
        # 集成电路
        https://njupt.smartclass.cn/PlayPages/Video.aspx?NewID=b0de9e6...
        # 通信原理
        https://njupt.smartclass.cn/PlayPages/Video.aspx?NewID=f413f7...
    """
    if not os.path.exists(file):
        click.echo(f"File not found: {file}", err=True)
        sys.exit(1)

    urls = []
    with open(file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if not line.startswith("http"):
                line = f"https://njupt.smartclass.cn/PlayPages/Video.aspx?NewID={line}"
            urls.append(line)

    click.echo(f"Batch processing {len(urls)} video(s)\n")

    try:
        session = auth_from_cookie_file(cookie, urls[0])
        if token:
            session.set_csrf_token(token)
        click.echo("✓ Authenticated\n")
    except AuthenticationError as e:
        click.echo(f"✗ Authentication failed: {e}", err=True)
        sys.exit(1)

    config = AppConfig.default()
    success_count = 0
    fail_count = 0

    for idx, url in enumerate(urls):
        newid = _extract_newid(url)
        click.echo(f"\n{'='*60}")
        click.echo(f"[{idx+1}/{len(urls)}] {newid[:20]}...")
        click.echo(f"{'='*60}")

        try:
            videos = discover_videos(session, url, newid)
            if not videos:
                click.echo("  ✗ No videos, skipping")
                fail_count += 1
                continue

            ppt_videos = [v for v in videos if v.is_ppt]
            ppt_video = ppt_videos[0] if ppt_videos else videos[0]
            safe_name = _safe_filename(ppt_video.name or ppt_video.title or newid)
            video_path = os.path.join(output, f"{safe_name}.mp4")

            click.echo(f"  PPT: {ppt_video.name} ({ppt_video.resolution})")
            size_mb = ppt_video.metadata.get("size", 0) // 1024 // 1024
            click.echo(f"  Downloading ({size_mb} MB)...")
            download_video(ppt_video.url, video_path, session=session.session)

            click.echo(f"  Extracting...")
            pipeline = ExtractionPipeline(config.extraction)
            slides = pipeline.run(video_path)

            pdf_name = _make_pdf_name(ppt_video)
            pdf_path = os.path.join(output, f"{pdf_name}.pdf")
            slides_to_pdf(slides, pdf_path, title=pdf_name)

            if os.path.exists(video_path):
                os.remove(video_path)

            click.echo(f"  ✓ {len(slides)} slides → {pdf_name}.pdf")
            success_count += 1
        except Exception as e:
            click.echo(f"  ✗ {e}")
            fail_count += 1

    click.echo(f"\nDone: {success_count} success, {fail_count} failed")


@cli.command()
@click.option("--url", required=True, help="Video.aspx page URL")
@click.option("--cookie", default="./cookies.txt", help="Path to cookie file")
@click.option("--token", default="", help="CSRF token from browser")
@click.option("--output", "-o", default="./output", help="Output directory")
@click.option("--auto", is_flag=True, help="Auto-select PPT video")
def full(url: str, cookie: str, token: str, output: str, auto: bool):
    """Run the full pipeline: discover → classify → download → extract → PDF."""
    newid = _extract_newid(url)

    # --- Step 1: Authenticate ---
    click.echo("=" * 60)
    click.echo("Step 1/5: Authenticating...")
    try:
        session = auth_from_cookie_file(cookie, url)
        if token:
            session.set_csrf_token(token)
        click.echo("✓ Authenticated")
    except AuthenticationError as e:
        click.echo(f"✗ Authentication failed: {e}", err=True)
        sys.exit(1)

    # --- Step 2: Discover videos ---
    click.echo("\nStep 2/5: Discovering videos...")
    videos = discover_videos(session, url, newid)

    if not videos:
        click.echo("✗ No videos found. See 'discover' command for help.", err=True)
        sys.exit(1)

    click.echo(f"✓ Found {len(videos)} video(s)")
    for i, v in enumerate(videos):
        tag = "[PPT] " if v.is_ppt else ""
        click.echo(f"  [{i + 1}] {tag}{v.name} ({v.resolution})")

    # --- Step 3: Select PPT video ---
    click.echo("\nStep 3/5: Selecting PPT video...")
    ppt_videos = [v for v in videos if v.is_ppt]

    if ppt_videos:
        ppt_video = ppt_videos[0]
        click.echo(f"✓ Auto-selected PPT: {ppt_video.name} ({ppt_video.resolution})")
    elif not auto:
        click.echo("\nNo PPT video auto-detected. Available videos:")
        for i, v in enumerate(videos):
            click.echo(f"  [{i + 1}] {_format_video_label(v)}")
        choice = click.prompt("Select the PPT video number", type=int, default=1)
        if 1 <= choice <= len(videos):
            ppt_video = videos[choice - 1]
        else:
            click.echo("Invalid choice.", err=True)
            sys.exit(1)
    else:
        ppt_video = videos[0]
        click.echo(f"Using first video: {ppt_video.name}")

    # --- Step 4: Download ---
    click.echo("\nStep 4/5: Downloading video...")
    safe_name = _safe_filename(ppt_video.name or ppt_video.title or newid)
    video_path = os.path.join(output, f"{safe_name}.mp4")

    try:
        download_video(ppt_video.url, video_path, session=session.session)
        click.echo(f"✓ Downloaded to: {video_path}")
    except Exception as e:
        click.echo(f"✗ Download failed: {e}", err=True)
        sys.exit(1)

    # --- Step 5: Extract and generate PDF ---
    click.echo("\nStep 5/5: Extracting slides and generating PDF...")

    config = AppConfig.default()
    pipeline = ExtractionPipeline(config.extraction)

    try:
        slides = pipeline.run(video_path)
    except Exception as e:
        click.echo(f"✗ Extraction failed: {e}", err=True)
        sys.exit(1)

    click.echo(f"✓ Extracted {len(slides)} unique slides")

    # Generate PDF with meaningful name
    pdf_name = _make_pdf_name(ppt_video)
    pdf_path = os.path.join(output, f"{pdf_name}.pdf")
    try:
        slides_to_pdf(slides, pdf_path, title=pdf_name)
        click.echo(f"✓ PDF saved to: {pdf_path}")
    except Exception as e:
        click.echo(f"✗ PDF generation failed: {e}", err=True)
        sys.exit(1)

    # Clean up downloaded video
    if os.path.exists(video_path):
        os.remove(video_path)
        click.echo(f"✓ Cleaned up: {os.path.basename(video_path)}")

    # Summary
    summary = pipeline.summary()
    click.echo(f"\n{'=' * 60}")
    click.echo("Summary:")
    click.echo(f"  Course: {ppt_video.metadata.get('course_name', safe_name)}")
    click.echo(f"  Slides: {summary['total_slides']}")
    click.echo(f"  PDF: {pdf_path}")
    click.echo(f"{'=' * 60}")


@cli.command()
@click.option("--video", "-v", required=True, help="Path to local video file")
@click.option("--output", "-o", default="./output", help="Output PDF path")
@click.option("--sample-rate", default=1.0, help="Frames per second to sample")
def extract(video: str, output: str, sample_rate: float):
    """Extract PPT slides from a local video file and save as PDF."""
    if not os.path.exists(video):
        click.echo(f"Video file not found: {video}", err=True)
        sys.exit(1)

    click.echo(f"Processing: {video}")

    config = AppConfig.default()
    config.extraction.sample_rate = sample_rate

    pipeline = ExtractionPipeline(config.extraction)
    slides = pipeline.run(video)

    click.echo(f"\nExtracted {len(slides)} unique slides")

    # Generate PDF
    if os.path.isdir(output):
        base = os.path.splitext(os.path.basename(video))[0]
        output = os.path.join(output, f"{base}.pdf")

    slides_to_pdf(slides, output)

    # Summary
    summary = pipeline.summary()
    click.echo(f"PDF saved to: {output}")
    click.echo(f"Total slides: {summary['total_slides']}")


def _extract_newid(url: str) -> str:
    """Extract NewID parameter from a Video.aspx URL."""
    parsed = urlparse(url)
    params = parse_qs(parsed.query)
    newid = params.get("NewID", [""])[0]
    if not newid:
        # Try lowercase
        newid = params.get("newID", [""])[0]
    if not newid:
        raise click.BadParameter(f"Cannot extract NewID from URL: {url}")
    return newid


def _safe_filename(name: str) -> str:
    """Convert a name to a safe filename."""
    safe = name.replace("/", "_").replace("\\", "_").replace(":", "_")
    safe = "".join(c for c in safe if c.isalnum() or c in "._- ")
    return safe.strip() or "output"


def _make_pdf_name(video) -> str:
    """Create a meaningful PDF filename from video metadata.

    Format: {课程名}_{日期}_{时间}.pdf
    Example: 集成电路分析与设计_2026-06-11_1435.pdf
    """
    import re
    course_name = video.metadata.get("course_name", "")
    title = video.title or ""

    # Extract date and time from title (e.g. "xxx 2026-06-11 14:35:00-15:20:00")
    date_match = re.search(r'(\d{4}-\d{2}-\d{2})\s+(\d{2}):(\d{2})', title)
    date_str = date_match.group(1) if date_match else ""
    time_str = f"{date_match.group(2)}{date_match.group(3)}" if date_match else ""

    if course_name and date_str and time_str:
        name = f"{course_name}_{date_str}_{time_str}"
    elif course_name and date_str:
        name = f"{course_name}_{date_str}"
    elif course_name:
        name = course_name
    elif date_str:
        name = f"课件_{date_str}_{time_str}" if time_str else f"课件_{date_str}"
    else:
        name = video.name or "output"

    return _safe_filename(name)


def _format_video_label(v: VideoInfo) -> str:
    """Format a video info for display."""
    parts = []
    if v.name:
        parts.append(v.name)
    if v.resolution:
        parts.append(v.resolution)
    if v.url_type:
        parts.append(v.url_type)
    label = " — ".join(parts) if parts else v.url[:80]
    if v.metadata.get("classification"):
        label += f" [{v.metadata['classification']}]"
    return label


if __name__ == "__main__":
    cli()
