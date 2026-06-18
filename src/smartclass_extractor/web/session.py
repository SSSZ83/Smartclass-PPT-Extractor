"""HTTP session wrapper with cookie persistence and retry logic."""

import json
import os
import time
from pathlib import Path
from typing import Optional
from urllib.parse import urljoin

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/125.0.0.0 Safari/537.36"
)


class SmartClassSession:
    """A requests.Session wrapper with cookie persistence, retry, and defaults.

    Features:
    - Cookie persistence to disk (JSON format) so cookies survive restarts
    - Automatic retry with exponential backoff for transient errors
    - Default headers mimicking a browser
    """

    def __init__(
        self,
        cookie_file: Optional[str] = None,
        user_agent: str = DEFAULT_USER_AGENT,
        max_retries: int = 3,
        timeout: int = 30,
    ):
        self.cookie_file = cookie_file
        self.timeout = timeout

        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": user_agent,
            "X-Requested-With": "XMLHttpRequest",
            "Accept": "*/*",
        })

        # Retry configuration
        retry_strategy = Retry(
            total=max_retries,
            backoff_factor=1.0,
            status_forcelist=[429, 500, 502, 503, 504],
            method_whitelist=["GET", "POST", "HEAD"],
        )
        adapter = HTTPAdapter(max_retries=retry_strategy)
        self.session.mount("https://", adapter)
        self.session.mount("http://", adapter)

        # Load cookies if file exists
        if cookie_file and os.path.exists(cookie_file):
            self._load_cookies()

    def _load_cookies(self) -> None:
        """Load cookies from JSON or Netscape-format file into the session."""
        if not self.cookie_file:
            return

        try:
            with open(self.cookie_file, "r", encoding="utf-8") as f:
                content = f.read().strip()

            if content.startswith("# Netscape HTTP Cookie File") or content.startswith("# HTTP Cookie File"):
                # Netscape format
                self._load_netscape_cookies(content)
            else:
                # JSON format
                cookies = json.loads(content)
                if isinstance(cookies, list):
                    for cookie in cookies:
                        self.session.cookies.set(
                            cookie.get("name", ""),
                            cookie.get("value", ""),
                            domain=cookie.get("domain", ""),
                            path=cookie.get("path", "/"),
                        )
                elif isinstance(cookies, dict):
                    for name, value in cookies.items():
                        self.session.cookies.set(name, value)
        except (json.JSONDecodeError, IOError) as e:
            print(f"[WARN] Failed to load cookies from {self.cookie_file}: {e}")

    def _load_netscape_cookies(self, content: str) -> None:
        """Parse Netscape-format cookie file."""
        for line in content.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) >= 7:
                domain, domain_flag, path, secure, expires, name, value = parts[:7]
                self.session.cookies.set(
                    name,
                    value,
                    domain=domain,
                    path=path,
                )

    def save_cookies(self, cookie_file: Optional[str] = None) -> None:
        """Persist cookies to a JSON file."""
        path = cookie_file or self.cookie_file
        if not path:
            return

        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

        cookies = []
        for cookie in self.session.cookies:
            cookies.append({
                "name": cookie.name,
                "value": cookie.value,
                "domain": cookie.domain,
                "path": cookie.path,
                "expires": cookie.expires,
                "secure": cookie.secure,
            })

        with open(path, "w", encoding="utf-8") as f:
            json.dump(cookies, f, indent=2, ensure_ascii=False)

    _csrf_token: Optional[str] = None

    def set_csrf_token(self, token: str) -> None:
        """Manually set the CSRF token (from browser localStorage)."""
        self._csrf_token = token

    def _fetch_csrf_token(self) -> str:
        """Fetch the CSRF token from config.json (smartclass.cn CSRF mechanism).

        Attempts to decrypt the domainConfig using the built-in RC4 decryption.
        Falls back to manual token input guidance.
        """
        if self._csrf_token:
            return self._csrf_token
        try:
            resp = self.session.get(
                urljoin(self._get_base_url(), "/config.json?r=20241115"),
                timeout=10,
            )
            if resp.status_code == 200:
                data = resp.json()
                # Try direct token first
                token = data.get("csrkToken", "") or data.get("CsrkToken", "")
                if token:
                    self._csrf_token = token
                    return token
                # Try to decrypt domainConfig
                domain_config = data.get("domainConfig", "")
                if domain_config:
                    token = _decrypt_domain_config(domain_config)
                    if token:
                        self._csrf_token = token
                        return token
        except Exception:
            pass
        return ""

    def get_csrf_token_help(self) -> str:
        """Return instructions for obtaining the CSRF token manually."""
        return (
            "To get the CSRF token, open the browser console (F12) on the Video.aspx page "
            "and run:\n"
            "  JSON.parse(localStorage.getItem('csrkKeyNew')).val\n\n"
            "Then pass it with --token <value>"
        )

    def _get_base_url(self) -> str:
        """Try to determine base URL from cookies or default."""
        for cookie in self.session.cookies:
            if cookie.domain:
                return f"https://{cookie.domain.lstrip('.')}"
        return "https://njupt.smartclass.cn"

    def api_get(self, url: str, **kwargs) -> requests.Response:
        """GET request with CSRF token appended."""
        kwargs.setdefault("timeout", self.timeout)
        token = self._fetch_csrf_token()
        if token and "csrkToken" not in url:
            sep = "&" if "?" in url else "?"
            url = f"{url}{sep}csrkToken={token}"
        return self.session.get(url, **kwargs)

    def api_post(self, url: str, **kwargs) -> requests.Response:
        """POST request with CSRF token appended."""
        kwargs.setdefault("timeout", self.timeout)
        token = self._fetch_csrf_token()
        if token and "csrkToken" not in url:
            sep = "&" if "?" in url else "?"
            url = f"{url}{sep}csrkToken={token}"
        return self.session.post(url, **kwargs)

    def get(self, url: str, **kwargs) -> requests.Response:
        """GET request with default timeout and headers."""
        kwargs.setdefault("timeout", self.timeout)
        return self.session.get(url, **kwargs)

    def post(self, url: str, **kwargs) -> requests.Response:
        """POST request with default timeout and headers."""
        kwargs.setdefault("timeout", self.timeout)
        return self.session.post(url, **kwargs)
