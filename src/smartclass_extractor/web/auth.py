"""Authentication module — cookie-based login for smartclass.cn."""

import os
from typing import Optional

import requests

from .session import SmartClassSession


class AuthenticationError(Exception):
    """Raised when authentication fails."""
    pass


def verify_auth(session: SmartClassSession, test_url: str) -> bool:
    """Verify that the session is authenticated.

    Makes a request to a protected page and checks for 200 OK
    (as opposed to 401 or login redirect).

    Args:
        session: The SmartClassSession to verify.
        test_url: A URL that requires authentication (e.g., the Video.aspx page).

    Returns:
        True if authenticated, False otherwise.
    """
    try:
        resp = session.get(test_url, allow_redirects=False)
        # 200 = authenticated; 401/403 = not; 302 to login = not
        if resp.status_code == 200:
            return True
        if resp.status_code in (401, 403):
            return False
        # Check for login redirect
        if resp.status_code in (301, 302):
            location = resp.headers.get("Location", "").lower()
            if "login" in location or "signin" in location:
                return False
        # Anything else, try following redirects
        resp2 = session.get(test_url, allow_redirects=True)
        return resp2.status_code == 200 and "login" not in resp2.url.lower()
    except requests.RequestException:
        return False


def auth_from_cookie_file(cookie_file: str, test_url: str) -> SmartClassSession:
    """Authenticate by loading cookies from a file.

    Args:
        cookie_file: Path to cookie file (Netscape or JSON format).
        test_url: URL to verify authentication (e.g., a Video.aspx page).

    Returns:
        Authenticated SmartClassSession.

    Raises:
        AuthenticationError: If cookie authentication fails.
    """
    if not os.path.exists(cookie_file):
        raise AuthenticationError(
            f"Cookie file not found: {cookie_file}\n"
            "Please export cookies from your browser after logging into "
            "njupt.smartclass.cn. Use a browser extension like "
            "'Export Cookies' or 'EditThisCookie'."
        )

    session = SmartClassSession(cookie_file=cookie_file)

    if not verify_auth(session, test_url):
        raise AuthenticationError(
            "Cookie authentication failed — cookies may be expired.\n"
            "Please re-export cookies from your browser after logging in again."
        )

    # Persist cookies for future use
    session.save_cookies()

    return session
