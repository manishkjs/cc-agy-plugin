"""HTTP access to the GCE metadata server, without proxies or redirects."""

from __future__ import annotations

from typing import Any
import urllib.error
import urllib.request

_MAX_RESPONSE_BYTES = 16_384


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Rejects redirects so a token request never leaves the metadata server."""

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        raise urllib.error.HTTPError(req.full_url, code, f"Metadata server redirect rejected ({code})", headers, fp)


def read_metadata_text(url: str, *, timeout: float) -> str:
    """Return the stripped text body of a metadata server GET request."""
    request = urllib.request.Request(url, headers={"Metadata-Flavor": "Google"}, method="GET")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirectHandler())
    with opener.open(request, timeout=timeout) as response:
        return response.read(_MAX_RESPONSE_BYTES).decode("utf-8", errors="replace").strip()
