"""Search and download open-access papers from PubMed Central (NCBI E-utilities).

NCBI rules followed here:
- every request includes a tool name and a contact email
- at most 3 requests/second without an API key (10/second with one)
"""
from __future__ import annotations

import time

import requests

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
TOOL_NAME = "hybrid-rag-alzheimers-nutrition"


class PMCClient:
    def __init__(self, email: str, api_key: str = "", timeout: int = 60):
        if not email:
            raise ValueError(
                "NCBI_EMAIL is not set. Add your contact email to .env "
                "(NCBI asks every API user to include one)."
            )
        self.email = email
        self.api_key = api_key
        self.timeout = timeout
        self.delay = 0.11 if api_key else 0.35  # stay under 10/s or 3/s
        self.session = requests.Session()

    def _get(self, endpoint: str, params: dict) -> requests.Response:
        params = {**params, "tool": TOOL_NAME, "email": self.email}
        if self.api_key:
            params["api_key"] = self.api_key
        last_error: Exception | None = None
        for attempt in range(4):
            time.sleep(self.delay)
            try:
                resp = self.session.get(f"{EUTILS}/{endpoint}", params=params, timeout=self.timeout)
            except requests.RequestException as exc:  # network hiccup: retry
                last_error = exc
            else:
                if resp.status_code not in (429, 500, 502, 503, 504):
                    resp.raise_for_status()
                    return resp
                last_error = requests.HTTPError(f"HTTP {resp.status_code} from NCBI")
            time.sleep(2 ** attempt)  # back off: 1s, 2s, 4s, 8s
        raise RuntimeError(f"NCBI request to {endpoint} failed after retries: {last_error}")

    def search(self, query: str, min_year: int, retmax: int) -> list[str]:
        """Return PMC numeric IDs matching the query, published from min_year on."""
        term = f'({query}) AND ("{min_year}"[pdat] : "3000"[pdat])'
        resp = self._get(
            "esearch.fcgi",
            {"db": "pmc", "term": term, "retmax": retmax, "retmode": "json"},
        )
        return resp.json()["esearchresult"]["idlist"]

    def fetch_xml(self, ids: list[str]) -> bytes:
        """Fetch full-text JATS XML for several papers in one request."""
        resp = self._get("efetch.fcgi", {"db": "pmc", "id": ",".join(ids), "retmode": "xml"})
        return resp.content
