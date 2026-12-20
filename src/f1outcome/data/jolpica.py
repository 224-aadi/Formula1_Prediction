import json, time
from pathlib import Path
from typing import Any, Dict, Optional
import requests

# Jolpica rate limits: 4 req/sec, 500 req/hour :contentReference[oaicite:3]{index=3}
class JolpicaClient:
    def __init__(self, base_url: str, cache_dir: Path, min_interval_s: float = 0.30, max_retries: int = 5, cache_ttl_s: float | None = None):
        self.base_url = base_url.rstrip("/")
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.min_interval_s = min_interval_s
        self.max_retries = max_retries
        self.cache_ttl_s = cache_ttl_s
        self._last_call = 0.0
        self.session = requests.Session()

    def _sleep_if_needed(self):
        dt = time.time() - self._last_call
        if dt < self.min_interval_s:
            time.sleep(self.min_interval_s - dt)

    def get_json(self, path: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        params = params or {}
        # Stable cache key
        safe = path.strip("/").replace("/", "_").replace(".json", "")
        pkey = "_".join([f"{k}={v}" for k, v in sorted(params.items())])
        fname = f"{safe}__{pkey}.json" if pkey else f"{safe}.json"
        fpath = self.cache_dir / fname

        if fpath.exists() and (
            self.cache_ttl_s is None or time.time() - fpath.stat().st_mtime < self.cache_ttl_s
        ):
            return json.loads(fpath.read_text(encoding="utf-8"))

        url = f"{self.base_url}/{path.lstrip('/')}"
        for attempt in range(self.max_retries + 1):
            self._sleep_if_needed()
            retry_after = 0.0
            try:
                r = self.session.get(url, params=params, timeout=30)
            except (requests.exceptions.ConnectionError, requests.exceptions.Timeout):
                if attempt == self.max_retries:
                    raise
            else:
                if r.status_code not in {429, 500, 502, 503, 504}:
                    break
                if attempt == self.max_retries:
                    r.raise_for_status()
                try:
                    retry_after = float(r.headers.get("retry-after", 0))
                except (TypeError, ValueError):
                    pass
                if retry_after > 30:
                    r.raise_for_status()
            finally:
                self._last_call = time.time()
            time.sleep(min(30.0, max(2.0, self.min_interval_s * 2**attempt, retry_after)))

        r.raise_for_status()
        data = r.json()
        fpath.write_text(json.dumps(data), encoding="utf-8")
        return data
