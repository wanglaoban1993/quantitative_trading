"""reBAP (imbalance settlement price) from netztransparenz.de.

TODO (module D, optional): the site publishes reBAP as CSV downloads and via an
OAuth2 API (free registration). Implement `fetch_rebap(start, end)` returning
columns [ts_utc, zone, price_eur_mwh, source] and store with db.upsert(con,
"imbalance_price", df). Until then the forecast-error cost module stays disabled.
"""
from __future__ import annotations


def fetch_rebap(start: str, end: str):
    raise NotImplementedError("reBAP ingestion not implemented yet, see module docstring")
