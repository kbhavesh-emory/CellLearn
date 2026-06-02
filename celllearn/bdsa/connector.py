"""GirderClient wrapper — the single entry point for all BDSA I/O."""
from __future__ import annotations

from io import BytesIO
from typing import Any

from PIL import Image
from girder_client import GirderClient

from ..logging_utils import get_logger

log = get_logger(__name__)


class BDSAConnector:
    """Authenticated, cached access to BDSA items, annotations and pixels."""

    def __init__(self, api_url: str, api_key: str):
        self.api_url = api_url
        self.gc = GirderClient(apiUrl=api_url)
        self.gc.authenticate(apiKey=api_key)
        self._size_cache: dict[str, tuple[int, int]] = {}
        try:
            self.user = self.gc.get("user/me")["login"]
        except Exception:  # pragma: no cover
            self.user = None
        log.info("connected to %s as %s", api_url, self.user)

    @classmethod
    def from_config(cls, cfg) -> "BDSAConnector":
        return cls(cfg.bdsa.api_url, cfg.bdsa.api_key)

    # ---- items / metadata ---------------------------------------------------
    def get_item(self, item_id: str) -> dict:
        return self.gc.get(f"item/{item_id}")

    def tile_metadata(self, item_id: str) -> dict:
        return self.gc.get(f"item/{item_id}/tiles")

    def image_size(self, item_id: str) -> tuple[int, int]:
        """(sizeX, sizeY) at level 0 — from tile metadata, never item['sizeX']."""
        if item_id not in self._size_cache:
            meta = self.tile_metadata(item_id)
            self._size_cache[item_id] = (meta["sizeX"], meta["sizeY"])
        return self._size_cache[item_id]

    # ---- annotations (read) -------------------------------------------------
    def list_annotations(self, item_id: str) -> list[dict]:
        return self.gc.get("annotation", parameters={"itemId": item_id})

    def get_annotation(self, annotation_id: str) -> dict:
        return self.gc.get(f"annotation/{annotation_id}")

    # ---- pixels -------------------------------------------------------------
    def get_region(self, item_id: str, left: float, top: float, right: float,
                   bottom: float, out_w: int | None = None,
                   out_h: int | None = None) -> Image.Image:
        params: dict[str, Any] = {
            "left": int(left), "top": int(top), "right": int(right),
            "bottom": int(bottom), "encoding": "PNG", "units": "base_pixels",
        }
        if out_w:
            params["width"] = int(out_w)
        if out_h:
            params["height"] = int(out_h)
        resp = self.gc.get(f"item/{item_id}/tiles/region", parameters=params, jsonResp=False)
        data = resp.content if hasattr(resp, "content") else resp.read()
        return Image.open(BytesIO(data)).convert("RGB")

    def get_thumbnail(self, item_id: str, width: int = 2000) -> Image.Image:
        resp = self.gc.get(f"item/{item_id}/tiles/thumbnail",
                           parameters={"width": int(width), "encoding": "PNG"},
                           jsonResp=False)
        data = resp.content if hasattr(resp, "content") else resp.read()
        return Image.open(BytesIO(data)).convert("RGB")

    # ---- annotations (write) ------------------------------------------------
    def post_annotation(self, item_id: str, annotation: dict) -> dict:
        return self.gc.post("annotation", parameters={"itemId": item_id}, json=annotation)

    def delete_annotations_named(self, item_id: str, name: str) -> int:
        removed = 0
        for ann in self.list_annotations(item_id):
            if ann.get("annotation", {}).get("name") == name:
                self.gc.delete(f"annotation/{ann['_id']}")
                removed += 1
        if removed:
            log.info("deleted %d existing '%s' annotation(s) on %s", removed, name, item_id)
        return removed

    def viewer_url(self, item_id: str) -> str:
        root = self.api_url.rsplit("/api/v1", 1)[0]
        return f"{root}/histomicsui#?image={item_id}"
