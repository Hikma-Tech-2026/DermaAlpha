"""
utils/photo_store.py — Skin photos kept for before/after comparison.

Photos are saved only when the patient agrees. They live on this machine as
resized JPEGs: <root>/<patient_id>/<encounter_id>.jpg
"""

import base64
import os
import re
from pathlib import Path
from typing import Optional

# IDs become file names, so reject anything that could escape the photo folder
_SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]*")
_JPEG_PREFIX = "data:image/jpeg;base64,"


class PhotoStore:
    def __init__(self, root: Path):
        self.root = Path(root).expanduser()

    def _path(self, patient_id: str, encounter_id: str) -> Path:
        for value in (patient_id, encounter_id):
            if not _SAFE_ID.fullmatch(value or ""):
                raise ValueError(f"Invalid ID for photo storage: {value!r}")
        return self.root / patient_id / f"{encounter_id}.jpg"

    def save(self, patient_id: str, encounter_id: str, data_uri: str) -> None:
        """Save a JPEG data URI, as produced by load_and_encode_image()."""
        if not data_uri.startswith(_JPEG_PREFIX):
            raise ValueError("Expected a JPEG data URI")
        path = self._path(patient_id, encounter_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Write to a temporary name first so a crash can't leave half a photo behind
        partial = path.with_suffix(".part")
        partial.write_bytes(base64.b64decode(data_uri[len(_JPEG_PREFIX):]))
        os.replace(partial, path)

    def load(self, patient_id: str, encounter_id: str) -> Optional[str]:
        """Return the saved photo as a data URI, or None if there isn't one."""
        try:
            raw = self._path(patient_id, encounter_id).read_bytes()
        except (ValueError, FileNotFoundError):
            return None
        return _JPEG_PREFIX + base64.b64encode(raw).decode("ascii")
