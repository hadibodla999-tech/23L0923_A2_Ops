"""Strict image upload validation returning HTTP 413, 415, or 422."""

import io
from pathlib import Path

from PIL import Image

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_MIMES = {"image/jpeg", "image/png", "image/webp"}


class ValidationError(Exception):
    def __init__(self, message: str, status_code: int):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def validate_image_upload(filename: str, mimetype: str, raw_bytes: bytes, max_bytes: int) -> Image.Image:
    """Validate size (413), extension/MIME (415), and image decodability (422)."""
    if len(raw_bytes) > max_bytes:
        raise ValidationError(f"File exceeds maximum size of {max_bytes} bytes.", 413)

    ext = Path(filename or "").suffix.lower()
    if ext not in ALLOWED_EXTENSIONS or (mimetype and mimetype.lower() not in ALLOWED_MIMES):
        raise ValidationError("Unsupported file type. Allowed: JPG, PNG, WEBP.", 415)

    try:
        img = Image.open(io.BytesIO(raw_bytes))
        img.verify()
        img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        return img
    except Exception as exc:
        raise ValidationError(f"Corrupt or unreadable image: {exc}", 422) from exc
