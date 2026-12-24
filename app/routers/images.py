"""Image upload validation"""

import cv2
import numpy as np
from fastapi import HTTPException, UploadFile
from PIL import Image

MAX_BYTES = 16 * 1024 * 1024
MAX_PIXELS = 20_000_000


def read_image(file: UploadFile) -> np.ndarray:
    if file.size is not None and file.size > MAX_BYTES:
        raise HTTPException(413, "Image exceeds 16 MiB")
    try:
        # Check dimensions before allocating the full image in OpenCV.
        with Image.open(file.file, formats=("JPEG", "PNG")) as header:
            if header.width * header.height > MAX_PIXELS:
                raise HTTPException(413, "Image exceeds 20 megapixels")
        file.file.seek(0)
        data = np.frombuffer(file.file.read(), dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Image.DecompressionBombError as exc:
        raise HTTPException(413, "Image exceeds 20 megapixels") from exc
    except (OSError, ValueError, cv2.error) as exc:
        raise HTTPException(400, "Invalid JPEG or PNG image") from exc
    if image is None:
        raise HTTPException(400, "Invalid JPEG or PNG image")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
