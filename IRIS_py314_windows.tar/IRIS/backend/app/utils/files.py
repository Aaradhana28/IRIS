"""
IRIS Backend - app/utils/files.py
Safe file I/O helpers shared by all routes.
"""

import os
import uuid
import json
import time
import cv2
import numpy as np
from werkzeug.utils import secure_filename

from app.config import Config

HISTORY_FILE = os.path.join(Config.OUTPUT_DIR, "history.json")


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in Config.ALLOWED_EXTENSIONS


def new_job_id() -> str:
    return uuid.uuid4().hex[:12]


def save_upload(file_storage) -> tuple[str, str]:
    filename = secure_filename(file_storage.filename)
    job_id = new_job_id()
    ext = filename.rsplit(".", 1)[1].lower()
    saved_name = f"{job_id}.{ext}"
    path = os.path.join(Config.UPLOAD_DIR, saved_name)
    file_storage.save(path)
    return job_id, path


def load_image_gray(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Could not read image at {path}")
    return img


def save_output(job_id: str, suffix: str, img: np.ndarray) -> str:
    filename = f"{job_id}_{suffix}.png"
    path = os.path.join(Config.OUTPUT_DIR, filename)
    if img.ndim == 3:
        cv2.imwrite(path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    else:
        cv2.imwrite(path, img)
    return path


def append_history(record: dict) -> None:
    history = read_history()
    record["timestamp"] = time.time()
    history.insert(0, record)
    history = history[:200]
    with open(HISTORY_FILE, "w") as f:
        json.dump(history, f, indent=2)


def read_history() -> list:
    if not os.path.isfile(HISTORY_FILE):
        return []
    with open(HISTORY_FILE) as f:
        try:
            return json.load(f)
        except json.JSONDecodeError:
            return []
