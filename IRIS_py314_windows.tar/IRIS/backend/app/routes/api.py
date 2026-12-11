"""
IRIS Backend - app/routes/api.py

REST API surface for the IRIS pipeline:
  POST /api/upload     -> store an IR image, return job_id
  POST /api/enhance     -> run enhancement pipeline on a job
  POST /api/colorize    -> run colorization on the enhanced image
  POST /api/detect      -> run object detection on the colorized image
  POST /api/evaluate    -> compute the full quality metrics report
  GET  /api/download/<job_id>/<stage> -> download a result image
  GET  /api/history     -> list past jobs
  GET  /api/settings    -> current enhancement defaults + available models
  POST /api/settings    -> update enhancement defaults
"""

from flask import Blueprint, request, jsonify, send_file, current_app
import os
import cv2

from app.config import Config
from app.core import enhancement, colorizer, detection, metrics
from app.utils.files import (
    allowed_file, save_upload, load_image_gray, save_output,
    append_history, read_history,
)
from app.utils.logger import get_logger

logger = get_logger(__name__)
api_bp = Blueprint("api", __name__, url_prefix="/api")

# in-memory per-job cache so /enhance -> /colorize -> /detect -> /evaluate
# can chain without re-uploading; falls back to disk reload if process restarts
_JOB_CACHE = {}


def _error(msg, code=400):
    logger.error(msg)
    return jsonify({"success": False, "error": msg}), code


@api_bp.route("/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        return _error("No file part in request")
    file = request.files["file"]
    if file.filename == "":
        return _error("No file selected")
    if not allowed_file(file.filename):
        return _error(f"Unsupported file type. Allowed: {sorted(Config.ALLOWED_EXTENSIONS)}")

    try:
        job_id, path = save_upload(file)
        gray = load_image_gray(path)
        _JOB_CACHE[job_id] = {"original_path": path, "original": gray}
        logger.info(f"Uploaded job {job_id} ({gray.shape[1]}x{gray.shape[0]})")
        return jsonify({
            "success": True,
            "job_id": job_id,
            "width": int(gray.shape[1]),
            "height": int(gray.shape[0]),
        })
    except Exception as e:
        return _error(f"Upload failed: {e}", 500)


@api_bp.route("/enhance", methods=["POST"])
def enhance():
    data = request.get_json(force=True, silent=True) or {}
    job_id = data.get("job_id")
    options = data.get("options", Config.ENHANCEMENT_DEFAULTS)

    if job_id not in _JOB_CACHE:
        return _error("Unknown job_id. Upload an image first.", 404)

    try:
        original = _JOB_CACHE[job_id]["original"]
        pipeline = enhancement.EnhancementPipeline(options)
        enhanced = pipeline.run(original)
        _JOB_CACHE[job_id]["enhanced"] = enhanced
        out_path = save_output(job_id, "enhanced", enhanced)
        _JOB_CACHE[job_id]["enhanced_path"] = out_path

        return jsonify({
            "success": True,
            "job_id": job_id,
            "options_applied": options,
            "download_url": f"/api/download/{job_id}/enhanced",
        })
    except Exception as e:
        return _error(f"Enhancement failed: {e}", 500)


@api_bp.route("/colorize", methods=["POST"])
def colorize():
    data = request.get_json(force=True, silent=True) or {}
    job_id = data.get("job_id")
    model_key = data.get("model", Config.DEFAULT_MODEL)

    if job_id not in _JOB_CACHE:
        return _error("Unknown job_id. Upload an image first.", 404)
    job = _JOB_CACHE[job_id]
    source = job.get("enhanced", job["original"])

    try:
        rgb, confidence = colorizer.colorize(source, model_key)
        job["colorized"] = rgb
        job["confidence"] = confidence
        job["model_used"] = model_key
        out_path = save_output(job_id, "colorized", rgb)
        job["colorized_path"] = out_path

        return jsonify({
            "success": True,
            "job_id": job_id,
            "model": model_key,
            "confidence_score": confidence,
            "download_url": f"/api/download/{job_id}/colorized",
        })
    except Exception as e:
        return _error(f"Colorization failed: {e}", 500)


@api_bp.route("/detect", methods=["POST"])
def detect():
    data = request.get_json(force=True, silent=True) or {}
    job_id = data.get("job_id")

    if job_id not in _JOB_CACHE:
        return _error("Unknown job_id. Upload an image first.", 404)
    job = _JOB_CACHE[job_id]
    if "colorized" not in job:
        return _error("Run /colorize before /detect", 400)

    try:
        gray_source = job.get("enhanced", job["original"])
        detections = detection.detect_objects(gray_source, job["colorized"])
        job["detections"] = detections
        return jsonify({"success": True, "job_id": job_id, "detections": detections,
                         "count": len(detections)})
    except Exception as e:
        return _error(f"Detection failed: {e}", 500)


@api_bp.route("/evaluate", methods=["POST"])
def evaluate():
    data = request.get_json(force=True, silent=True) or {}
    job_id = data.get("job_id")

    if job_id not in _JOB_CACHE:
        return _error("Unknown job_id. Upload an image first.", 404)
    job = _JOB_CACHE[job_id]
    if "colorized" not in job:
        return _error("Run /colorize before /evaluate", 400)

    try:
        report = metrics.full_report(
            job["original"], job.get("enhanced", job["original"]), job["colorized"]
        )
        job["report"] = report

        append_history({
            "job_id": job_id,
            "model_used": job.get("model_used"),
            "confidence_score": job.get("confidence"),
            "num_detections": len(job.get("detections", [])),
            "metrics": report,
        })

        return jsonify({"success": True, "job_id": job_id, "report": report})
    except Exception as e:
        return _error(f"Evaluation failed: {e}", 500)


@api_bp.route("/download/<job_id>/<stage>", methods=["GET"])
def download(job_id, stage):
    valid_stages = {"original", "enhanced", "colorized"}
    if stage not in valid_stages:
        return _error(f"stage must be one of {valid_stages}")

    path = os.path.join(Config.OUTPUT_DIR, f"{job_id}_{stage}.png")
    if stage == "original" and job_id in _JOB_CACHE:
        path = _JOB_CACHE[job_id]["original_path"]

    if not os.path.isfile(path):
        return _error("Result not found. Run the corresponding pipeline step first.", 404)
    return send_file(path, as_attachment=True)


@api_bp.route("/history", methods=["GET"])
def history():
    return jsonify({"success": True, "history": read_history()})


@api_bp.route("/settings", methods=["GET"])
def get_settings():
    return jsonify({
        "success": True,
        "enhancement_defaults": Config.ENHANCEMENT_DEFAULTS,
        "available_models": colorizer.list_models(),
        "detection_classes": Config.DETECTION_CLASSES,
        "device": Config.DEVICE,
    })


@api_bp.route("/settings", methods=["POST"])
def update_settings():
    data = request.get_json(force=True, silent=True) or {}
    updates = data.get("enhancement_defaults", {})
    Config.ENHANCEMENT_DEFAULTS.update(updates)
    logger.info(f"Updated enhancement defaults: {Config.ENHANCEMENT_DEFAULTS}")
    return jsonify({"success": True, "enhancement_defaults": Config.ENHANCEMENT_DEFAULTS})
