"""Flask routes for VisionGuard by Abdul Hadi (23L0923)."""

from flask import Blueprint, current_app, jsonify, render_template, request
from sqlalchemy import text

from app.inference import get_model_metadata, predict_local, predict_remote
from app.models import PredictionLog, db
from app.validation import ValidationError, validate_image_upload

bp = Blueprint("main", __name__)


@bp.route("/", methods=["GET"])
def index():
    logs = PredictionLog.query.order_by(PredictionLog.created_at.desc()).limit(25).all()
    return render_template("index.html", logs=logs, mode=current_app.config["INFERENCE_MODE"])


@bp.route("/health", methods=["GET"])
def health():
    try:
        db.session.execute(text("SELECT 1"))
        db_ok = True
    except Exception:
        db_ok = False
    meta = get_model_metadata()
    status_code = 200 if db_ok else 503
    return jsonify({
        "status": "healthy" if db_ok else "degraded",
        "student": "Abdul Hadi - 23L0923",
        "roll_number": "23L0923",
        "model_version": meta.get("champion_run_name", "unknown"),
        "backbone": meta.get("backbone", "EfficientNetB0"),
        "optimal_threshold": round(float(meta.get("optimal_threshold", 0.5)), 4),
        "inference_mode": current_app.config["INFERENCE_MODE"],
        "database": "connected" if db_ok else "error",
    }), status_code


@bp.route("/predict", methods=["POST"])
def predict():
    expected_key = current_app.config.get("API_KEY", "")
    if expected_key:
        provided_key = request.headers.get("X-API-Key", "")
        if provided_key != expected_key:
            return jsonify({"error": "Unauthorized: invalid or missing X-API-Key"}), 401

    if "file" not in request.files:
        return jsonify({"error": "No file part in request"}), 400

    file = request.files["file"]
    raw_bytes = file.read()
    try:
        img = validate_image_upload(
            filename=file.filename or "",
            mimetype=file.mimetype or "",
            raw_bytes=raw_bytes,
            max_bytes=current_app.config["MAX_UPLOAD_BYTES"],
        )
    except ValidationError as err:
        return jsonify({"error": err.message}), err.status_code

    mode = current_app.config["INFERENCE_MODE"]
    if mode == "remote":
        label, confidence = predict_remote(
            raw_bytes,
            file.filename or "upload.jpg",
            current_app.config["HF_API_URL"],
            current_app.config["HF_API_KEY"],
        )
    else:
        label, confidence = predict_local(img)

    entry = PredictionLog(
        filename=file.filename or "upload.jpg",
        label=label,
        confidence=confidence,
        inference_mode=mode,
    )
    db.session.add(entry)
    db.session.commit()

    return jsonify(entry.to_dict()), 200


@bp.route("/history", methods=["GET"])
def history():
    logs = PredictionLog.query.order_by(PredictionLog.created_at.desc()).limit(50).all()
    return jsonify([log.to_dict() for log in logs]), 200
