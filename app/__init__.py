"""VisionGuard Flask Application Factory — Abdul Hadi (23L0923)."""

import os

from flask import Flask

from app.models import db


def create_app(test_config: dict | None = None) -> Flask:
    app = Flask(__name__)
    app.config["SQLALCHEMY_DATABASE_URI"] = os.getenv("DATABASE_URL", "sqlite:///visionguard_23L0923.db")
    app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
    app.config["MAX_UPLOAD_BYTES"] = int(os.getenv("MAX_UPLOAD_BYTES", str(5 * 1024 * 1024)))  # 5 MB
    app.config["INFERENCE_MODE"] = os.getenv("INFERENCE_MODE", "local")
    app.config["HF_API_URL"] = os.getenv("HF_API_URL", "https://hadibodla-visionguard.hf.space/predict")
    app.config["HF_API_KEY"] = os.getenv("HF_API_KEY", "")
    app.config["API_KEY"] = os.getenv("API_KEY", "")

    if test_config:
        app.config.update(test_config)

    db.init_app(app)
    with app.app_context():
        db.create_all()

    from app.routes import bp
    app.register_blueprint(bp)
    return app
