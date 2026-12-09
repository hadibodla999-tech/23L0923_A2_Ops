"""SQLAlchemy audit log model for VisionGuard (23L0923)."""

from datetime import UTC, datetime

from flask_sqlalchemy import SQLAlchemy

db = SQLAlchemy()


class PredictionLog(db.Model):
    __tablename__ = "prediction_logs"

    id = db.Column(db.Integer, primary_key=True)
    filename = db.Column(db.String(255), nullable=False)
    label = db.Column(db.String(32), nullable=False)
    confidence = db.Column(db.Float, nullable=False)
    inference_mode = db.Column(db.String(32), nullable=False)
    created_at = db.Column(db.DateTime, default=lambda: datetime.now(UTC), nullable=False)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "filename": self.filename,
            "label": self.label,
            "confidence": round(self.confidence, 4),
            "inference_mode": self.inference_mode,
            "created_at": self.created_at.isoformat(),
        }
