"""
IRIS Backend - app/__init__.py
Flask application factory.
"""

from flask import Flask, jsonify
from flask_cors import CORS

from app.config import Config
from app.utils.logger import get_logger

logger = get_logger(__name__)


def create_app():
    app = Flask(__name__)
    app.config.from_object(Config)
    CORS(app)  # allow the React/Vite dev server to call the API

    from app.routes.api import api_bp
    app.register_blueprint(api_bp)

    @app.route("/api/health", methods=["GET"])
    def health():
        return jsonify({"success": True, "service": "IRIS Backend", "status": "healthy",
                         "device": Config.DEVICE})

    @app.errorhandler(413)
    def too_large(e):
        return jsonify({"success": False, "error": "File too large (max 25MB)"}), 413

    @app.errorhandler(404)
    def not_found(e):
        return jsonify({"success": False, "error": "Endpoint not found"}), 404

    @app.errorhandler(500)
    def server_error(e):
        logger.exception("Unhandled server error")
        return jsonify({"success": False, "error": "Internal server error"}), 500

    logger.info(f"IRIS backend initialized on device: {Config.DEVICE}")
    return app
