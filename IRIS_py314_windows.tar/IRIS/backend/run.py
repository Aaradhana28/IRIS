"""
IRIS Backend - run.py
Entrypoint: `python run.py`

Usage (Windows / Python 3.14):
    .\.venv\Scripts\Activate.ps1
    python run.py

Production (Linux / Docker):
    gunicorn --bind 0.0.0.0:5000 --workers 2 --timeout 120 run:app

Note: gunicorn does not run on Windows (no os.fork). Use this script or
a Windows-compatible WSGI server such as waitress for production on Windows.
"""

from dotenv import load_dotenv
load_dotenv()  # must be before create_app() so env vars are visible in Config

from app import create_app  # noqa: E402 (dotenv must load first)

app = create_app()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
