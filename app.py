"""Entry point: `python app.py` for local dev, `gunicorn app:app` in production."""

import os

from dotenv import load_dotenv

load_dotenv()

from rag_service import create_app  # noqa: E402

app = create_app()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=os.environ.get("FLASK_DEBUG") == "1")
