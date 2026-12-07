"""Run the exact same Flask app locally, without Vercel.

Usage:
    pip install -r requirements.txt
    python local_run.py
Then open http://127.0.0.1:5000 in your browser.
"""

from main import app

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
