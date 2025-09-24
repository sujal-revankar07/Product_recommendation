# Assessment App (YOLO + Simple Recommender)

## Setup
1. Install requirements: `pip install -r requirements.txt`
2. Run app: `python app.py`
3. Open [http://127.0.0.1:5000](http://127.0.0.1:5000) in your browser.

- Uses pretrained YOLOv5s if available.
- Works without dataset (falls back to sample images).
- Logs searches in SQLite (app_data.sqlite).
