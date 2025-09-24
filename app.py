# app.py
import os
from flask import Flask, render_template, request, redirect, url_for, send_from_directory
from werkzeug.utils import secure_filename
from detection import Detector
from recommend import Recommender
from db_helper import DBHelper

UPLOAD_FOLDER = "uploaded"
ALLOWED_EXT = {"png", "jpg", "jpeg"}

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# initialize modules
detector = Detector()            # YOLO wrapper (will try to load model)
recommender = Recommender()      # feature extractor + similarity
db = DBHelper("app_data.sqlite") # simple SQLite helper

@app.route("/")
def index():
    # list sample images automatically (relative paths used for template)
    samples = []
    sdir = "sample_images"
    if os.path.exists(sdir):
        for f in os.listdir(sdir):
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                samples.append(os.path.join(sdir, f).replace("\\", "/"))
    return render_template("index.html", samples=samples)

def allowed_file(fname):
    return "." in fname and fname.rsplit(".", 1)[1].lower() in ALLOWED_EXT

# Serve files from uploaded folder (visualized images + user uploads)
@app.route("/uploads/<path:filename>")
def uploaded_file(filename):
    # Security: ensure we only serve from the upload folder
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename, as_attachment=False)

@app.route("/search", methods=["POST"])
def search():
    # handle missing file
    if 'image' not in request.files:
        return redirect(url_for('index'))

    file = request.files['image']
    if file.filename == "":
        return redirect(url_for('index'))

    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        saved_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(saved_path)
    else:
        return redirect(url_for('index'))

    # run detection
    detections = detector.detect(saved_path, conf_thresh=0.3)
    print("DEBUG: detections ->", detections)

    # create visualization image with boxes saved to uploaded/vis_<filename>
    vis_path = detector.visualize(saved_path, detections)
    if vis_path is None:
        # fallback to the original saved image if visualization failed
        vis_basename = os.path.basename(saved_path)
    else:
        vis_basename = os.path.basename(vis_path)

    # build URL that browser can load
    vis_url = url_for('uploaded_file', filename=vis_basename)

    # get recommendations (content-based)
    recs = recommender.recommend_by_image(saved_path, top_k=5)

    # log user action to sqlite
    try:
        db.log_search(filename, detections, [r['filename'] for r in recs])
    except Exception as e:
        print("DB log failed:", e)

    # render results page with visualized image URL
    return render_template("results.html",
                           query_image=vis_url,
                           detections=detections,
                           recommendations=recs)

# keep a route to serve sample files if needed (templates may link to them)
@app.route("/sample/<path:fname>")
def sample_file(fname):
    return send_from_directory(".", fname)

if __name__ == "__main__":
    # helpful startup prints
    print("Starting app. Upload folder:", app.config['UPLOAD_FOLDER'])
    if detector.model is None:
        print("NOTE: No detection model loaded. Detections will be empty until you install/load a model.")
    else:
        print("Detector model loaded:", type(detector.model))
    app.run(debug=True, host="0.0.0.0", port=5000)
