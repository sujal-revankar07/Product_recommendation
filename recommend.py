# recommend.py
import os
import numpy as np
from PIL import Image
from sklearn.metrics.pairwise import cosine_similarity
from glob import glob

DATA_DIR = "sample_images"  # replace with dataset folder when available

def calc_color_hist_pil(image_path, size=(224,224), bins=(8,8,8)):
    try:
        img = Image.open(image_path).convert("RGB")
        img = img.resize(size)
        arr = np.array(img)
    except Exception:
        return np.zeros(sum(bins))
    # compute 3D color histogram
    hist, _ = np.histogramdd(arr.reshape(-1,3), bins=bins, range=[(0,256),(0,256),(0,256)])
    hist = hist.flatten().astype('float32')
    if hist.sum() > 0:
        hist /= hist.sum()
    return hist

class Recommender:
    def __init__(self, data_dir=DATA_DIR):
        self.data_dir = data_dir
        self.index = []
        self.features = []
        os.makedirs(self.data_dir, exist_ok=True)
        self._build_index()

    def _build_index(self):
        files = glob(os.path.join(self.data_dir, "*"))
        for f in files:
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                self.index.append(f)
                self.features.append(calc_color_hist_pil(f))
        if len(self.features) > 0:
            self.features = np.vstack(self.features)
        else:
            # default empty array of correct width
            self.features = np.zeros((0, 8*8*8))

    def recommend_by_image(self, query_path, top_k=5):
        qf = calc_color_hist_pil(query_path).reshape(1,-1)
        if self.features.shape[0] == 0:
            return []
        sims = cosine_similarity(qf, self.features)[0]
        idxs = np.argsort(-sims)[:top_k]
        results = []
        for ix in idxs:
            results.append({
                'filename': self.index[ix],
                'score': float(sims[ix])
            })
        return results
