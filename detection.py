# detection.py
import os
import sys
try:
    import torch
except Exception:
    torch = None

from PIL import Image, ImageDraw, ImageFont

class Detector:
    def __init__(self, model_path=None, verbose=True):
        self.model = None
        self.verbose = verbose

        # try load custom model if provided
        if model_path and os.path.exists(model_path) and torch is not None:
            try:
                self.model = torch.load(model_path, map_location='cpu')
                if self.verbose:
                    print("Loaded model from", model_path)
            except Exception as e:
                if self.verbose:
                    print("Failed to load custom model:", e)
                self.model = None

        # try torch.hub yolov5
        if self.model is None and torch is not None:
            try:
                self.model = torch.hub.load('ultralytics/yolov5', 'yolov5s', pretrained=True)
                if self.verbose:
                    print("Loaded yolov5s via torch.hub.")
            except Exception as e:
                if self.verbose:
                    print("torch.hub yolov5 load failed:", e)
                self.model = None

        if self.model is None and self.verbose:
            print("No detection model available. Detector will return empty results.")

    def detect(self, image_path, conf_thresh=0.25):
        """
        Returns list of detections: [{'label': str, 'conf': float, 'box': [x1,y1,x2,y2]}...]
        """
        if self.model is None:
            return []

        try:
            results = self.model(image_path)
            df = results.pandas().xyxy[0]
            out = []
            for _, row in df.iterrows():
                if float(row['confidence']) >= conf_thresh:
                    out.append({
                        'label': str(row['name']),
                        'conf': float(row['confidence']),
                        'box': [int(row['xmin']), int(row['ymin']), int(row['xmax']), int(row['ymax'])]
                    })
            return out
        except Exception as e:
            if self.verbose:
                print("Detection inference failed:", e)
            return []

    def visualize(self, image_path, detections, out_path=None):
        """
        Draw bounding boxes and labels on the image and save to out_path.
        Uses PIL. Returns out_path if successful, else None.
        """
        if out_path is None:
            dirn, name = os.path.split(image_path)
            out_path = os.path.join(dirn, "vis_" + name)

        try:
            img = Image.open(image_path).convert("RGB")
        except Exception as e:
            print("visualize: failed to open image:", e)
            return None

        draw = ImageDraw.Draw(img)
        # attempt truetype font, fallback to default
        try:
            font = ImageFont.truetype("arial.ttf", size=16)
        except Exception:
            font = ImageFont.load_default()

        # draw each detection
        for det in detections:
            box = det.get('box', [0,0,0,0])
            label = det.get('label', 'obj')
            conf = det.get('conf', 0.0)
            x1, y1, x2, y2 = box

            # draw rectangle (thickness)
            for t in range(3):
                draw.rectangle([x1-t, y1-t, x2+t, y2+t], outline=(255, 0, 0))

            # prepare label text
            text = f"{label} {conf:.2f}"
            # compute text size with robust API fallback
            try:
                # Pillow >= 8.0: textbbox
                bbox = draw.textbbox((x1, y1), text, font=font)
                text_w = bbox[2] - bbox[0]
                text_h = bbox[3] - bbox[1]
            except Exception:
                try:
                    # older Pillow: font.getsize
                    text_w, text_h = font.getsize(text)
                except Exception:
                    # final fallback
                    text_w, text_h = (len(text)*6, 12)

            # background rectangle for text
            rect_x2 = x1 + text_w + 8
            draw.rectangle([x1, y1-text_h-8, rect_x2, y1], fill=(255,0,0))
            draw.text((x1+4, y1-text_h-6), text, fill=(255,255,255), font=font)

        try:
            img.save(out_path)
            return out_path
        except Exception as e:
            print("visualize: failed to save image:", e)
            return None
