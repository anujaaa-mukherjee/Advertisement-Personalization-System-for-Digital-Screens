# ads_system.py  -- updated complete file (copy exactly)

import os
import time
import threading
import cv2
import numpy as np
import tensorflow as tf
from ultralytics import YOLO

from pipeline.prediction_buffer import PredictionBuffer
from pipeline.majority_logic import get_majority_class

# -------------------------
# AdPlaylist: background player that cycles a playlist of videos
# -------------------------
class AdPlaylist:
    def __init__(self, resize_to=(400, 400)):
        self.playlist = []
        self.idx = 0
        self.lock = threading.Lock()
        self.current_frame = None
        self.running = False
        self.thread = None
        self.resize_to = resize_to

    def start(self, playlist):
        """
        Start playing the provided playlist (list of file paths).
        Stops any previous playlist and starts this one in a background thread.
        """
        self.stop()
        if not playlist:
            return
        # keep only existing files
        playlist = [p for p in playlist if os.path.exists(p)]
        if not playlist:
            return
        self.playlist = playlist
        self.idx = 0
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while self.running:
            try:
                path = self.playlist[self.idx]
            except Exception:
                break

            cap = cv2.VideoCapture(path)
            if not cap.isOpened():
                # skip this file
                self.idx = (self.idx + 1) % len(self.playlist)
                continue

            while self.running and cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                # optional resize
                if self.resize_to and frame is not None:
                    try:
                        frame = cv2.resize(frame, self.resize_to)
                    except Exception:
                        pass
                with self.lock:
                    self.current_frame = frame.copy() if frame is not None else None
                # small sleep to avoid busy-looping (we don't use cv2.waitKey here)
                time.sleep(1/30)
            cap.release()

            # move to next video (loop playlist)
            self.idx = (self.idx + 1) % len(self.playlist)

    def get_frame(self):
        with self.lock:
            if self.current_frame is None:
                return None
            return self.current_frame.copy()

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=1.0)
        self.thread = None
        with self.lock:
            self.current_frame = None
        self.playlist = []
        self.idx = 0

# -------------------------
# Helper: find model files automatically or fail with clear message
# -------------------------
def find_yolo_weights(preferred="yolov8n-face.pt"):
    if os.path.exists(preferred):
        return preferred
    # search for any .pt file in current directory
    for f in os.listdir("."):
        if f.endswith(".pt"):
            return f
    print("ERROR: No YOLO weights (.pt) found. Place yolov8n-face.pt or another .pt in this folder.")
    return None

def find_classifier_model(folder="classifier"):
    if not os.path.isdir(folder):
        return None
    for f in os.listdir(folder):
        if f.endswith(".h5") or f.endswith(".hdf5"):
            return os.path.join(folder, f)
    return None

# -------------------------
# Loading models
# -------------------------
print("Loading models...")

yolo_weight = find_yolo_weights("yolov8n-face.pt")
if yolo_weight is None:
    raise SystemExit("YOLO weights not found. Put a .pt file (e.g. yolov8n-face.pt) in the project directory.")

print(f"Loading YOLO model from: {yolo_weight}")
yolo_model = YOLO(yolo_weight)

classifier_path = find_classifier_model("classifier")
if classifier_path is None:
    print("ERROR: No Keras .h5 classifier found inside 'classifier/' directory.")
    print("Please put your age/gender classifier (e.g. age_gender_model.h5) inside classifier/ and re-run.")
    raise SystemExit("Classifier model not found.")

print(f"Loading classifier model from: {classifier_path}")
classifier = tf.keras.models.load_model(classifier_path)
print("Models loaded.")

# -------------------------
# labels used by your classifier (adjust if your model has different mapping)
# -------------------------
classes = [
    "male_0_20", "male_21_35", "male_36_50", "male_50+",
    "female_0_20", "female_21_35", "female_36_50", "female_50+"
]

# -------------------------
# Build ad playlists (search both subfolders and filename prefixes)
# Directory structure recommended:
# ads/female_majority/*.mp4
# ads/male_majority/*.mp4
# ads/common/*.mp4   (optional fallback)
# -------------------------
ads_dir = "ads"

def gather_ads(category):
    """Return sorted list of video files for a category"""
    # Prefer subfolder
    sub = os.path.join(ads_dir, category)
    exts = (".mp4", ".avi", ".mov", ".mkv")
    files = []
    if os.path.isdir(sub):
        files = [os.path.join(sub, f) for f in sorted(os.listdir(sub)) if f.lower().endswith(exts)]
    else:
        # fallback: files in ads/ starting with prefix e.g., female_majority_1.mp4
        files = [os.path.join(ads_dir, f) for f in sorted(os.listdir(ads_dir)) if f.lower().startswith(category) and f.lower().endswith(exts)]
    return files

playlists = {
    "female_majority": gather_ads("female_majority"),
    "male_majority": gather_ads("male_majority"),
    "common": gather_ads("common")
}

print("Ad playlists found:")
for k, v in playlists.items():
    print(f"  {k}: {len(v)} files")

# if no female/male ads found, warn but still continue (common ads may be used)
if not playlists["female_majority"]:
    print("Warning: no female_majority ads found (put mp4s in ads/female_majority/).")
if not playlists["male_majority"]:
    print("Warning: no male_majority ads found (put mp4s in ads/male_majority/).")

# -------------------------
# Utils
# -------------------------
buffer = PredictionBuffer(max_seconds=3)  # collect predictions
ad_player = AdPlaylist(resize_to=(480, 360))  # ad display helper
current_group = None
ad_switch_cooldown = 2.5  # seconds between switching playlists
last_switch = 0.0

# -------------------------
# Webcam setup
# -------------------------
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise SystemExit("Webcam not found. Make sure a camera is connected.")

print("✅ Running... Press 'q' to quit.")

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Warning: failed to read frame from webcam.")
            break

        preds_this_frame = []

        # Detect faces with YOLO
        results = yolo_model(frame, verbose=False)
        for r in results:
            for box in r.boxes:
                # get bbox coords safely
                coords = box.xyxy[0].cpu().numpy().astype(int)
                x1, y1, x2, y2 = coords.clip(min=0)
                # clip to frame boundaries
                x1 = max(0, min(x1, frame.shape[1]-1))
                x2 = max(0, min(x2, frame.shape[1]-1))
                y1 = max(0, min(y1, frame.shape[0]-1))
                y2 = max(0, min(y2, frame.shape[0]-1))
                face = frame[y1:y2, x1:x2]
                if face is None or face.size == 0:
                    continue

                # classifier expects same preprocessing used during training
                face_resized = cv2.resize(face, (128, 128))
                face_norm = face_resized.astype("float32") / 255.0
                face_input = np.expand_dims(face_norm, axis=0)

                preds = classifier.predict(face_input, verbose=0)
                label_idx = int(np.argmax(preds))
                label = classes[label_idx] if label_idx < len(classes) else None
                confidence = float(np.max(preds))

                if label:
                    preds_this_frame.append(label)

                # draw on webcam
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
                cv2.putText(frame, f"{label} ({confidence:.2f})", (x1, max(10, y1-10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)

        # update buffer with per-face preds
        for p in preds_this_frame:
            buffer.add_prediction(p)

        # get majority class from buffer (returns e.g. "female_21_35" or "male_36_50")
        detected_label = get_majority_class(buffer.get_all())

        # Map to group (male_majority / female_majority) or None
        group = None
        if detected_label:
            if detected_label.startswith("female_"):
                group = "female_majority"
            elif detected_label.startswith("male_"):
                group = "male_majority"

        # Decide switching playlists with cooldown
        now = time.time()
        if group is not None and group != current_group and (now - last_switch) > ad_switch_cooldown:
            # if there are ads for this group, start playlist
            playlist = playlists.get(group, [])
            if playlist:
                print(f"▶ Switching to playlist: {group} ({len(playlist)} files). Starting {playlist[0]}")
                ad_player.start(playlist)
                current_group = group
                last_switch = now
            else:
                # no group playlist, fallback to common if available
                common_pl = playlists.get("common", [])
                if common_pl:
                    print("▶ No group playlist found; using common playlist.")
                    ad_player.start(common_pl)
                    current_group = "common"
                    last_switch = now
        # If there is no group (tie or no faces), optionally start common if nothing playing
        if group is None:
            # if ad player is not running but common exists, we can show common
            if not ad_player.running and playlists.get("common"):
                ad_player.start(playlists["common"])
                current_group = "common"
                last_switch = now

        # Show webcam
        cv2.imshow("Webcam Feed", frame)

        # Show ad (if playing)
        ad_frame = ad_player.get_frame()
        if ad_frame is not None:
            cv2.imshow("Advertisement", ad_frame)
        else:
            # if ad window existed earlier, keep it empty or close it (we'll not explicitly destroy window here)
            # you can choose to destroy window if you prefer: cv2.destroyWindow("Advertisement")
            pass

        # quit key
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    cap.release()
    ad_player.stop()
    cv2.destroyAllWindows()
    print("Clean exit.")
