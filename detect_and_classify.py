import cv2
import numpy as np
import tensorflow as tf
from ultralytics import YOLO
import os

# --- Import new pipeline helpers ---
from pipeline.prediction_buffer import PredictionBuffer
from pipeline.majority_logic import decide_ad
from pipeline.ad_display import save_snapshot, show_ad

# -------------------------------
# Load YOLOv8 face detector
# -------------------------------
yolo_model = YOLO("yolov8n-face.pt")

# -------------------------------
# Load classifier model
# -------------------------------
classifier = tf.keras.models.load_model("classifier/age_gender_model.h5")

# -------------------------------
# Class labels
# -------------------------------
classes = [
    "male_0_20", "male_21_35", "male_36_50", "male_50+",
    "female_0_20", "female_21_35", "female_36_50", "female_50+"
]

# -------------------------------
# Ads mapping (videos)
# -------------------------------
ads_dir = "ads"
ads = {cls: os.path.join(ads_dir, f"{cls}.mp4") for cls in classes}
ads["common"] = os.path.join(ads_dir, "common.mp4")  # fallback ad

# -------------------------------
# Prediction Buffer (15s window)
# -------------------------------
buffer = PredictionBuffer(duration=15)

# -------------------------------
# Webcam
# -------------------------------
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Error: Could not open webcam.")
    exit()

print("✅ Press 'q' to quit.")

# Current ad player
ad_player = None
current_ad = None

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Error: Could not read webcam frame.")
        break

    # YOLO face detection
    results = yolo_model(frame, verbose=False)

    detected_label = None

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)

            # Crop face
            face = frame[y1:y2, x1:x2]
            if face.size == 0:
                continue

            # Preprocess
            face_resized = cv2.resize(face, (128, 128))
            face_norm = face_resized / 255.0
            face_input = np.expand_dims(face_norm, axis=0)

            # Predict age-gender
            preds = classifier.predict(face_input, verbose=0)
            label = classes[np.argmax(preds)]
            confidence = np.max(preds)

            # Draw box + label
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"{label} ({confidence:.2f})",
                        (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 255, 0), 2)

            detected_label = label

            # Add prediction to buffer
            buffer.add_prediction(label.split("_")[1] if "_" in label else label,
                                  label.split("_")[0] if "_" in label else "unknown")

    # --- Majority Logic every 15s ---
    if buffer.is_time_up():
        preds = buffer.get_predictions()
        ad_path = decide_ad(preds)

        # If result is a label (e.g. "male_21_35"), map to ad video
        if ad_path.endswith(".jpg") or ad_path.endswith(".png"):
            # Convert to video path if available
            label_key = os.path.splitext(os.path.basename(ad_path))[0]
            ad_path = ads.get(label_key, ads["common"])
        else:
            ad_path = ads.get(os.path.splitext(os.path.basename(ad_path))[0], ads["common"])

        # Save snapshot of frame
        save_snapshot(frame, "snapshot.jpg")

        # Show final ad (video)
        if ad_path and os.path.exists(ad_path):
            if ad_player:
                ad_player.release()
            ad_player = cv2.VideoCapture(ad_path)
            current_ad = ad_path

        buffer.reset()

    # --- Play current ad video if available ---
    if ad_player:
        ret_ad, ad_frame = ad_player.read()
        if not ret_ad:  # restart video loop
            ad_player.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret_ad, ad_frame = ad_player.read()
        if ret_ad:
            ad_frame = cv2.resize(ad_frame, (400, 400))
            cv2.imshow("Ad Display", ad_frame)

    # Show webcam
    cv2.imshow("Age-Gender Prediction", frame)

    # Exit key
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
if ad_player:
    ad_player.release()
cv2.destroyAllWindows()
