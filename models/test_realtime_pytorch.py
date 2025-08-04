# test_realtime_pytorch.py (High Performance PyTorch Version)

import cv2
import numpy as np
import pickle
import torch
from facenet_pytorch import MTCNN, InceptionResnetV1
from PIL import Image
import time

# --- การตั้งค่าประสิทธิภาพ ---
DETECTION_INTERVAL = 9 # ตรวจจับใบหน้าใหม่ทุกๆ ? เฟรม

# --- การตั้งค่าโมเดล ---
SVM_MODEL_PATH = 'models/svm_model_pytorch.pkl'
LABEL_ENCODER_PATH = 'models/label_encoder_pytorch.pkl'
REQUIRED_SIZE = (160, 160)
CONFIDENCE_THRESHOLD = 0.92

# --- 1. โหลดโมเดลทั้งหมด ---
print("Loading models, please wait...")

# ตั้งค่า Device ให้ใช้ GPU
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print(f'Running on device: {device}')

# โหลด MTCNN ของ PyTorch
mtcnn = MTCNN(keep_all=False, min_face_size=50, device=device)

# โหลด InceptionResnetV1 (FaceNet) ของ PyTorch
resnet = InceptionResnetV1(pretrained='vggface2', device=device).eval()

# โหลดโมเดล SVM และ Label Encoder ที่เทรนไว้
try:
    with open(SVM_MODEL_PATH, 'rb') as f:
        svm_model = pickle.load(f)
    with open(LABEL_ENCODER_PATH, 'rb') as f:
        label_encoder = pickle.load(f)
except FileNotFoundError:
    print("SVM model or Label Encoder not found. Please run train_model_pytorch.py first.")
    exit()

print("All models loaded successfully!")

# --- เริ่มต้นตัวแปรสำหรับเรียลไทม์ ---
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open camera.")
    exit()

prev_frame_time = 0
frame_count = 0
trackers = []
tracked_labels = []

print("\nStarting real-time recognition...")
print("Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    
    # --- ตรวจจับใหม่ หรือ ติดตามของเก่า? ---
    if frame_count % DETECTION_INTERVAL == 0:
        
        # --- 1. ขั้นตอนการตรวจจับ (Detection) ด้วย PyTorch ---
        # แปลง frame เป็น PIL Image
        frame_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        
        # ใช้ MTCNN ตรวจจับใบหน้า
        # mtcnn.detect จะคืนค่า boxes และ probabilities
        boxes, _ = mtcnn.detect(frame_pil)

        trackers = []
        tracked_labels = []

        if boxes is not None:
            for box in boxes:
                x1, y1, x2, y2 = [int(b) for b in box]
                
                # ตัดภาพใบหน้า (PIL Image)
                face_pil = frame_pil.crop((x1, y1, x2, y2))
                
                if face_pil.width == 0 or face_pil.height == 0: continue

                # --- สกัด Embedding และ ทำนายผล ---
                # 1. ปรับขนาดภาพ
                face_resized = face_pil.resize(REQUIRED_SIZE)
                
                # 2. เตรียม Tensor สำหรับ PyTorch
                face_np = np.array(face_resized, dtype=np.float32) / 255.0
                face_tensor_ready = torch.from_numpy(np.transpose(face_np, (2, 0, 1))).unsqueeze(0).to(device)

                # 3. สกัด embedding
                with torch.no_grad():
                    embedding = resnet(face_tensor_ready)
                
                embedding_np = embedding.cpu().numpy()
                
                # 4. ทำนายด้วย SVM
                probabilities = svm_model.predict_proba(embedding_np)[0]
                pred_idx = np.argmax(probabilities)
                confidence = probabilities[pred_idx]

                # --- เตรียมข้อความสำหรับแสดงผล ---
                if confidence >= CONFIDENCE_THRESHOLD:
                    pred_label = label_encoder.inverse_transform([pred_idx])[0]
                    display_text = f"{pred_label} ({confidence:.2%})"
                    text_color = (0, 255, 0)
                else:
                    display_text = "Unknown"
                    text_color = (0, 0, 255)

                # --- สร้าง Tracker ---
                tracker = cv2.TrackerKCF_create()
                tracker.init(frame, (x1, y1, x2-x1, y2-y1)) # Tracker ต้องการ (x, y, w, h)
                trackers.append(tracker)
                tracked_labels.append((display_text, text_color))

    else:
        # --- 2. ขั้นตอนการติดตาม (Tracking) ---
        for i, tracker in enumerate(trackers):
            success, bbox = tracker.update(frame)
            if success:
                x, y, w, h = [int(v) for v in bbox]
                display_text, text_color = tracked_labels[i]
                cv2.rectangle(frame, (x, y), (x+w, y+h), text_color, 2)
                cv2.putText(frame, display_text, (x, y - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, text_color, 2)

    # --- การคำนวณและแสดงผล FPS ---
    next_frame_time = time.time()
    time_diff = next_frame_time - prev_frame_time
    fps = 0
    if time_diff > 0:
        fps = 1 / time_diff
    prev_frame_time = next_frame_time
    fps_text = f"FPS: {fps:.2f}"
    cv2.putText(frame, fps_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
    
    cv2.imshow('Real-time Face Recognition (PyTorch + GPU)', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

print("Closing application...")
cap.release()
cv2.destroyAllWindows()