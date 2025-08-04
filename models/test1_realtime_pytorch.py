# test_realtime_pytorch.py (Final Stabilized Version)

import cv2
import numpy as np
import pickle
import torch
from facenet_pytorch import MTCNN, InceptionResnetV1
from PIL import Image
import time
from collections import deque, Counter

# --- ฟังก์ชันเสริม: สำหรับตรวจสอบ GPU Memory ---
def print_gpu_memory():
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated(0) / 1024**2
        cached = torch.cuda.memory_reserved(0) / 1024**2
        print(f"GPU Memory: {allocated:.2f} MB Allocated / {cached:.2f} MB Cached")

# --- การตั้งค่าประสิทธิภาพและ Buffer ---
DETECTION_INTERVAL = 10 # << เพิ่ม Interval เพื่อลดภาระ
BUFFER_SIZE = 15
CONSISTENCY_THRESHOLD = 0.6
IOU_MATCH_THRESHOLD = 0.4

# --- การตั้งค่าโมเดล ---
SVM_MODEL_PATH = 'models/svm_model_pytorch.pkl'
LABEL_ENCODER_PATH = 'models/label_encoder_pytorch.pkl'
REQUIRED_SIZE = (160, 160)
CONFIDENCE_THRESHOLD = 0.85

# --- 1. โหลดโมเดลทั้งหมด ---
print("Loading models, please wait...")
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print(f'Running on device: {device}')
mtcnn = MTCNN(keep_all=True, min_face_size=50, device=device)
resnet = InceptionResnetV1(pretrained='vggface2', device=device).eval()
svm_model = pickle.load(open(SVM_MODEL_PATH, 'rb'))
label_encoder = pickle.load(open(LABEL_ENCODER_PATH, 'rb'))
print("All models loaded successfully!")
print_gpu_memory() # พิมพ์สถานะ memory หลังโหลดโมเดล

# --- (ฟังก์ชัน iou เหมือนเดิม) ---
def iou(boxA, boxB):
    # ... (โค้ดฟังก์ชัน iou เดิม) ...
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    return interArea / float(boxAArea + boxBArea - interArea)


# --- เริ่มต้นตัวแปรสำหรับเรียลไทม์ ---
cap = cv2.VideoCapture(0)
prev_frame_time = 0
frame_count = 0
tracked_people = {}
next_person_id = 0

print("\nStarting real-time recognition...")
print("Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret: break

    frame_count += 1
    
    if frame_count % DETECTION_INTERVAL == 0:
        # ... (โค้ดส่วน Detection ทั้งหมดเหมือนเดิม จนถึงบรรทัด tracker.init) ...
        # --- (คัดลอกส่วน Detection เดิมมาวางที่นี่) ---
        frame_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        boxes, _ = mtcnn.detect(frame_pil)
        
        current_detections = []
        if boxes is not None:
            for box in boxes:
                x1, y1, x2, y2 = [int(b) for b in box]
                face_pil = frame_pil.crop((x1, y1, x2, y2))
                if face_pil.width == 0 or face_pil.height == 0: continue
                
                face_resized = face_pil.resize(REQUIRED_SIZE)
                face_np = np.array(face_resized, dtype=np.float32) / 255.0
                face_tensor_ready = torch.from_numpy(np.transpose(face_np, (2, 0, 1))).unsqueeze(0).to(device)
                
                with torch.no_grad():
                    embedding = resnet(face_tensor_ready)
                embedding_np = embedding.cpu().numpy()
                
                probabilities = svm_model.predict_proba(embedding_np)[0]
                pred_idx = np.argmax(probabilities)
                confidence = probabilities[pred_idx]
                
                initial_label = "Unknown"
                if confidence >= CONFIDENCE_THRESHOLD:
                    initial_label = label_encoder.inverse_transform([pred_idx])[0]
                
                current_detections.append({'bbox': box, 'label': initial_label})

        unmatched_detections = list(range(len(current_detections)))
        matched_trackers = []

        for person_id, person_data in tracked_people.items():
            best_match_idx = -1
            max_iou = IOU_MATCH_THRESHOLD
            for i in unmatched_detections:
                current_iou = iou(person_data['bbox'], current_detections[i]['bbox'])
                if current_iou > max_iou:
                    max_iou = current_iou
                    best_match_idx = i
            
            if best_match_idx != -1:
                detection = current_detections[best_match_idx]
                person_data['buffer'].append(detection['label'])
                person_data['bbox'] = detection['bbox']
                
                x1_t, y1_t, x2_t, y2_t = [int(b) for b in detection['bbox']]
                person_data['tracker'].init(frame, (x1_t, y1_t, x2_t - x1_t, y2_t - y1_t))
                
                unmatched_detections.remove(best_match_idx)
                matched_trackers.append(person_id)

        ids_to_remove = set(tracked_people.keys()) - set(matched_trackers)
        for person_id in ids_to_remove:
            del tracked_people[person_id]
            
        for i in unmatched_detections:
            detection = current_detections[i]
            x1_t, y1_t, x2_t, y2_t = [int(b) for b in detection['bbox']]

            # << ปรับปรุง #2: เปลี่ยนไปใช้ Tracker ที่เสถียรกว่า >>
            tracker = cv2.TrackerCSRT_create() 
            tracker.init(frame, (x1_t, y1_t, x2_t - x1_t, y2_t - y1_t))

            tracked_people[next_person_id] = {
                'tracker': tracker,
                'buffer': deque([detection['label']], maxlen=BUFFER_SIZE),
                'final_label': 'Processing...',
                'bbox': detection['bbox']
            }
            next_person_id += 1

        for person_id, person_data in tracked_people.items():
            vote = Counter(person_data['buffer'])
            if vote:
                most_common_label, count = vote.most_common(1)[0]
                if count / len(person_data['buffer']) >= CONSISTENCY_THRESHOLD:
                    person_data['final_label'] = most_common_label
                else:
                    person_data['final_label'] = 'Processing...'

        # << ปรับปรุง #1: จัดการ GPU Memory >>
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            # << ปรับปรุง #3: พิมพ์สถานะ memory เพื่อวินิจฉัย >>
            print_gpu_memory() # เปิดใช้งานบรรทัดนี้เพื่อดู memory leak

    # --- (โค้ดส่วน Tracking Phase ที่มี try-except และส่วนวาดผลลัพธ์ เหมือนเดิมทุกประการ) ---
    else:
        ids_to_remove_on_fail = [] 
        for person_id, person_data in tracked_people.items():
            try:
                success, bbox = person_data['tracker'].update(frame)
                if success:
                    x, y, w, h = [int(v) for v in bbox]
                    person_data['bbox'] = (x, y, x+w, y+h)
                else:
                    ids_to_remove_on_fail.append(person_id)
            except cv2.error:
                ids_to_remove_on_fail.append(person_id)
                continue
        if ids_to_remove_on_fail:
            for person_id in ids_to_remove_on_fail:
                if person_id in tracked_people:
                    del tracked_people[person_id]

    # ... (ส่วนวาดผลลัพธ์และแสดง FPS เหมือนเดิม) ...
    for person_id, person_data in tracked_people.items():
        x1, y1, x2, y2 = [int(b) for b in person_data['bbox']]
        label = person_data.get('final_label', 'Processing...')
        text_color = (0, 0, 255)
        if label != 'Unknown' and label != 'Processing...':
            text_color = (0, 255, 0)
        cv2.rectangle(frame, (x1, y1), (x2, y2), text_color, 2)
        cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, text_color, 2)

    next_frame_time = time.time()
    fps = 1 / (next_frame_time - prev_frame_time) if (next_frame_time - prev_frame_time) > 0 else 0
    prev_frame_time = next_frame_time
    cv2.putText(frame, f"FPS: {fps:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
    
    cv2.imshow('Real-time Face Recognition (Stabilized)', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'): break

print("Closing application...")
cap.release()
cv2.destroyAllWindows()