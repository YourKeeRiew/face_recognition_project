# pro_test_realtime.py (v3.1 - NameError Bug Fixed)

import cv2
import numpy as np
import pickle
import torch
from facenet_pytorch import MTCNN, InceptionResnetV1
from PIL import Image
import time
import dlib
from scipy.spatial import distance as dist

# --- การตั้งค่า ---
DETECTION_INTERVAL = 15
SVM_MODEL_PATH = 'models/svm_model_pytorch.pkl'
LABEL_ENCODER_PATH = 'models/label_encoder_pytorch.pkl'
REQUIRED_SIZE = (160, 160)
CONFIDENCE_THRESHOLD = 0.92
DLIB_LANDMARK_MODEL_PATH = 'shape_predictor_68_face_landmarks.dat'
EAR_THRESHOLD = 0.20
EAR_CONSEC_FRAMES = 3
MAX_DISAPPEARED_FRAMES = 20
MATCHING_DISTANCE_THRESHOLD = 80
NMS_THRESHOLD = 0.2

# --- ฟังก์ชันต่างๆ (เหมือนเดิม) ---
def calculate_ear(eye):
    A, B, C = dist.euclidean(eye[1], eye[5]), dist.euclidean(eye[2], eye[4]), dist.euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C)

def calculate_centroid(box):
    x1, y1, x2, y2 = box
    return (int((x1 + x2) / 2.0), int((y1 + y2) / 2.0))

def non_max_suppression_simple(boxes, overlapThresh):
    if len(boxes) == 0: return []
    boxes = np.array(boxes, dtype="float")
    pick = []
    x1, y1, x2, y2 = boxes[:,0], boxes[:,1], boxes[:,2], boxes[:,3]
    area = (x2 - x1 + 1) * (y2 - y1 + 1)
    idxs = np.argsort(y2)
    while len(idxs) > 0:
        last = len(idxs) - 1
        i = idxs[last]
        pick.append(i)
        xx1, yy1 = np.maximum(x1[i], x1[idxs[:last]]), np.maximum(y1[i], y1[idxs[:last]])
        xx2, yy2 = np.minimum(x2[i], x2[idxs[:last]]), np.minimum(y2[i], y2[idxs[:last]])
        w, h = np.maximum(0, xx2 - xx1 + 1), np.maximum(0, yy2 - yy1 + 1)
        overlap = (w * h) / area[idxs[:last]]
        idxs = np.delete(idxs, np.concatenate(([last], np.where(overlap > overlapThresh)[0])))
    return boxes[pick].astype("int")

# --- 1. โหลดโมเดลทั้งหมด ---
print("Loading models...")
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print(f'Running on device: {device}')
mtcnn = MTCNN(keep_all=True, min_face_size=50, device=device)
resnet = InceptionResnetV1(pretrained='vggface2', device=device).eval()
try:
    with open(SVM_MODEL_PATH, 'rb') as f: svm_model = pickle.load(f)
    with open(LABEL_ENCODER_PATH, 'rb') as f: label_encoder = pickle.load(f)
    predictor = dlib.shape_predictor(DLIB_LANDMARK_MODEL_PATH)
    (lStart, lEnd), (rStart, rEnd) = (42, 48), (36, 42)
except Exception as e:
    print(f"Error loading models: {e}")
    exit()
print("All models loaded successfully!")

# --- เริ่มต้นตัวแปรสำหรับเรียลไทม์ ---
cap = cv2.VideoCapture(0)
frame_count = 0
tracked_faces = {} 
next_face_id = 0   

print("\nStarting real-time recognition (Stable Version)...")
print("Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret: break
    
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # --- [ปรับปรุง] ตรรกะการตรวจจับและระบุตัวตนจะทำในส่วนนี้เท่านั้น ---
    if frame_count % DETECTION_INTERVAL == 0:
        detected_boxes, _ = mtcnn.detect(Image.fromarray(frame_rgb))
        
        clean_boxes = non_max_suppression_simple(detected_boxes if detected_boxes is not None else [], NMS_THRESHOLD)
        
        if len(tracked_faces) == 0:
            for box in clean_boxes:
                tracker = cv2.TrackerKCF_create()
                tracker.init(frame, (box[0], box[1], box[2]-box[0], box[3]-box[1]))
                face_pil_crop = Image.fromarray(frame_rgb).crop(box)
                face_tensor = torch.from_numpy(np.transpose(np.array(face_pil_crop.resize(REQUIRED_SIZE), dtype=np.float32) / 255.0, (2, 0, 1))).unsqueeze(0).to(device)
                with torch.no_grad(): embedding = resnet(face_tensor).cpu().numpy()
                probabilities = svm_model.predict_proba(embedding)[0]
                pred_idx, confidence = np.argmax(probabilities), probabilities[np.argmax(probabilities)]
                label = label_encoder.inverse_transform([pred_idx])[0] if confidence >= CONFIDENCE_THRESHOLD else "Unknown"
                tracked_faces[next_face_id] = {'box': tuple(box), 'disappeared_frames': 0, 'verified': False, 'tracker': tracker, 'label': label}
                next_face_id += 1
        else:
            existing_ids = list(tracked_faces.keys())
            existing_centroids = [calculate_centroid(data['box']) for data in tracked_faces.values()]
            new_centroids = [calculate_centroid(b) for b in clean_boxes]
            
            # [แก้ไข] สร้าง used_cols ไว้ก่อนเสมอ เพื่อป้องกัน NameError
            used_cols = set()

            if len(new_centroids) > 0:
                D = dist.cdist(np.array(existing_centroids), np.array(new_centroids))
                rows, cols = D.min(axis=1).argsort(), D.argmin(axis=1)[D.min(axis=1).argsort()]
                
                used_rows = set()
                for (row, col) in zip(rows, cols):
                    if row in used_rows or col in used_cols or D[row, col] > MATCHING_DISTANCE_THRESHOLD: continue
                    
                    face_id = existing_ids[row]
                    box = tuple(clean_boxes[col])
                    
                    tracked_faces[face_id]['box'] = box
                    tracker = cv2.TrackerKCF_create()
                    tracker.init(frame, (box[0], box[1], box[2]-box[0], box[3]-box[1]))
                    tracked_faces[face_id]['tracker'] = tracker
                    tracked_faces[face_id]['disappeared_frames'] = 0
                    
                    if not tracked_faces[face_id].get('verified', False):
                        face_pil_crop = Image.fromarray(frame_rgb).crop(box)
                        face_tensor = torch.from_numpy(np.transpose(np.array(face_pil_crop.resize(REQUIRED_SIZE), dtype=np.float32) / 255.0, (2, 0, 1))).unsqueeze(0).to(device)
                        with torch.no_grad(): embedding = resnet(face_tensor).cpu().numpy()
                        probabilities = svm_model.predict_proba(embedding)[0]
                        pred_idx, confidence = np.argmax(probabilities), probabilities[np.argmax(probabilities)]
                        if confidence >= CONFIDENCE_THRESHOLD:
                            tracked_faces[face_id]['label'] = label_encoder.inverse_transform([pred_idx])[0]
                        else:
                            tracked_faces[face_id]['label'] = "Unknown"
                    
                    used_rows.add(row)
                    used_cols.add(col)

            unused_cols = set(range(len(clean_boxes))) - used_cols
            for col in unused_cols:
                box = tuple(clean_boxes[col])
                tracker = cv2.TrackerKCF_create()
                tracker.init(frame, (box[0], box[1], box[2]-box[0], box[3]-box[1]))
                face_pil_crop = Image.fromarray(frame_rgb).crop(box)
                face_tensor = torch.from_numpy(np.transpose(np.array(face_pil_crop.resize(REQUIRED_SIZE), dtype=np.float32) / 255.0, (2, 0, 1))).unsqueeze(0).to(device)
                with torch.no_grad(): embedding = resnet(face_tensor).cpu().numpy()
                probabilities = svm_model.predict_proba(embedding)[0]
                pred_idx, confidence = np.argmax(probabilities), probabilities[np.argmax(probabilities)]
                label = label_encoder.inverse_transform([pred_idx])[0] if confidence >= CONFIDENCE_THRESHOLD else "Unknown"
                tracked_faces[next_face_id] = {'box': box, 'disappeared_frames': 0, 'verified': False, 'tracker': tracker, 'label': label}
                next_face_id += 1


    # อัปเดตตำแหน่งด้วย Tracker และจัดการใบหน้าที่หายไป
    for face_id, data in list(tracked_faces.items()):
        if data.get('tracker') is None: continue
        success, new_box_coords = data['tracker'].update(frame)
        if success:
            x, y, w, h = [int(v) for v in new_box_coords]
            data['box'] = (x, y, x + w, y + h)
            data['disappeared_frames'] = 0
        else:
            data['disappeared_frames'] += 1
        if data['disappeared_frames'] > MAX_DISAPPEARED_FRAMES:
            print(f"Deregistering face ID {face_id} (disappeared)")
            del tracked_faces[face_id]

    # วาดผลลัพธ์และตรวจสอบ Liveness
    for face_id, data in tracked_faces.items():
        box = data['box']
        x1, y1, x2, y2 = box
        label = data.get('label', 'Unknown')
        
        if not data.get('verified', False) and label != "Unknown":
            rect = dlib.rectangle(x1, y1, x2, y2)
            try:
                shape = predictor(gray, rect)
                shape = np.array([[p.x, p.y] for p in shape.parts()])
                ear = (calculate_ear(shape[lStart:lEnd]) + calculate_ear(shape[rStart:rEnd])) / 2.0
                if ear < EAR_THRESHOLD: data['blink_counter'] = data.get('blink_counter', 0) + 1
                else:
                    if data.get('blink_counter', 0) >= EAR_CONSEC_FRAMES:
                        print(f"Liveness verified for {label} (ID: {face_id})")
                        data['verified'] = True
                    data['blink_counter'] = 0
                status_text, color = f"{label}: Please Blink", (0, 255, 255)
            except: # ถ้าหา landmark ไม่เจอ (เช่น หน้าเอียงไป) ให้ข้ามไปก่อน
                status_text, color = f"{label}: (Cannot find eyes)", (0, 255, 255)
        else:
            status_text = f"{label} (Verified)" if data.get('verified') else label
            color = (0, 255, 0) if data.get('verified') else ((0, 0, 255) if label == "Unknown" else (0, 255, 255))

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, status_text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    frame_count += 1
    cv2.imshow('Real-time Recognition', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'): break

print("Closing application...")
cap.release()
cv2.destroyAllWindows()