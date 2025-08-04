# fast_capture.py
# โค้ดสำหรับเก็บภาพใบหน้าจากเว็บแคม พร้อมฟังก์ชันกด 's' เพื่อเริ่ม

import cv2
import os
import time
import torch
from facenet_pytorch import MTCNN
from PIL import Image

# --- Settings ---
# โฟลเดอร์สำหรับเก็บภาพดิบ (Raw Data)
output_folder = 'dataset_raw' 
# "พื้นที่ว่างส่วนเพิ่ม" หรือ "ขอบ" ที่เราจงใจเพิ่มเข้าไปรอบๆ กรอบสี่เหลี่ยมของใบหน้าที่โมเดล MTCNN ตรวจจับได้ ก่อนที่จะบันทึกภาพนั้นลงในไฟล์
PADDING = 20
# -----------------

# --- User Input Section ---
# 1. รับชื่อบุคคล
person_name = input("1. Please enter the person's name (in English): ")
person_folder = os.path.join(output_folder, person_name)

# สร้างโฟลเดอร์ถ้ายังไม่มี
os.makedirs(person_folder, exist_ok=True)
print(f"Saving raw images to: '{person_folder}'")

# 2. รับจำนวนภาพที่ต้องการเก็บ
while True:
    try:
        num_images_to_collect = int(input("2. How many images do you want to capture?: "))
        if num_images_to_collect > 0:
            break
        else:
            print("Please enter a positive number.")
    except ValueError:
        print("Please enter numbers only!")
# --- End of User Input Section ---

# --- Initialization ---
# ตรวจสอบและใช้งาน GPU ถ้ามี
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print(f'Running on device: {device}')

# สร้าง MTCNN สำหรับตรวจจับใบหน้า
# keep_all=False จะหาแค่ใบหน้าที่ดีที่สุดในเฟรม
mtcnn = MTCNN(keep_all=False, min_face_size=50, device=device)

# เริ่มการทำงานของกล้อง
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open camera.")
    exit()

saved_count = 0
# [เพิ่ม] สร้างตัวแปรสถานะเพื่อรอคำสั่งเริ่ม
capturing_started = False 

print("\n-----------------------------------------")
print("Camera is ready.")
print("Position your face in the frame.")
print("Press 's' to START capturing.")
print("Press 'q' to QUIT at any time.")
print("-----------------------------------------")

# [ปรับปรุง] เปลี่ยนเป็นลูป while True เพื่อจัดการสถานะ
while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame.")
        break

    # รับค่าการกดปุ่มในทุกๆ เฟรม
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    
    # --- ส่วนจัดการสถานะ ---
    if not capturing_started:
        # สถานะ "รอเริ่ม": แสดงข้อความให้ผู้ใช้เตรียมพร้อม
        cv2.putText(frame, "Press 's' to start capturing", (50, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        
        # เมื่อผู้ใช้กด 's' ให้เปลี่ยนสถานะเป็น "กำลังบันทึก"
        if key == ord('s'):
            capturing_started = True
            print("\nStarting FAST image capture...")
            print("Move your head around to capture different angles.")
            
    else:
        # สถานะ "กำลังบันทึก": ทำงานตามโค้ดเดิม
        
        # ตรวจสอบว่าเก็บภาพครบหรือยัง ถ้าครบแล้วให้ออกจากลูป
        if saved_count >= num_images_to_collect:
            break

        # แปลง frame (BGR) เป็น PIL Image (RGB) เพื่อให้ MTCNN ทำงานได้
        frame_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        
        # ใช้ MTCNN ตรวจจับใบหน้า
        boxes, _ = mtcnn.detect(frame_pil)

        # ถ้าเจอใบหน้า
        if boxes is not None:
            box = boxes[0]
            x1, y1, x2, y2 = [int(b) for b in box]

            # วาดสี่เหลี่ยมรอบใบหน้า
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, "Status: DETECTED & SAVING", (x1, y1-10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # --- Save Image ---
            x1_pad = max(0, x1 - PADDING)
            y1_pad = max(0, y1 - PADDING)
            x2_pad = min(frame.shape[1], x2 + PADDING)
            y2_pad = min(frame.shape[0], y2 + PADDING)
            
            face_crop = frame[y1_pad:y2_pad, x1_pad:x2_pad]

            img_path = os.path.join(person_folder, f"{person_name}_{saved_count + 1}.jpg")
            cv2.imwrite(img_path, face_crop)
            print(f"Saved: {img_path}")
            
            saved_count += 1
        else:
            # ถ้าไม่เจอใบหน้า
            cv2.putText(frame, "Status: Face not found", (10, 120), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        # --- Display Info on Screen ---
        cv2.putText(frame, "Mode: FAST CAPTURE", (10, 60), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        progress_text = f"Saved: {saved_count} / {num_images_to_collect}"
        cv2.putText(frame, progress_text, (10, 90), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # --- แสดงผลหน้าจอและคำสั่งออก ---
    cv2.putText(frame, "Press 'q' to quit", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    cv2.imshow('Fast Capture', frame)


# --- จบการทำงาน ---
if saved_count >= num_images_to_collect:
    print(f"\nFinished! Collected {saved_count} raw images for {person_name}.")
else:
    print(f"\nCapture stopped early. Collected {saved_count} raw images for {person_name}.")

cap.release()
cv2.destroyAllWindows()