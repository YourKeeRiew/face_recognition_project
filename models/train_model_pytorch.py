# train_model_pytorch.py

import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC
import pickle
import time

# --- การตั้งค่า ---
# << ปรับปรุง: เปลี่ยน Path ให้ชี้ไปที่ไฟล์ embedding ของ PyTorch >>
EMBEDDINGS_PATH = 'models/faces-embeddings-pytorch.npz' 

# << ปรับปรุง: บันทึกโมเดลเป็นชื่อใหม่ >>
SVM_MODEL_PATH = 'models/svm_model_pytorch.pkl'
LABEL_ENCODER_PATH = 'models/label_encoder_pytorch.pkl'

def main():
    """
    ฟังก์ชันหลักสำหรับเทรนโมเดล SVM และบันทึกผลลัพธ์
    """
    print("Loading face embeddings from PyTorch...")
    
    # --- 1. โหลดข้อมูล Embeddings และ Labels ---
    try:
        data = np.load(EMBEDDINGS_PATH, allow_pickle=True)
        embeddings = data['embeddings']
        labels = data['labels']
    except FileNotFoundError:
        print(f"Error: Embeddings file not found at '{EMBEDDINGS_PATH}'")
        print("Please run `process_dataset_pytorch.py` first to generate the embeddings.")
        return

    print(f"Found {len(embeddings)} embeddings for {len(np.unique(labels))} people.")
    print(f"Embedding vector size: {embeddings.shape[1]}")

    # --- 2. เข้ารหัส Labels (เหมือนเดิมทุกประการ) ---
    print("Encoding labels...")
    le = LabelEncoder()
    labels_encoded = le.fit_transform(labels)

    # --- 3. เทรนโมเดล SVM (เหมือนเดิมทุกประการ) ---
    print("Training SVM model...")
    start_time = time.time()
    
    # probability=True ยังคงสำคัญมาก
    svm_model = SVC(kernel='linear', probability=True)
    svm_model.fit(embeddings, labels_encoded)
    
    end_time = time.time()
    print(f"Model training completed in {end_time - start_time:.2f} seconds.")

    # --- 4. บันทึกโมเดล SVM และ Label Encoder (เหมือนเดิม แต่ใช้ Path ใหม่) ---
    print(f"Saving SVM model to '{SVM_MODEL_PATH}'...")
    with open(SVM_MODEL_PATH, 'wb') as f:
        pickle.dump(svm_model, f)
        
    print(f"Saving Label Encoder to '{LABEL_ENCODER_PATH}'...")
    with open(LABEL_ENCODER_PATH, 'wb') as f:
        pickle.dump(le, f)

    print("-" * 40)
    print("         Training Complete and Models Saved!         ")
    print("-" * 40)
    print(f"SVM model saved at: {SVM_MODEL_PATH}")
    print(f"Label encoder saved at: {LABEL_ENCODER_PATH}")
    print("\nYou are now ready for the final step: Real-time recognition with PyTorch!")


if __name__ == '__main__':
    main()