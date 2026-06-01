"""
train_model.py (ระบบโหลดข้อมูล .json เพื่อฝึกสอนโครงข่ายประสาทเทียม LSTM)
==================================================================
"""

import os
import pickle
import json
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

DATA_PATH = 'data'
actions = np.array(os.listdir(DATA_PATH)) # ดึงชื่อคลาสคำศัพท์จากชื่อโฟลเดอร์

label_encoder = LabelEncoder()
label_encoder.fit(actions)

sequences, labels = [], []

print("📦 กำลังดึงไฟล์ .json ทั้งหมดมาแปลงเป็นกลุ่มข้อมูลก้อนละ 30 เฟรม...")
for action in actions:
    action_dir = os.path.join(DATA_PATH, action)
    json_files = [f for f in os.listdir(action_dir) if f.endswith('.json')]
    
    # วนลูปอ่านอาเรย์พิกัดพิกัดมือ [30, 126] จากทุกไฟล์ .json เข้าสู่บัฟเฟอร์
    for file_name in json_files:
        file_path = os.path.join(action_dir, file_name)
        with open(file_path, 'r') as f:
            sequence_data = json.load(f)
            
        sequences.append(sequence_data)
        labels.append(action)

# แปลงออบเจกต์ข้อมูลและเลเบลให้เป็นรูปแบบ NumPy Array
X = np.array(sequences, dtype=np.float32)
y = tf.keras.utils.to_categorical(label_encoder.transform(labels), num_classes=len(actions)).astype(int)

# แบ่งชุดข้อมูลสำหรับ Train 80% และ Test 20%
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# โครงสร้างโมเดล LSTM สำหรับประมวลผลข้อมูลอนุกรมเวลา (30 เฟรม, 126 พิกัด)
model = Sequential([
    LSTM(64, return_sequences=False, activation='relu', input_shape=(30, 126)),
    Dropout(0.2),
    Dense(32, activation='relu'),
    Dense(len(actions), activation='softmax')
])

# คอมไพล์โมเดลระบุตัววัดผลและฟังก์ชัน Loss
model.compile(optimizer='Adam', loss='categorical_crossentropy', metrics=['categorical_accuracy'])

print("\n🚀 กำลังเริ่มต้นเทรนสมองกลจดจำภาษามือต่อเนื่อง...")
model.fit(X_train, y_train, epochs=60, batch_size=16, validation_data=(X_test, y_test))

# บันทึกไฟล์โครงข่ายประสาทและตัวแปลงเลเบลคลาสคำศัพท์
model.save('action_model.keras')
with open('lstm_label_encoder.pkl', 'wb') as f:
    pickle.dump(label_encoder, f)

print("\n🎉 เรียบร้อยครับทีม ม.5! เทรนเสร็จได้ไฟล์โมเดลไปรันเชื่อมหน้าเว็บเสียงภาษาไทยได้เลย!")