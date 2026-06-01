"""
realtime_predict_api.py (เว็บเซิร์ฟเวอร์หลังบ้านสำหรับทำนายคำศัพท์ภาษามือแบบเรียลไทม์)
============================================================================
"""

import os
import pickle
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf

app = FastAPI(title="Sign Language Recognition API", description="ระบบหลังบ้านสำหรับโครงงานภาษามือไทย ม.5")

# ตรวจสอบและโหลดไฟล์โมเดลพร้อมตัวแปลงเลเบลคำศัพท์ขึ้นมาทำงานบนหน่วยความจำ
if not os.path.exists('action_model.keras') or not os.path.exists('lstm_label_encoder.pkl'):
    print("❌ ไม่พบไฟล์โมเดลกรุณารัน train_model.py ก่อนระดมพลหลังบ้านครับ")
    exit()

model = tf.keras.models.load_model('action_model.keras')
with open('lstm_label_encoder.pkl', 'rb') as f:
    le = pickle.load(f)

class FrameData(BaseModel):
    landmarks: List[float]

# โครงสร้างตัวแปรรับข้อมูลพิกัดแบบลิสต์ซ้อนลิสต์ [30 เฟรม][126 ค่า] จากหน้าบ้าน
class SequenceInput(BaseModel):
    sequences: List[List[float]]

@app.get("/")
def root():
    return {"status": "Online", "supported_words": list(le.classes_)}

# API Endpoint รับข้อมูลพิกัดมาประมวลผลคำนวณผ่านโมเดล LSTM
@app.post("/predict")
def predict_sign_language(data: SequenceInput):
    input_sequence = data.sequences
    
    # ตรวจสอบว่ามิติข้อมูลครบถ้วนตามเงื่อนไข (30 เฟรมต่อเนื่อง, 126 พิกัด)
    if len(input_sequence) != 30 or len(input_sequence[0]) != 126:
        raise HTTPException(status_code=400, detail="ข้อมูลไม่ตรงตามเงื่อนไข (ต้องเป็น 30 เฟรมต่อเนื่อง และมีเฟรมละ 126 พิกัด)")
    
    # ปรับสัดส่วนมิติข้อมูลอาร์เรย์ให้ตรงสเปกอินพุตโมเดล (1, 30, 126)
    np_input = np.array([input_sequence])
    
    # ส่งข้อมูลเข้าโมเดลเพื่อทำนายและคัดกรองคำศัพท์ที่มีค่าความมั่นใจผ่านเกณฑ์ 75%
    prediction = model.predict(np_input, verbose=0)
    predicted_class_idx = np.argmax(prediction[0])
    confidence = float(prediction[0][predicted_class_idx])
    
    predicted_word = le.classes_[predicted_class_idx]
    
    return {
        "word": predicted_word if confidence > 0.75 else "กำลังคิด...",
        "confidence": confidence
    }

if __name__ == "__main__":
    import uvicorn
    # เปิดเซิร์ฟเวอร์รันระบบภายในที่โดเมนเครื่องตนเองพอร์ต 8000
    uvicorn.run(app, host="127.0.0.1", port=8000)