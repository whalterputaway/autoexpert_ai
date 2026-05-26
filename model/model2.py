import os
import cv2
import torch
import torch.nn as nn
import numpy as np
from ultralytics import YOLO
from efficientnet_pytorch import EfficientNet
from datetime import datetime
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
import uvicorn
from typing import List, Dict, Any
import base64
import io
from PIL import Image


# =====================================================
# ПАРАМЕТРЫ
# =====================================================

YOLO_MODEL_PATH = r"./best.pt"
CLASSIFIER_PATH = r"./best_efficientnet_b3.pth"

IMG_SIZE = 300
CONF_THRESHOLD = 0.3
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class_names_en = ['scratch', 'dent', 'crack', 'broken_glass', 'broken_headlight', 'missing_part', 'puncture']
class_names_ru = ['царапина', 'вмятина', 'трещина', 'разбитое стекло', 'сломанная фара', 'отсутствующая деталь', 'прокол']
num_classes = len(class_names_en)
severity_map = {0: 'низкая', 1: 'средняя', 2: 'высокая'}


# =====================================================
# МОДЕЛЬ КЛАССИФИКАТОРА
# =====================================================

class DamageClassifier(nn.Module):
    def __init__(self, num_classes, pretrained=False):
        super(DamageClassifier, self).__init__()
        self.backbone = EfficientNet.from_name('efficientnet-b3')
        self.feature_dim = self.backbone._fc.in_features
        self.backbone._fc = nn.Identity()
        
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(self.feature_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, num_classes)
        )
        
        self.severity_head = nn.Sequential(
            nn.Linear(self.feature_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 3)
        )
    
    def forward(self, x):
        features = self.backbone.extract_features(x)
        features = self.backbone._avg_pooling(features)
        features = features.flatten(start_dim=1)
        return self.classifier(features), self.severity_head(features)


# =====================================================
# ЗАГРУЗКА МОДЕЛЕЙ
# =====================================================

print(f"Device: {DEVICE}")
print("Загрузка YOLO модели...")
yolo_model = YOLO(YOLO_MODEL_PATH)

print("Загрузка EfficientNet классификатора...")
classifier_model = DamageClassifier(num_classes=num_classes, pretrained=False)

if os.path.exists(CLASSIFIER_PATH):
    checkpoint = torch.load(CLASSIFIER_PATH, map_location=DEVICE)
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        classifier_model.load_state_dict(checkpoint['model_state_dict'], strict=False)
    else:
        classifier_model.load_state_dict(checkpoint, strict=False)
    print("✅ Модели загружены")

classifier_model = classifier_model.to(DEVICE)
classifier_model.eval()


# =====================================================
# ФУНКЦИИ ОБРАБОТКИ (без сохранения файлов)
# =====================================================

def preprocess_cropped_image(cropped_img, target_size=IMG_SIZE):
    if cropped_img is None or cropped_img.size == 0:
        return None
    
    resized = cv2.resize(cropped_img, (target_size, target_size))
    normalized = resized / 255.0
    tensor = torch.FloatTensor(normalized).permute(2, 0, 1)
    
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    tensor = (tensor - mean) / std
    
    return tensor.unsqueeze(0)


def draw_detection_results(img, results):
    """Рисует bounding box на изображении и возвращает base64"""
    img_display = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).copy()
    
    color_map = {
        'scratch': (0, 255, 0),
        'dent': (255, 0, 0),
        'crack': (0, 0, 255),
        'broken_glass': (255, 255, 0),
        'broken_headlight': (255, 0, 255),
        'missing_part': (0, 255, 255),
        'puncture': (255, 165, 0)
    }
    
    for r in results:
        x1, y1, x2, y2 = r['bbox']
        
        damage_en = None
        for en, ru in zip(class_names_en, class_names_ru):
            if ru == r['damage_type']:
                damage_en = en
                break
        
        color = color_map.get(damage_en, (255, 255, 255))
        cv2.rectangle(img_display, (x1, y1), (x2, y2), color, 2)
        
        # Изменено: название bounding box на английском
        text = f"Damage: {damage_en} | Severity: {r['severity']} | Confidence: {r['confidence']:.0%}"
        text_y = y1 - 5 if y1 - 5 > 20 else y1 + 20
        cv2.putText(img_display, text, (x1, text_y), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
    
    # Конвертируем в base64
    _, buffer = cv2.imencode('.png', cv2.cvtColor(img_display, cv2.COLOR_RGB2BGR))
    img_base64 = base64.b64encode(buffer).decode('utf-8')
    
    return img_base64

def process_image(img: np.ndarray) -> tuple:
    """Обрабатывает изображение, возвращает результаты и base64 изображение"""
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    yolo_results = yolo_model(img, conf=CONF_THRESHOLD)
    
    results = []
    
    if yolo_results[0].boxes is not None:
        for box in yolo_results[0].boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            yolo_class_id = int(box.cls[0])
            yolo_conf = float(box.conf[0])
            yolo_class_ru = class_names_ru[yolo_class_id]
            
            cropped = img_rgb[y1:y2, x1:x2]
            
            if cropped.size == 0:
                results.append({
                    'bbox': [x1, y1, x2, y2],
                    'damage_type': yolo_class_ru,
                    'confidence': yolo_conf,
                    'severity': 'средняя'
                })
                continue
            
            input_tensor = preprocess_cropped_image(cropped)
            if input_tensor is None:
                results.append({
                    'bbox': [x1, y1, x2, y2],
                    'damage_type': yolo_class_ru,
                    'confidence': yolo_conf,
                    'severity': 'средняя'
                })
                continue
            
            input_tensor = input_tensor.to(DEVICE)
            
            with torch.no_grad():
                class_logits, severity_logits = classifier_model(input_tensor)
                class_probs = torch.softmax(class_logits, dim=1)
                effnet_class_id = torch.argmax(class_probs, dim=1).item()
                effnet_conf = class_probs[0][effnet_class_id].item()
                severity_id = torch.argmax(severity_logits, dim=1).item()
            
            effnet_class_ru = class_names_ru[effnet_class_id]
            severity = severity_map.get(severity_id, 'средняя')
            
            if yolo_class_id == effnet_class_id:
                final_class_ru = yolo_class_ru
                final_confidence = max(yolo_conf, effnet_conf)
            else:
                if yolo_conf >= effnet_conf:
                    final_class_ru = yolo_class_ru
                    final_confidence = yolo_conf
                else:
                    final_class_ru = effnet_class_ru
                    final_confidence = effnet_conf
            
            results.append({
                'bbox': [x1, y1, x2, y2],
                'damage_type': final_class_ru,
                'confidence': final_confidence,
                'severity': severity
            })
    
    # Рисуем рамки и получаем base64
    img_base64 = draw_detection_results(img, results)
    
    return results, img_base64


def generate_report_text(results, filename) -> str:
    """Генерирует текст отчета (без сохранения в файл)"""
    report_lines = []
    # report_lines.append("=" * 60)
    # report_lines.append("ОТЧЕТ ОБ ОСМОТРЕ ТРАНСПОРТНОГО СРЕДСТВА")
    # report_lines.append("=" * 60)
    report_lines.append("")
    report_lines.append(f"Дата осмотра: {datetime.now().strftime('%d.%m.%Y %H:%M:%S')}")
    report_lines.append(f"Файл изображения: {filename}")
    report_lines.append("")
    
    if len(results) == 0:
        report_lines.append("РЕЗУЛЬТАТ ОСМОТРА:")
        report_lines.append("-" * 40)
        report_lines.append("Повреждений не обнаружено.")
        report_lines.append("Состояние кузова и элементов удовлетворительное.")
    else:
        report_lines.append("ОБНАРУЖЕННЫЕ ПОВРЕЖДЕНИЯ:")
        report_lines.append("-" * 40)
        report_lines.append("")
        
        for i, r in enumerate(results, 1):
            report_lines.append(f"{i}. {r['damage_type'].upper()}")
            report_lines.append(f"   Степень тяжести: {r['severity']}")
            report_lines.append(f"   Уверенность: {r['confidence']*100:.1f}%")
            report_lines.append("")
        
        report_lines.append("-" * 40)
        report_lines.append("ИТОГОВАЯ ИНФОРМАЦИЯ:")
        report_lines.append(f"Всего повреждений: {len(results)}")
        
        severity_count = {}
        for r in results:
            sev = r['severity']
            severity_count[sev] = severity_count.get(sev, 0) + 1
        
        if severity_count:
            report_lines.append("")
            report_lines.append("Распределение по степени тяжести:")
            for sev, count in severity_count.items():
                report_lines.append(f"  - {sev}: {count}")
    
    report_lines.append("")
    # report_lines.append("=" * 60)
    # report_lines.append("Отчет сгенерирован автоматически")
    # report_lines.append("=" * 60)
    
    return "\n".join(report_lines)


# =====================================================
# FASTAPI ЭНДПОИНТЫ
# =====================================================

app = FastAPI(title="AI Damage Detection API", version="1.0")

@app.get("/")
async def root():
    return {"service": "AI Damage Detection", "status": "running"}

@app.get("/health")
async def health_check():
    return {"status": "healthy", "device": str(DEVICE)}

@app.post("/predict")
async def predict(image: UploadFile = File(...)):
    """Анализ изображения на повреждения - без сохранения файлов"""
    try:
        if not image.content_type.startswith('image/'):
            raise HTTPException(status_code=400, detail="Файл должен быть изображением")
        
        contents = await image.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            raise HTTPException(status_code=400, detail="Не удалось декодировать изображение")
        
        # Обработка изображения
        results, img_base64 = process_image(img)
        
        # Генерация отчета в текст
        report_text = generate_report_text(results, image.filename)
        
        response = {
            "success": True,
            "filename": image.filename,
            "damages_count": len(results),
            "damages": [
                {
                    "type": r['damage_type'],
                    "severity": r['severity'],
                    "confidence": round(r['confidence'], 3),
                    "bbox": r['bbox']
                }
                for r in results
            ],
            "image_base64": img_base64,
            "report_text": report_text
        }
        
        return JSONResponse(content=response)
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка обработки: {str(e)}")


# =====================================================
# ЗАПУСК
# =====================================================

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)