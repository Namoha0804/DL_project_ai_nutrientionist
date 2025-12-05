# ========================
# server.py  (Final Working Version with Health Score)
# ========================

from flask import Flask, request, jsonify, render_template
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import json, os, re

app = Flask(__name__)

MODEL_ACCURACY_PATH = "model_accuracies.json"
CLASS_INDICES_PATH = "class_indices.json"
NUTRITION_DATA_PATH = "nutrition_data.json"

# -------------------------
# Load Model Automatically
# -------------------------
if os.path.exists(MODEL_ACCURACY_PATH):
    with open(MODEL_ACCURACY_PATH) as f:
        accuracies = json.load(f)
    best_model_name = max(accuracies, key=accuracies.get)
    MODEL_PATH = f"{best_model_name.lower()}_final.keras"
    print(f"🏆 Best model selected: {best_model_name} ({accuracies[best_model_name]}%)")
else:
    MODEL_PATH = "resnet50_final.keras"
    print("⚠️ No model_accuracies.json found. Using default ResNet50.")

print(f"🚀 Loading model from {MODEL_PATH} ...")
model = load_model(MODEL_PATH)
print("✅ Model loaded successfully.")

# -------------------------
# Load and fix class indices
# -------------------------
with open(CLASS_INDICES_PATH) as f:
    class_indices = json.load(f)

class_indices = {k: v for k, v in class_indices.items() if not k.startswith('.')}

# Fix off-by-one error → shift indices by -1
inv_class_indices = {}
for k, v in class_indices.items():
    try:
        shifted_index = int(v) - 1
        if shifted_index >= 0:
            inv_class_indices[shifted_index] = str(k)
    except ValueError:
        continue

print(f"🔢 Loaded {len(inv_class_indices)} corrected class mappings.")

# -------------------------
# Load and clean nutrition data
# -------------------------
def clean_value(v):
    """Convert values like '10g' → 10.0"""
    if isinstance(v, str):
        v = re.sub(r'[^0-9.]', '', v)
    try:
        return float(v)
    except:
        return 0.0

if os.path.exists(NUTRITION_DATA_PATH):
    with open(NUTRITION_DATA_PATH) as f:
        nutrition_data_raw = json.load(f)
else:
    nutrition_data_raw = {}
    print("⚠️ No nutrition_data.json found. Using empty data.")

# Convert all numeric values in nutrition data
nutrition_data = {}
for food, info in nutrition_data_raw.items():
    cleaned_info = {k: clean_value(v) for k, v in info.items()}
    nutrition_data[food.lower()] = cleaned_info

print(f"🥗 Loaded {len(nutrition_data)} nutrition records.")

# -------------------------
# Utility: Calculate Health Score
# -------------------------
def calculate_health_score(nutrition):
    """Compute a 0–100 score: higher protein/fiber = better, high fat/calories = lower."""
    try:
        calories = nutrition.get("calories", 0)
        protein = nutrition.get("protein", 0)
        fat = nutrition.get("fat", 0)
        fiber = nutrition.get("fiber", 0)

        # Balanced formula
        score = 50 + (protein * 2.0) + (fiber * 2.5) - (fat * 1.5)
        if calories > 400:
            score -= (calories - 400) / 10

        score = max(0, min(100, round(score, 2)))
        return score
    except Exception:
        return None

# -------------------------
# Prediction Function
# -------------------------
def predict_food(img_path):
    try:
        img = image.load_img(img_path, target_size=(224, 224))
        img_array = image.img_to_array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        preds = model.predict(img_array)
        class_idx = int(np.argmax(preds))
        confidence = float(np.max(preds))

        # Map class index → food name
        food_name = inv_class_indices.get(class_idx, f"Unknown (class {class_idx})").lower()

        nutrition_info = nutrition_data.get(food_name, "No nutrition data available.")
        if isinstance(nutrition_info, dict):
            health_score = calculate_health_score(nutrition_info)
        else:
            health_score = None

        print(f"🔍 Predicted: {food_name} | Confidence: {confidence*100:.2f}% | Health Score: {health_score}")

        return {
            "food_name": food_name,
            "confidence": round(confidence * 100, 2),
            "nutrition_info": nutrition_info,
            "health_score": health_score
        }

    except Exception as e:
        print(f"❌ Prediction error: {e}")
        return {"error": str(e)}

# -------------------------
# Flask Routes
# -------------------------
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    img = request.files['image']
    os.makedirs("uploads", exist_ok=True)
    img_path = os.path.join("uploads", img.filename)
    img.save(img_path)

    result = predict_food(img_path)

    # Clean uploaded file
    try:
        os.remove(img_path)
    except Exception:
        pass

    # Web or API response
    if request.form.get("from_web") == "true":
        return render_template(
            'index.html',
            prediction=result.get("food_name"),
            confidence=result.get("confidence"),
            nutrition=result.get("nutrition_info"),
            health_score=result.get("health_score")
        )

    return jsonify(result)

# -------------------------
# Run Server
# -------------------------
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5001, debug=True)