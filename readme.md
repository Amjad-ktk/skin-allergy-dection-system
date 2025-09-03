# Skin Disease Prediction Flask API

This project provides a Flask-based API for predicting skin diseases using two different models:
- **Text-based model**: Predicts diseases from symptoms using traditional ML and NLP.
- **Image-based model**: Predicts diseases from images using a deep learning model (ResNet18).

## Features
- Predict disease from symptoms (text input)
- Predict disease from skin images (image upload)
- Pretrained model loading for fast inference
- Automatic training if no pretrained model exists
- Dataset management and splitting
- Logging for all major operations
- Ready-to-use Postman collection for API testing

---

## Project Structure

```
├── app.py                  # Flask app entry point
├── routes.py               # API route definitions
├── model.py                # Text-based model logic
├── model_2.py              # Image-based model logic (ResNet18)
├── requirements.txt        # Python dependencies
├── amjad.postman_collection.json  # Postman API collection
├── dataset/                # Raw image dataset (organized by class)
├── dataset_split/          # Auto-generated train/val splits for image model
├── static/                 # Static files (wordclouds, treemap)
├── label_encoder.pkl       # Encoder for text model
├── scaler.pkl              # Scaler for text model
├── naive_bayes_model.pkl   # Trained text model
├── skin_disease_model2.pth # Trained image model (auto-generated)
├── ...
```

---

## Setup Instructions

### 1. Environment Setup

```bash
python3 -m venv env
source env/bin/activate
pip install -r requirements.txt
```

### 2. Dataset Preparation
- Place your image dataset in the `dataset/` folder, organized by class (one subfolder per disease/class).
- Example:
  ```
  dataset/
    Eczema/
      img1.jpg
      img2.jpg
    Melanoma/
      img1.jpg
      img2.jpg
  ```
- The code will automatically split the dataset into `dataset_split/train` and `dataset_split/val` on first run.

### 3. Running the API

```bash
python3 app.py
```
- The API will be available at `http://localhost:5000/`
- Logs will show model loading, training, and prediction steps.

---

## API Endpoints

### 1. Home
- **GET /**
- Returns a welcome message.

### 2. Get Data
- **GET /data**
- Returns sample data (for demo/testing).

### 3. Predict Disease (Text)
- **POST /predict**
- **Body:** JSON `{ "symptoms": "fever, cough" }`
- **Returns:** `{ "prediction": "DiseaseName" }`

### 4. Predict Disease (Image)
- **POST /predict_image_model2**
- **Body:** Form-data with key `image` (file upload)
- **Returns:** `{ "prediction": "DiseaseName" }`

### 5. Treemap Visualization
- **GET /treemap**
- Returns a static HTML treemap visualization.

### 6. Wordclouds
- **GET /wordcloud/<disease>**
- Returns a wordcloud image for the specified disease (if available).

---

## Model Details

### Text-based Model
- Uses NLP and traditional ML (Naive Bayes, etc.)
- Trained on symptom/disease pairs
- Artifacts: `naive_bayes_model.pkl`, `label_encoder.pkl`, `scaler.pkl`

### Image-based Model
- Uses ResNet18 (PyTorch, torchvision)
- Trained on images in `dataset/`
- Artifacts: `skin_disease_model2.pth`
- Will train on first use if no model file exists, otherwise loads pretrained weights
- Uses `dataset_split/` for train/val splits

---

## Logging
- All major steps (data prep, training, loading, prediction) are logged to the console.
- Device (CPU/GPU) is logged.
- Warnings about model training/loading are shown.

---

## API Testing
- Use the provided `amjad.postman_collection.json` in Postman to test all endpoints.
- For image prediction, use the `Predict Image Model 2` request and upload a sample image file.

---

## Notes
- The API is for development/testing. For production, use a WSGI server (e.g., gunicorn) and proper security.
- If you add new classes/images, delete `dataset_split/` and `skin_disease_model2.pth` to force a new split and retrain.
- Ensure you have enough disk space for dataset splits and model files.

---

## Troubleshooting
- **Slow training/inference:** Running on CPU is normal if no GPU is available. For faster performance, use a machine with an NVIDIA GPU and CUDA drivers.
- **Missing dependencies:** Run `pip install -r requirements.txt`.
- **Model not updating:** Delete `skin_disease_model2.pth` to retrain.
- **Dataset issues:** Ensure your dataset is organized by class folders.

---

## License
This project is for educational and research purposes.