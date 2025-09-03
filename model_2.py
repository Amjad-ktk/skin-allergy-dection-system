import os
import shutil
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from PIL import Image
import logging
import torch.nn.functional as F

# Setup logging
logging.basicConfig(level=logging.INFO, format='[%(asctime)s] %(levelname)s: %(message)s')

# Local dataset and model paths
root_dir = "dataset/1. Eczema 1677"  # Example: use one class for demo, update as needed
root_dir_parent = "dataset"  # Use all classes in dataset
output_train = "dataset_split/train"
output_val = "dataset_split/val"
model_path = "skin_disease_model2.pth"

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

def prepare_data():
    logging.info('Preparing data splits...')
    if os.path.exists(output_train) and os.path.exists(output_val):
        logging.info('Data splits already exist. Skipping data preparation.')
        return
    os.makedirs(output_train, exist_ok=True)
    os.makedirs(output_val, exist_ok=True)
    for class_name in os.listdir(root_dir_parent):
        class_dir = os.path.join(root_dir_parent, class_name)
        if not os.path.isdir(class_dir):
            continue
        images = [os.path.join(class_dir, fname) for fname in os.listdir(class_dir)]
        train_imgs, val_imgs = train_test_split(images, test_size=0.2, random_state=42)
        os.makedirs(os.path.join(output_train, class_name), exist_ok=True)
        os.makedirs(os.path.join(output_val, class_name), exist_ok=True)
        for img in train_imgs:
            shutil.copy(img, os.path.join(output_train, class_name))
        for img in val_imgs:
            shutil.copy(img, os.path.join(output_val, class_name))
    logging.info('Data preparation complete.')

def get_class_names():
    dataset = datasets.ImageFolder(output_train)
    return dataset.classes

def train_model():
    logging.info('Starting model training...')
    prepare_data()
    train_dataset = datasets.ImageFolder(output_train, transform=transform)
    val_dataset = datasets.ImageFolder(output_val, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    class_names = train_dataset.classes
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f'Using device: {device}')
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, len(class_names))
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    for epoch in range(5):
        model.train()
        running_loss = 0.0
        correct = 0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            correct += (outputs.argmax(1) == labels).sum().item()
        acc = correct / len(train_dataset)
        logging.info(f"Epoch {epoch+1}, Loss: {running_loss:.4f}, Accuracy: {acc:.4f}")
    model.eval()
    torch.save({
        'model_state_dict': model.state_dict(),
        'class_names': class_names
    }, model_path)
    logging.info(f"Model trained and saved to {model_path}")
    return model, class_names

def load_model2():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not os.path.exists(model_path):
        logging.info('No pretrained model found. Training a new model...')
        model, class_names = train_model()
    else:
        logging.info(f'Loading pretrained model from {model_path}...')
        checkpoint = torch.load(model_path, map_location=device)
        class_names = checkpoint['class_names']
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        model.fc = nn.Linear(model.fc.in_features, len(class_names))
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(device)
        model.eval()
        logging.info('Model loaded and ready for inference.')
    return model, class_names

def predict_image_model2(image_path):
    logging.info(f'Predicting for image: {image_path}')
    model, class_names = load_model2()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    image = Image.open(image_path).convert('RGB')
    img_tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(img_tensor)
        _, predicted = torch.max(outputs, 1)
    prediction = class_names[predicted.item()]
    logging.info(f'Prediction result: {prediction}')
    return prediction

def predict_image_model2_with_confidence(image_path):
    logging.info(f'Predicting for image: {image_path}')
    model, class_names = load_model2()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    image = Image.open(image_path).convert('RGB')
    img_tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(img_tensor)
        probs = F.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probs, 1)
    prediction = class_names[predicted.item()]
    confidence_value = confidence.item()
    logging.info(f'Prediction result: {prediction}, Confidence: {confidence_value:.4f}')
    return prediction, confidence_value
