import os
import sys
import locale
import tkinter as tk
from tkinter import filedialog, Label, Button
from PIL import Image, ImageTk
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import cv2

# Set UTF-8 encoding
os.environ["PYTHONIOENCODING"] = "utf-8"
sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')
locale.setlocale(locale.LC_ALL, 'en_US.UTF-8')

# Load the trained MobileNetV2 model
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gui_testing", "model.keras")
model = load_model(MODEL_PATH)

# Image preprocessing function (matches MobileNetV2 input requirements)
def preprocess_image(image_path):
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # Convert to RGB
    img = cv2.resize(img, (224, 224))  # Resize to MobileNetV2 input size
    img = img / 255.0  # Normalize pixel values
    return np.expand_dims(img, axis=0)  # Add batch dimension

# Function to predict tyre condition
def predict_image():
    file_path = filedialog.askopenfilename(filetypes=[("Image Files", "*.jpg *.jpeg *.png")])
    if file_path:
        img = preprocess_image(file_path)
        prediction = model.predict(img)[0][0]  # Extract single prediction value
        
        # Set threshold (assumes model outputs probability between 0-1)
        result = "Good Tyre" if prediction > 0.5 else "Defective Tyre"
        advice = "✅ Tyre is in good condition." if result == "Good Tyre" else "⚠️ Please replace the tyre immediately!"
        
        # Display image and result
        display_image(file_path)
        result_label.config(text=f"🔍 Result: {result}")
        advice_label.config(text=f"📝 Advice: {advice}")

# Function to display uploaded image
def display_image(image_path):
    img = Image.open(image_path)
    img = img.resize((224, 224))
    img = ImageTk.PhotoImage(img)
    image_label.config(image=img)
    image_label.image = img

# Initialize GUI
root = tk.Tk()
root.title("Tyre Defect Inspection")
root.geometry("500x600")
root.configure(bg="white")

# UI Elements
title_label = Label(root, text="🛞 Tyre Defect Inspection", font=("Arial", 18, "bold"), bg="white")
title_label.pack(pady=10)

image_label = Label(root, bg="white")
image_label.pack(pady=10)

upload_button = Button(root, text="📤 Upload Tyre Image", command=predict_image, font=("Arial", 12), bg="#4CAF50", fg="white")
upload_button.pack(pady=10)

result_label = Label(root, text="🔍 Result: ", font=("Arial", 14, "bold"), bg="white", fg="#333")
result_label.pack(pady=10)

advice_label = Label(root, text="📝 Advice: ", font=("Arial", 14), bg="white", fg="#555")
advice_label.pack(pady=10)

# Run the GUI
root.mainloop()