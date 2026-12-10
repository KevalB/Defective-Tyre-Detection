import numpy as np
from PIL import Image, ImageTk
import tensorflow as tf
import tkinter as tk
from tkinter import ttk, filedialog
import os

# Load the model
model = tf.keras.models.load_model(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'gui_testing', 'model.keras'))

# Function to preprocess image for inference
def preprocess_image(image):
    image = tf.image.resize(image, (224, 224))  # Resize to match model input shape
    image = tf.expand_dims(image, 0)  # Add batch dimension
    return image

# Function to load and predict image
def load_and_predict_image(image_path):
    image = Image.open(image_path)  # Ensure image is in RGB format
    preprocessed_image = preprocess_image(image)
    predictions = model(preprocessed_image)
    prediction = np.where(predictions < 0.5, 0, 1).item()
    predict = "Perfect" if prediction == 1 else "Defected"
    return predict, image

class TyreHealthApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Tyres/Tires Health Checkup")
        self.root.geometry("800x600")
        
        # Style configuration
        style = ttk.Style()
        style.configure('TButton', padding=5, font=('Arial', 10))
        style.configure('TLabel', font=('Arial', 11))
        
        # Main frame
        main_frame = ttk.Frame(root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Title
        title = ttk.Label(main_frame, text="Tyres/Tires Health Checkup", font=('Arial', 16, 'bold'))
        title.grid(row=0, column=0, columnspan=2, pady=10)
        
        # Description
        description = ttk.Label(main_frame, text="Upload your tire image to check its Health", wraplength=500)
        description.grid(row=1, column=0, columnspan=2, pady=10)
        
        # Image display area
        self.image_label = ttk.Label(main_frame)
        self.image_label.grid(row=2, column=0, columnspan=2, pady=10)
        
        # Upload button
        upload_btn = ttk.Button(main_frame, text="Upload Image", command=self.upload_image)
        upload_btn.grid(row=3, column=0, columnspan=2, pady=10)
        
        # Result display
        self.result_var = tk.StringVar()
        result_label = ttk.Label(main_frame, textvariable=self.result_var, font=('Arial', 12, 'bold'))
        result_label.grid(row=4, column=0, columnspan=2, pady=10)
        
        # Example images section
        example_frame = ttk.LabelFrame(main_frame, text="Example Images", padding="10")
        example_frame.grid(row=5, column=0, columnspan=2, pady=10, sticky=(tk.W, tk.E))
        
        # Example images
        example_images = ["Defective-1.jpg", "Defective-2.jpg", "Defective-3.jpg",
                         "perfect1.jpg", "perfect2.jpg", "perfect3.jpg"]
        
        for i, img_name in enumerate(example_images):
            btn = ttk.Button(example_frame, text=img_name,
                           command=lambda x=img_name: self.load_example(x))
            btn.grid(row=i//3, column=i%3, padx=5, pady=5)
    
    def upload_image(self):
        file_path = filedialog.askopenfilename(
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.gif *.tiff")]
        )
        if file_path:
            self.process_image(file_path)
    
    def load_example(self, example_name):
        example_path = os.path.join(os.path.dirname(__file__), example_name)
        self.process_image(example_path)
    
    def process_image(self, image_path):
        # Get prediction and image
        prediction, image = load_and_predict_image(image_path)
        
        # Update result text
        self.result_var.set(f"Tire Condition: {prediction}")
        
        # Display image
        image = image.resize((300, 300), Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(image)
        self.image_label.configure(image=photo)
        self.image_label.image = photo  # Keep a reference!

if __name__ == "__main__":
    root = tk.Tk()
    app = TyreHealthApp(root)
    root.mainloop() 