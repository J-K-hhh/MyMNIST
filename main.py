import tkinter as tk
from tkinter import Canvas, Button
import numpy as np
from PIL import Image, ImageDraw
import tensorflow as tf

model = tf.keras.models.load_model('mnist_cnn_model.keras')

root = tk.Tk()
root.title("Handwritten Digit Recognition")

canvas = Canvas(root, width=280, height=280, bg="white")
canvas.pack()
image = Image.new("L", (280, 280), 0)
draw = ImageDraw.Draw(image)

def paint(event):
    x, y = event.x, event.y
    canvas.create_oval(x, y, x + 10, y + 10, fill="black", outline="black")
    draw.ellipse([x, y, x + 10, y + 10], fill="white")

def clear_canvas():
    canvas.delete("all")
    draw.rectangle([0, 0, 280, 280], fill="black")

def predict_digit():
    img = image.resize((28, 28))
    img = np.array(img)
    img = img.reshape(1, 28, 28, 1).astype('float32') / 255.0
    prediction = model.predict(img)
    digit = np.argmax(prediction)
    confidence = np.max(prediction)
    result_label.config(text=f"Prediction: {digit}, Confidence: {confidence:.2f}")

canvas.bind("<B1-Motion>", paint)

clear_button = Button(root, text="Clear", command=clear_canvas)
clear_button.pack(side=tk.LEFT)
predict_button = Button(root, text="Predict", command=predict_digit)
predict_button.pack(side=tk.RIGHT)

result_label = tk.Label(root, text="Prediction: ", font=("Arial", 16))
result_label.pack()
root.mainloop()
