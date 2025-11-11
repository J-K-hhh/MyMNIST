# Handwritten Digit Recognition GUI

This repository contains two Python scripts that together deliver a full workflow for handwritten digit recognition on the MNIST dataset:

- `CreateModel.py` trains a convolutional neural network (CNN) on MNIST and saves the model to `mnist_cnn_model.keras`.
- `main.py` launches a lightweight Tkinter canvas that lets you draw digits with a mouse / trackpad and classifies them in real time using the saved model.

The project is ideal for experimenting with TensorFlow/Keras, exploring how convolutional networks interpret hand-drawn digits, or demonstrating an end-to-end ML prototype with a tangible UI.

## Features

- TensorFlow CNN architecture with three convolution blocks and dense classifier head.
- Training pipeline that normalizes MNIST data, performs validation split, and reports final accuracy.
- Simple Tkinter drawing surface that converts sketches to 28×28 grayscale input for the network.
- Prediction readout with class label and confidence score.

## Getting Started

### Prerequisites

- Python 3.9 (the project has been validated only on 3.9; other versions may hit TensorFlow binary mismatches.)
- A virtual environment is recommended to keep dependencies isolated.

### Installation

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Training the Model

`main.py` expects a trained Keras model file named `mnist_cnn_model.keras` in the project root. If you do not already have one, run the training script (this downloads MNIST automatically):

```bash
python CreateModel.py
```

The script trains for the epochs you enter with a batch size of 80 and saves the resulting model; feel free to tweak the hyperparameters for faster experiments.

### Running the Digit Recognizer

```bash
python main.py
```

1. Draw a digit (0–9) inside the white canvas using the left mouse button.
2. Click **Predict** to classify the sketch; the label and confidence score appear below the canvas.
3. Use **Clear** to reset the canvas for the next digit.

The GUI resizes your drawing to 28×28 grayscale, normalizes the pixel values, and feeds the tensor directly into the CNN.

## Repository Structure

```
.
├── CreateModel.py      # MNIST CNN training script
├── main.py             # Tkinter GUI that loads the saved model
├── mnist_cnn_model.keras (generated)  # Saved Keras model (not versioned)
├── requirements.txt
└── README.md
```

## Troubleshooting

- **Model file missing**: Ensure `mnist_cnn_model.keras` exists before running `main.py`. Re-run `CreateModel.py` if necessary.
- **TensorFlow installation issues**: Use a Python version officially supported by your platform (Apple Silicon requires `tensorflow-macos`). Consult the TensorFlow install guide if pip fails.
- **Laggy UI**: Training uses the CPU by default; consider fewer epochs or enabling GPU support in TensorFlow for faster experimentation.

## License

Released under the MIT License. See [LICENSE](LICENSE) for details.
