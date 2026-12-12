import torch
import cv2
import ultralytics
import numpy as np
import pandas as pd
import streamlit
import psutil

print("=" * 45)
print("ENVIRONMENT VERIFICATION")
print("=" * 45)

print("PyTorch:", torch.__version__)
print("OpenCV:", cv2.__version__)
print("Ultralytics:", ultralytics.__version__)
print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
print("Streamlit:", streamlit.__version__)

print("\nHardware Information")

print("CUDA Available:", torch.cuda.is_available())
print("MPS Available:", torch.backends.mps.is_available())

memory = psutil.virtual_memory()

print("Total RAM:", round(memory.total / 1024**3, 2), "GB")
print("Available RAM:", round(memory.available / 1024**3, 2), "GB")

print("\nEnvironment verified successfully!")