import numpy as np
import pandas as pd
from PIL import Image
# Simple Python script unrelated to current code
print("Hello, this is a simple test script.")
print("Python environment works.")

import sys
print(f"Python version: {sys.version}")

import torch
print(f"PyTorch version: {torch.__version__}")

# Simple arithmetic
a = 5
b = 3
print(f"{a} + {b} = {a + b}")
print(f"{a} * {b} = {a * b}")

# Create a small tensor
x = torch.randn(2, 3)
print(f"Random tensor shape: {x.shape}")
print(f"Tensor sum: {x.sum()}")

print("Script executed successfully.")
