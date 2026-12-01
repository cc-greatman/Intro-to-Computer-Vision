import os
import sys

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import PIL
import torch
import torchvision
from PIL import Image
from torchvision import transforms

# It's a good idea to print out version numbers for the libraries including python
# so anyone that want to review the work can do so
print("Platform:", sys.platform)
print("Python version:", sys.version)
print("---")
print("matplotlib version:", matplotlib.__version__)
print("pandas version:", pd.__version__)
print("PIL version:", PIL.__version__)
print("torch version:", torch.__version__)
print("torchvision version:", torchvision.__version__)


# A simple tensor from a var
my_values = [[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]]
my_tensor = torch.Tensor(my_values)

# We can also identify which hardware the tensor is stored on
hardware_ = my_tensor.device
print("Tensor Device",hardware_,"\n")

# For faster and bigger model building, we check if GPUs or MPS are available
cuda_gpus_available = torch.cuda.is_available()

# Checking if GPUs are available via MPS
mps_available = torch.backends.mps.is_available()

print("Cuda GPUs available: ", cuda_gpus_available, "\n",
      "mps GPUS available:", mps_available)

# We can change tensor's device too for faster building
mps = torch.device('mps')
my_tensor = my_tensor.to(mps)
print("New tensor device: ", my_tensor.device)

# Slicing tensor
num_samples = my_tensor.shape[0]
split_idx = int(num_samples / 2)
left_tensor = my_tensor[:split_idx]
right_tensor = my_tensor[split_idx:]

# Performing mathematical operations on tensor
# Perfoming additions on tensor
operator_summed = left_tensor + right_tensor
method_summed = left_tensor.add(right_tensor)

print("Operator Summed Tensor: ", operator_summed, "\n",
      "Method Summed Tensor: ", method_summed)

# Performing Elementwise multiplication on Tensor
ew_operation = left_tensor * right_tensor
ew_method = left_tensor.mul(right_tensor)

print("Elementwise multiplied operator Tensor: ", ew_operation, "\n",
      "Elementwise multiplied method Summed Tensor: ", ew_method)

# We can also perform matrix multiplications
# Defining new tensors
new_left = torch.Tensor([[2, 5], [7, 9]])
new_right = torch.Tensor([[9], [10]])

# Performing the operations on the tensors
mm_operator = new_left @ new_right
mm_method = new_left.matmul(new_right)

print("Matrix mult operation: ", mm_operator, "\n",
      "Matrix mult method: ", mm_method)

tensor_mean = my_tensor.mean()

# Getting the mean across columns of a tensor
# 1 - rows & 0 - columns
cols_mean = my_tensor.mean(dim=[0])

# Defining path for the images
antelope_path = os.path.join("data", "train_features", "ZJ002533.jpg")

image_pil = Image.open(antelope_path)
image_pil.show()

