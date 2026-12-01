import os
import sys

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import torch
import torchvision
from PIL import Image
from torchvision import transforms

# Defining the filepath for training
data_dir = os.path.join("data", "data_multiclass")
train_dir = os.path.join(data_dir, "train")

# Creating a list of dir inside the train dir
class_subdirectories = os.listdir(train_dir)

# Using for loop to populate a dictionary of passes
class_distributions_dict = {}

for subdirectory in class_subdirectories:
    dir = os.path.join(train_dir, subdirectory)
    # Get the directory and total number of files in there
    files = len(os.listdir(dir))
    class_distributions_dict[subdirectory] = files

class_distro = pd.Series(class_distributions_dict)

# Using a barchart to visualize
fig, ax = plt.subplots(figsize=(16, 8))

ax.bar(class_distro.index, class_distro.values)
ax.set_xlabel("Classes of Image")
ax.set_ylabel("Distribution among classes")
ax.set_title("Class sitribution, Multiclass training set")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
