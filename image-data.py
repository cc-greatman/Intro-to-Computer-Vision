from utils import *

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
# fig, ax = plt.subplots(figsize=(16, 8))

# ax.bar(class_distro.index, class_distro.values)
# ax.set_xlabel("Classes of Image")
# ax.set_ylabel("Distribution among classes")
# ax.set_title("Class distribution, Multiclass training set")
# plt.xticks(rotation=45)
# plt.tight_layout()
# plt.show()

# Define the path for an image file
hog_image_path = os.path.join(train_dir, "hog", "ZJ000072.jpg")
antelope_image_path = os.path.join(train_dir, "antelope_duiker", "ZJ002533.jpg")

# We can also use PIL to get info/ attributes about the image
hog_image = Image.open(hog_image_path)
antelope_image = Image.open(antelope_image_path)

# Getting the image dimensions with size(wxh)
hog_size = hog_image.size
hog_mode = hog_image.mode

# Looking at attributes of a picture in a dataset is actually very important
# because images must have the same size and mode before they can trained with a model

# Loading Tensors(Converting the images to tensor)
hog_tensor = transforms.ToTensor()(hog_image)

# When getting the shapes of image tensors, [CC, w, h]
# Where CC - color channel, W - width of image, H - Height
print("Hog tensor shape:", hog_tensor.shape, "\n", \
      "Hog tensor device:", hog_tensor.device, "\n", \
      "Hog tensor type:", type(hog_tensor), "\n", \
      "Hog tensor dtype", hog_tensor.dtype)

# We can also calculate the mininimum and maximum values of tensors
# using .amax() and .amin()
min_channel_val = hog_tensor.amin()
max_channel_val = hog_tensor.amax()

print(min_channel_val)
