from utils import *

# It's a good idea to print out version numbers for the libraries including python
# so anyone that want to review the work can do so
# print("Platform:", sys.platform)
# print("Python version:", sys.version)
# print("---")
# print("Opencv version", cv2.__version__)
# print("Numpy version", np.__version__)
# print("matplotlib version:", matplotlib.__version__)
# print("pandas version:", pd.__version__)
# print("PIL version:", PIL.__version__)
# print("torch version:", torch.__version__)
# print("torchinfo version", torchinfo.__version__)
# print("torchvision version:", torchvision.__version__)
# print("scikit version", sklearn.__version__)
# print("tqdm version", tqdm__version__)

# We use the device variable to set the location of our data and model
if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

print(f"\nUsing {device} device\n")

# Since we are doing a binary classification, we are determining if the 
# images are blanks or hogs
labels = ['blank', 'hog']

# Defining the image path for the hog and blank images
hog_path = os.path.join(train_dir, labels[1])
hog_images = os.listdir(hog_path)
blank_path = os.path.join(train_dir, labels[0])
blank_images = os.listdir(blank_path)

# Displaying an image path to better understand what images we are using
single_blank = blank_images[0]
single_hog = hog_images[0]

single_blank_path = os.path.join(blank_path, single_blank)
single_hog_path = os.path.join(hog_path, single_hog)

# Using PIL to inspect
hog_image = Image.open(single_hog_path)
blank_image = Image.open(single_blank_path)

# Defining the transformation to be apllied to images
transform = transforms.Compose(
    [
        ConvertToRGB(), # Convert images to RGB format if not already
        transforms.Resize((224, 224)), # Resize images to 224x224(rem all imgs must be equal in size and mode)
        transforms.ToTensor() # Converts images to tensors
    ]
)

# Loading the datasets using 'ImageFolder' and applying tensor transforms to it
dataset = datasets.ImageFolder(root=train_dir, transform=transform)

# Since we will be doing binary classification, there will be only 2 distinct numbers, 
# 0 and 1.
im = dataset.imgs
distinct_classes = {x[1] for x in im}

# Setting a random seed for reproducibility
g = torch.Generator()
g.manual_seed(42)

# Splitting the dataset with an 80/20 split
train_data, val_data = random_split(dataset, [0.8, 0.2], generator=g)

# Inspecting length of training dataset
# print(f"Length of training dataset: {len(train_data)}")

# Using a visualization to show how the breakdown of the two classes
# The function below goes through the dataset and counts how many images are in each class
def class_counts(dataset):
    c = Counter(x[1] for x in tqdm(dataset))
    class_to_index = dataset.dataset.class_to_idx
    return pd.Series({cat:c[idx] for cat, idx in class_to_index.items()})

train_counts = class_counts(train_data)
val_counts = class_counts(val_data)

# Now we use the dataloader to prep the dataset for training
# Also we define a batch size
batch_size = 32
train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, generator=g)
val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=True, generator=g)