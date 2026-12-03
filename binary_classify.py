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

# We use the dataloader to prep the dataset for training
# When we use the dataloader to prep the dataset for training, we only shuffle the training dataset, not the validation dataset. 
# This is because we want to keep the validation dataset consistent for evaluation purposes.
# The DataLoader object for the training dataset that makes it easy to iterate over batches
train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, generator=g)
val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False, generator=g)

# Now we prepare the image for training. We flatten the images and prep for training
# First we use the DataLoader objects to confirm iterability of the images
data_iter = iter(train_data)
images, labels = next(data_iter)

# Flatten the images here so the model can process the image for training as it can't do so in a 3D state
flatten = nn.Flatten()
tensor_flatten = flatten(images)

# Here we use the image size from the transformer
width = 224
height = 224

model = nn.Sequential(
    nn.Flatten(), # Flatten all images before traing
    nn.Linear(3 * height * width, 512), # Input layer
    nn.ReLU(), # Activation layer
    nn.Linear(512, 128), # Second hidden layer
    nn.ReLU()
)

# Defining the last layer
output_layer = nn.Linear(128, 2)
model.append(output_layer)

# Also since GPU run and train models quickly, change the tensor device to GPU
model.to(device)

# Using the summary function to get a good look at the internals of our model
# summary(model, input_size=(batch_size, 3, height, width))

# Setting the loss function to be used for the model
loss_fn = nn.CrossEntropyLoss()

# Setting the optimizer to be used for updating weights
optimizer = optim.Adam(model.parameters(), lr=0.001)

def train_epoch(model, data_loader, loss_fn, optimizer, machine=device):
    training_loss = 0.0 # Initializing the training loss variable

    model.train() # Set the model to training mode


    # The tqdm function that is wrapped around the data_loader will give us a progress bar that 
    # fills up as we process the data
    for inputs, targets in tqdm(data_loader, desc="Training", leave=False):
            # Set the gradients to zero
            optimizer.zero_grad()

            # Unpack images (X) and labels (Y) and attache those to the tensors
            # of their devices
            inputs = inputs.to(machine)
            targets = targets.to(machine)

            # Making a forward pass to obtain logits in order to enable loss calculation
            outputs = model(inputs)
            loss = loss_fn(outputs, targets) 

            # Calculating the gradient from the loss and update the weights to continue training
            loss.backward()
            optimizer.step()

            # Incrementing the loss size for each respective batch
            training_loss += loss.item() * inputs.size(0)

    # Calculate the training loss for the epoch
    return training_loss / len(data_loader.dataset)

loss_value = train_epoch(model, train_loader, loss_fn, optimizer, device)

def predictions(model, data_loader, machine=device):
    # Store all predictions in this tensor
    all_probs = torch.tensor([]).to(machine)

    # Setting the model to prediction mode
    # This is the opposite of the train mode we set for the model in the train function
    model.eval()

    # Since the model is not training, there's no need for gradient calculation.
    # Disabling gradient calculation
    with torch.no_grad():

        # Iterate over the batches in the dataloader and make a forward pass
        for inputs, targets in tqdm(data_loader, desc="Predicting", leave=False):
            inputs = inputs.to(device)
            outputs = model(inputs)

            # The model produces logits, then the softmax function is used to convert the logits to 
            # probabilities and is then appended to the tensor 'all_probs'
            probs = F.softmax(outputs)
            all_probs = torch.cat((all_probs, probs), dim=0)
            
    return

# Running the function/predicition on the val dataset
proabilities_val = predictions(model, val_loader, device)
