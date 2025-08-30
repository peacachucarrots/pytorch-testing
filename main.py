# Credit: https://www.youtube.com/watch?v=tHL5STNJKag
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import transforms
from torchvision.datasets import ImageFolder
import timm

class FloraDataset(Dataset):
    def __init__(self, data_dir, transform=None):
        """
        :param data_dir: directory which contains subdirectories of classnames,
        with each subdirectory containing images of that class
        :param transform: normalizes all images to certain specification
        """
        self.data = ImageFolder(data_dir, transform=transform)

    def __len__(self):
        """Returns total number of images in the set"""
        return len(self.data)

    def __getitem__(self, idx):
        """Returns a specific image, and the class which it belongs to"""
        return self.data[idx]

    @property
    def classes(self):
        return self.data.classes


class SimpleFloraClassifier(nn.Module):
    def __init__(self, num_classes=7):
        super(SimpleFloraClassifier, self).__init__()

        # Use pre-trained model
        self.base_model = timm.create_model('efficientnet_b0', pretrained=True)
        # Remove unnecessary layer that the pre-trained model has
        self.features = nn.Sequential(*list(self.base_model.children())[:-1])
        enet_out_size = 1280
        # Replace last layer with our own classes / output
        self.classifier = nn.Linear(enet_out_size, num_classes)

    def forward(self, x):
        x = self.features(x)
        output = self.classifier(x)
        return output

# Enable GPU training
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)

# Initialize datasets
train_folder = 'images/train'
valid_folder = 'images/valid'
test_folder = 'images/test'

transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor()
])

# Aggregate and normalize all images into dataset object
train_dataset = FloraDataset(train_folder, transform=transform)
valid_dataset = FloraDataset(valid_folder, transform=transform)
test_dataset = FloraDataset(test_folder, transform=transform)

# Model trains much faster in batches compared to one image at a time
# DataLoader can assemble next batch of 32 images in parallel in the background
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
valid_loader = DataLoader(valid_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=True)

model = SimpleFloraClassifier()
model.to(device)
# Loss function
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)
# Lists to keep track of training and validation losses
train_losses, valid_losses = [], []

# Training loop
num_epochs = 5
for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * images.size(0)
    train_loss = running_loss / len(train_loader.dataset)
    train_losses.append(train_loss)

    # Validation phase
    model.eval()
    running_loss = 0.0
    with torch.no_grad():
        for images, labels in valid_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * images.size(0)
    valid_loss = running_loss / len(valid_loader.dataset)
    valid_losses.append(valid_loss)

    # Training and validation loss should both decrease after each epoch
    print(f"Epoch {epoch+1}/{num_epochs} - Train loss: {train_loss}, Valid loss: {valid_loss}")

# Visualize results
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np

def preprocess_image(image_path, transform):
    image = Image.open(image_path).convert("RGB")
    return image, transform(image).unsqueeze(0)

def predict(model, image_tensor, device):
    model.eval()
    with torch.no_grad():
        image_tensor = image_tensor.to(device)
        outputs = model(image_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
    return probabilities.cpu().numpy().flatten()

def visualize_predictions(original_image, probabilities, class_names):
    fig, axarr = plt.subplots(1, 2, figsize=(14, 7))

    # Display image
    axarr[0].imshow(original_image)
    axarr[0].axis("off")

    # Display predictions
    axarr[1].barh(class_names, probabilities)
    axarr[1].set_xlabel("Probability")
    axarr[1].set_title("Species predictions")
    axarr[1].set_xlim(0, 1)

    plt.tight_layout()
    plt.show()

# Test random test images
from glob import glob
test_images = glob("images/test/*/*")
test_examples = np.random.choice(test_images, 10)

for example in test_examples:
    original_image, image_tensor = preprocess_image(example, transform)
    probabilities = predict(model, image_tensor, device)

    class_names = test_dataset.classes
    visualize_predictions(original_image, probabilities, class_names)