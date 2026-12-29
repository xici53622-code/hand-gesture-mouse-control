import os
import json
import cv2
import numpy as np
import torch
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

# Defining paths for dataset folders and json annotations
base_path = "data/hand_classify"
categories = ["Drag_and_drop", "move", "right_click", "left_click"]

annotation_files = {
    "Drag_and_drop": os.path.join(base_path, "Drag_and_drop.json"),
    "move": os.path.join(base_path, "move.json"),
    "right_click": os.path.join(base_path, "right_click.json"),
    "left_click": os.path.join(base_path, "left_click.json")
}

# Initialize lists to hold data and labels
data = []
labels = []

# Define a data augmentation transformation
augmentation_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.RandomRotation(20),
    transforms.RandomResizedCrop(256, scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor()
])

# Iterate over each category folder and its respective annotation file
for category in categories:
    folder_path = os.path.join(base_path, category)
    annotation_file = annotation_files[category]
    label = categories.index(category)

    # Load the annotation JSON
    with open(annotation_file, "r", encoding="utf-8") as f:
        annotations = json.load(f)

    # Extract the "_via_img_metadata" field from the JSON
    image_annotations = annotations["_via_img_metadata"]

    # Iterate through all images in the folder
    for img_name in os.listdir(folder_path):
        if img_name.endswith(".jpg"):
            img_path = os.path.join(folder_path, img_name)
            img = cv2.imread(img_path)
            if img is None:
                print(f"Warning: Unable to read image {img_path}. Skipping this file.")
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            # Standardize the image name by removing the extra suffix after the filename
            img_base_name = os.path.splitext(img_name)[0]

            # Search for a matching key in the annotation JSON
            matching_key = None
            for key in image_annotations.keys():
                if key.startswith(img_base_name):  # Match base name ignoring extra suffix
                    matching_key = key
                    break

            # If a match is found, proceed with processing the image
            if matching_key:
                # Extract regions from annotations
                regions = image_annotations[matching_key]["regions"]
                for region in regions:
                    shape_attributes = region["shape_attributes"]
                    if shape_attributes["name"] == "rect":
                        x = shape_attributes["x"]
                        y = shape_attributes["y"]
                        width = shape_attributes["width"]
                        height = shape_attributes["height"]

                        # Crop the hand region from the image
                        hand_img = img[y:y + height, x:x + width]
                        hand_img = cv2.resize(hand_img, (256, 256))  # Resize to fit the model input size

                        # Add the cropped image and label to the dataset
                        data.append(hand_img)
                        labels.append(label)

                        # Perform data augmentation to increase the number of images
                        for _ in range(5):  # Generate 5 augmented versions of each image
                            augmented_img = augmentation_transform(hand_img)
                            augmented_img = augmented_img.numpy().transpose((1, 2, 0))  # Convert back to numpy format
                            data.append(augmented_img)
                            labels.append(label)

# Convert lists to numpy arrays
data = np.array(data, dtype="float32") / 255.0  # Normalize pixel values
labels = np.array(labels)

# Ensure data and labels are not empty
if len(data) == 0 or len(labels) == 0:
    raise ValueError("No valid images found in the dataset. Please verify the dataset structure and annotation files.")

# Split the data into training and validation sets
trainX, testX, trainY, testY = train_test_split(data, labels, test_size=0.2, random_state=42)

# Summary of data preparation
print(f"Total images: {len(data)}")
print(f"Training images: {len(trainX)}")
print(f"Validation images: {len(testX)}")
