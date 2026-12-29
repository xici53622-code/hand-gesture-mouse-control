import os
import json
import cv2
import numpy as np
import torch
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from PIL import Image
import torch.nn as nn
import torch.optim as optim
from litehrnet import LiteHRNet  # 假设 LiteHRNet 的定义在 LiteHRnet.py 中
try:
    from resnet50 import Bottleneck, ResNet  # optional custom ResNet
except ImportError:  # fallback to torchvision implementation
    from torchvision.models.resnet import Bottleneck, ResNet

# 定义数据集文件夹和注释文件的路径
base_path = "data/hand_classify"
categories = ["Drag_and_drop", "move", "right_click", "left_click"]

annotation_files = {
    "Drag_and_drop": os.path.join(base_path, "Drag_and_drop.json"),
    "move": os.path.join(base_path, "move.json"),
    "right_click": os.path.join(base_path, "right_click.json"),
    "left_click": os.path.join(base_path, "left_click.json")
}

# 初始化用于保存数据和标签的列表
data = []
labels = []

# 定义数据增强转换
augmentation_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.RandomRotation(20),
    transforms.RandomResizedCrop(256, scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor()
])

# 遍历每个类别的文件夹及其对应的注释文件
for category in categories:
    folder_path = os.path.join(base_path, category)
    annotation_file = annotation_files[category]
    label = categories.index(category)

    # 加载注释 JSON 文件
    with open(annotation_file, "r", encoding="utf-8") as f:
        annotations = json.load(f)

    # 提取 "_via_img_metadata" 字段
    image_annotations = annotations["_via_img_metadata"]

    # 遍历文件夹中的所有图像
    for img_name in os.listdir(folder_path):
        if img_name.endswith(".jpg"):
            img_path = os.path.join(folder_path, img_name)
            img = cv2.imread(img_path)
            if img is None:
                print(f"Warning: Unable to read image {img_path}. Skipping this file.")
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            # 通过移除文件名后缀来标准化图像名称
            img_base_name = os.path.splitext(img_name)[0]

            # 在注释 JSON 中查找匹配的键
            matching_key = None
            for key in image_annotations.keys():
                if key.startswith(img_base_name):  # 忽略额外后缀匹配基础名称
                    matching_key = key
                    break

            # 如果找到匹配项，继续处理图像
            if matching_key:
                # 从注释中提取区域
                regions = image_annotations[matching_key]["regions"]
                for region in regions:
                    shape_attributes = region["shape_attributes"]
                    if shape_attributes["name"] == "rect":
                        x = shape_attributes["x"]
                        y = shape_attributes["y"]
                        width = shape_attributes["width"]
                        height = shape_attributes["height"]

                        # 从图像中裁剪手部区域
                        hand_img = img[y:y + height, x:x + width]
                        hand_img = cv2.resize(hand_img, (256, 256))  # 调整大小以适应模型输入尺寸

                        # 将裁剪后的图像和标签添加到数据集中
                        data.append(hand_img)
                        labels.append(label)

                        # 进行数据增强以增加图像数量
                        for _ in range(5):  # 生成每个图像的 5 个增强版本
                            augmented_img = augmentation_transform(hand_img)
                            augmented_img = augmented_img.numpy().transpose((1, 2, 0))  # 转换回 numpy 格式
                            data.append(augmented_img)
                            labels.append(label)

# 将列表转换为 numpy 数组
data = np.array(data, dtype="float32") / 255.0  # 归一化像素值
labels = np.array(labels)

# 确保数据和标签不为空
if len(data) == 0 or len(labels) == 0:
    raise ValueError("No valid images found in the dataset. Please verify the dataset structure and annotation files.")

# 将数据划分为训练集和验证集
trainX, testX, trainY, testY = train_test_split(data, labels, test_size=0.2, random_state=42)

# 将 numpy 数组转换为 PyTorch 张量
trainX = torch.tensor(trainX).permute(0, 3, 1, 2)  # 改为 [B, C, H, W]
testX = torch.tensor(testX).permute(0, 3, 1, 2)
trainY = torch.tensor(trainY, dtype=torch.long)
testY = torch.tensor(testY, dtype=torch.long)

# 为训练和验证创建 DataLoader
train_loader = DataLoader(list(zip(trainX, trainY)), batch_size=32, shuffle=True)
test_loader = DataLoader(list(zip(testX, testY)), batch_size=32, shuffle=False)

# 设备配置
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# 加载预训练的 LiteHRNet 模型
litehrnet_model = LiteHRNet(in_channels=3, num_keypoints=21).to(device)
litehrnet_model.load_state_dict(torch.load('weights/litehrnet_best_model.pth')['model_state_dict'])  # 确保加载的是最优模型参数
litehrnet_model.eval()  # 设置为评估模式

# 定义用于分类的 ResNet 模型
block_num = [3, 4, 6, 3]
model = ResNet(Bottleneck, block_num, num_classes=4).to(device)

# 修改ResNet输入适配的卷积层，保持LiteHRNet输出不变，调整ResNet输入适配
model.input_adapter = nn.Sequential(
    nn.Conv2d(21, 64, kernel_size=1, stride=1, bias=False),  # 调整通道数为64
    nn.BatchNorm2d(64),
    nn.ReLU(inplace=True),
    nn.Upsample(size=(224, 224), mode='bilinear', align_corners=False)  # 调整尺寸为224x224
).to(device)

# 定义损失函数和优化器
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 从图像中提取关键点特征的函数
def extract_keypoints(images):
    keypoints_features = []
    with torch.no_grad():
        for image in images:
            keypoints_heatmap = litehrnet_model(image.unsqueeze(0))  # [1, 21, H, W]
            keypoints_features.append(keypoints_heatmap)  # 保持为4D形状
    return torch.cat(keypoints_features, dim=0)  # 返回 [B, 21, H, W]

# 训练 ResNet 模型
num_epochs = 1
best_loss = float('inf')
for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        # 从 LiteHRNet 提取关键点特征
        keypoints_features = extract_keypoints(images)  # [B, 21, H, W]

        # 前向传播
        # 直接输入模型，因为 `model` 的 `forward` 已经包括 `input_adapter`
        outputs = model(keypoints_features)  # [B, num_classes]
        loss = criterion(outputs, labels)

        # 反向传播和优化
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    avg_loss = running_loss / len(train_loader)
    accuracy = 100 * correct / total

    print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {avg_loss:.4f}, Accuracy: {accuracy:.2f}%")

    # 保存最优模型
    if avg_loss < best_loss:
        best_loss = avg_loss
        torch.save(model.state_dict(), 'resnet_best_model.pth')
        print(f"Saved best model with loss: {avg_loss:.4f}")
