import cv2
import torch
import numpy as np
import pyautogui
from litehrnet import LiteHRNet  # 导入自定义的 LiteHRNet 模型
from resnet50 import ResNet, Bottleneck  # 导入自定义的 ResNet 模型

# GPU 设备指定
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# 加载预训练好的 LiteHRNet 模型
litehrnet_model = LiteHRNet(in_channels=3, num_keypoints=21).to(device)
litehrnet_model.load_state_dict(torch.load('weights/litehrnet_best_model.pth'))
litehrnet_model.eval()

# 加载手势分类的 ResNet 模型
block_num = [3, 4, 6, 3]
gesture_model = ResNet(Bottleneck, block_num, num_classes=4).to(device)
gesture_model.load_state_dict(torch.load('resnet_best_model.pth'))
gesture_model.eval()

# 打开摄像头
cap = cv2.VideoCapture(0)
screen_width, screen_height = pyautogui.size()

def preprocess_image(image):
    """
    将输入图像进行预处理以适应 LiteHRNet 模型输入。
    :param image: 输入的图像
    :return: 预处理后的图像
    """
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # BGR 转 RGB
    image = cv2.resize(image, (256, 256))  # 调整尺寸
    image = image.astype(np.float32) / 255.0  # 归一化
    image = np.transpose(image, (2, 0, 1))  # [H, W, C] 转 [C, H, W]
    image = np.expand_dims(image, axis=0)  # 增加 batch 维度
    return torch.tensor(image, dtype=torch.float32).to(device)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 预处理图像以适应 LiteHRNet 输入
    preprocessed_image = preprocess_image(frame)

    # 使用 LiteHRNet 进行关键点检测
    with torch.no_grad():
        keypoints_heatmap = litehrnet_model(preprocessed_image)  # 输出为 [B, 21, H, W]
        B, K, H, W = keypoints_heatmap.size()
        keypoints_flat = keypoints_heatmap.view(B, K, -1)
        keypoints_indices = torch.argmax(keypoints_flat, dim=2)
        x_coords = keypoints_indices % W
        y_coords = keypoints_indices // W
        keypoints_coords = torch.stack((x_coords, y_coords), dim=2).view(B, -1)  # 展平为 [B, 42]

    # 使用 ResNet50 进行手势分类
    with torch.no_grad():
        gesture_prediction = gesture_model(keypoints_coords)
        gesture_class = torch.argmax(gesture_prediction, dim=1).item()

    # 根据手势类别控制鼠标
    if gesture_class == 0:  # 移动模式
        # 假设关键点8为食指（即 [8*2, 8*2+1] 代表食指的坐标）
        index_finger_x, index_finger_y = keypoints_coords[0][8*2:8*2+2]
        # 将坐标转换为屏幕坐标
        screen_x = index_finger_x.item() / W * screen_width
        screen_y = index_finger_y.item() / H * screen_height
        pyautogui.moveTo(screen_x, screen_y)
    elif gesture_class == 1:  # 左键点击
        pyautogui.click(button='left')
    elif gesture_class == 2:  # 右键点击
        pyautogui.click(button='right')
    elif gesture_class == 3:  # 鼠标拖拽
        pyautogui.mouseDown()
    else:  # 没有动作
        pyautogui.mouseUp()

    # 显示摄像头图像
    cv2.imshow('Hand Gesture Control', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# 释放摄像头和销毁窗口
cap.release()
cv2.destroyAllWindows()
