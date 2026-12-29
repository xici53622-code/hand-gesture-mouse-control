import os, sys
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
import sys
import os
import cv2
import torch
import numpy as np
from PyQt5.QtWidgets import QApplication, QMainWindow, QLabel, QPushButton, QFileDialog, QVBoxLayout, QWidget, QComboBox, QHBoxLayout, QGroupBox
from PyQt5.QtCore import QTimer, Qt
from PyQt5.QtGui import QImage, QPixmap, QPalette, QBrush, QFont
from torchvision import models, transforms
from litehrnet import LiteHRNet

class GestureRecognitionApp(QMainWindow):
    def __init__(self):
        super().__init__()

        # 窗口设置
        self.setWindowTitle("智能手势识别系统 v1.0")
        self.setGeometry(100, 100, 1200, 800)

        # 图像显示标签
        self.label_video = QLabel(self)
        self.label_video.setFixedSize(640, 480)
        self.label_video.setStyleSheet("border: 2px solid black; background-color: rgba(255, 255, 255, 0.5);")
        self.label_video.setAlignment(Qt.AlignCenter)

        # 检测结果展示标签
        self.label_result = QLabel("检测到的手势：", self)
        self.label_result.setAlignment(Qt.AlignCenter)
        self.label_result.setStyleSheet("font-size: 24px; color: green; background-color: rgba(255, 255, 255, 0.5);")
        self.label_result.setFont(QFont("Arial", 16))

        # 按钮和选择框设置
        self.button_select_image = QPushButton("选择图片文件", self)
        self.button_start_camera = QPushButton("实时摄像未开启", self)
        self.button_control_mouse = QPushButton("启动手势控制鼠标", self)
        self.button_output_keypoints = QPushButton("输出手势关键点", self)
        self.button_exit = QPushButton("退出", self)

        # 模型选择下拉框
        self.model_selector = QComboBox(self)
        self.model_selector.addItem("LiteHRNet + ResNet50")
        self.model_selector.addItem("其他模型1")
        self.model_selector.addItem("其他模型2")

        # 布局设置
        main_layout = QVBoxLayout()

        # 模型选择部分
        model_box = QGroupBox("选择模型")
        model_layout = QVBoxLayout()
        model_layout.addWidget(self.model_selector)
        model_box.setLayout(model_layout)
        model_box.setStyleSheet("background-color: rgba(255, 255, 255, 0.7);")  # 设置半透明背景

        main_layout.addWidget(model_box)

        # 视频流显示部分
        video_box = QGroupBox("手势识别")
        video_layout = QVBoxLayout()
        video_layout.addWidget(self.label_video)
        video_layout.addWidget(self.label_result)
        video_box.setLayout(video_layout)
        video_box.setStyleSheet("background-color: rgba(255, 255, 255, 0.7);")  # 设置半透明背景

        main_layout.addWidget(video_box)

        # 按钮区
        button_layout = QHBoxLayout()
        button_layout.addWidget(self.button_select_image)
        button_layout.addWidget(self.button_start_camera)
        button_layout.addWidget(self.button_control_mouse)
        button_layout.addWidget(self.button_output_keypoints)
        button_layout.addWidget(self.button_exit)

        main_layout.addLayout(button_layout)

        # 设置中心窗口
        central_widget = QWidget()
        central_widget.setLayout(main_layout)
        self.setCentralWidget(central_widget)

        # 连接按钮
        self.button_select_image.clicked.connect(self.select_image)
        self.button_start_camera.clicked.connect(self.start_camera)
        self.button_control_mouse.clicked.connect(self.control_mouse)
        self.button_output_keypoints.clicked.connect(self.output_keypoints)
        self.button_exit.clicked.connect(self.close)

        # 初始化摄像头和定时器
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)
        self.cap = None

        # GPU 设备指定
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        # 加载 LiteHRNet 模型
        self.litehrnet_model = LiteHRNet(in_channels=3, num_keypoints=21).to(self.device)
        checkpoint = torch.load('weights/litehrnet_best_model.pth')
        self.litehrnet_model.load_state_dict(checkpoint['model_state_dict'])
        self.litehrnet_model.eval()

        # 使用 PyTorch 的预训练 ResNet50 模型
        self.resnet_model = models.resnet50(pretrained=True).to(self.device)
        self.resnet_model.eval()

        # 图像处理转换
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        # 关键点存储
        self.current_keypoints = None

    def set_background_image(self, image_path):
        # 设置窗口背景图片
        if not os.path.exists(image_path):
            print(f"Image path {image_path} does not exist.")
            return

        pixmap = QPixmap(image_path)
        # 设置自动填充背景
        self.setAutoFillBackground(True)

        # 获取中央窗口小部件
        central_widget = self.centralWidget()
        if central_widget:
            palette = central_widget.palette()
            # 设置背景为图片
            palette.setBrush(QPalette.Background,
                             QBrush(pixmap.scaled(self.size(), Qt.IgnoreAspectRatio, Qt.SmoothTransformation)))
            central_widget.setPalette(palette)

    def select_image(self):
        # 选择图像文件并进行手势检测
        options = QFileDialog.Options()
        file_name, _ = QFileDialog.getOpenFileName(self, "选择图像文件", "", "Images (*.png *.jpg *.jpeg)", options=options)
        if file_name:
            self.process_image(file_name)

    def start_camera(self):
        # 启动摄像头
        if not self.cap:
            self.cap = cv2.VideoCapture(0)
            self.timer.start(20)
            self.button_start_camera.setText("实时摄像已开启")
        else:
            self.stop_camera()

    def stop_camera(self):
        # 停止摄像头
        self.timer.stop()
        if self.cap:
            self.cap.release()
            self.cap = None
        self.label_video.clear()
        self.button_start_camera.setText("实时摄像未开启")

    def update_frame(self):
        # 更新摄像头图像
        ret, frame = self.cap.read()
        if not ret:
            return

        self.detect_and_display(frame)

    def process_image(self, file_path):
        # 对选择的图像进行手势检测
        image = cv2.imread(file_path)
        self.detect_and_display(image)

    def control_mouse(self):
        # 使用摄像头进行手势识别控制鼠标
        pass

    def output_keypoints(self):
        # 输出当前检测到的手势关键点
        if self.current_keypoints is not None:
            print("当前手势关键点：")
            print(self.current_keypoints)
        else:
            print("没有检测到手势关键点。")

    def detect_and_display(self, frame):
        # 利用模型进行手势识别并显示结果
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        resized_frame = cv2.resize(rgb_frame, (256, 256))
        input_tensor = torch.tensor(resized_frame.transpose(2, 0, 1), dtype=torch.float32).unsqueeze(0).to(self.device) / 255.0

        with torch.no_grad():
            # 利用 LiteHRNet 提取手势关键点
            keypoints_heatmap = self.litehrnet_model(input_tensor)
            B, K, H, W = keypoints_heatmap.size()
            keypoints_flat = keypoints_heatmap.view(B, K, -1)
            keypoints_indices = torch.argmax(keypoints_flat, dim=2)
            x_coords = keypoints_indices % W
            y_coords = keypoints_indices // W
            keypoints_coords = torch.stack((x_coords, y_coords), dim=2).view(B, -1)

            # 记录当前关键点
            self.current_keypoints = keypoints_coords.cpu().numpy()

            # 利用 ResNet50 进行手势分类
            keypoints_tensor = keypoints_coords.float().to(self.device)  # 转换为浮点数
            resnet_input = keypoints_tensor.view(B, 21, 2).permute(0, 2, 1).contiguous()  # 调整形状用于 ResNet
            resnet_input = resnet_input.view(B, -1)  # 展平，用于全连接分类

            outputs = self.resnet_model(resnet_input)
            _, predicted = torch.max(outputs, 1)
            gesture_class = predicted.item()

        # 显示检测结果
        gesture_dict = {0: "鼠标拖拽", 1: "移动", 2: "右键点击", 3: "左键点击"}
        gesture_name = gesture_dict.get(gesture_class, "未知手势")
        self.label_result.setText(f"检测到的手势: {gesture_name}")

        image = QImage(rgb_frame.data, rgb_frame.shape[1], rgb_frame.shape[0], QImage.Format_RGB888)
        self.label_video.setPixmap(QPixmap.fromImage(image))

    def closeEvent(self, event):
        # 确保退出时释放摄像头资源
        if self.cap:
            self.cap.release()
        event.accept()

# 主函数
if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = GestureRecognitionApp()
    window.show()
    sys.exit(app.exec_())
