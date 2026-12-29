import sys
import os
import cv2
import torch
import numpy as np
import pyautogui
from PyQt5.QtWidgets import QApplication, QMainWindow, QLabel, QPushButton, QFileDialog, QVBoxLayout, QWidget, QComboBox, QHBoxLayout, QGroupBox
from PyQt5.QtCore import QTimer, Qt
from PyQt5.QtGui import QImage, QPixmap, QPalette, QBrush, QFont
from hand_tracking import handDetector  # 导入手势检测模块
from torchvision import models, transforms
from litehrnet import LiteHRNet
import time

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

        # 初始化手势检测器（用于鼠标控制）
        self.detector = handDetector(maxHands=1)
        self.mouse_control_active = False  # 标记鼠标控制是否激活

        # GPU 设备指定
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        # 加载 LiteHRNet 模型（保持原有的模型加载逻辑）
        self.litehrnet_model = LiteHRNet(in_channels=3, num_keypoints=21).to(self.device)
        checkpoint = torch.load('weights/litehrnet_best_model.pth', map_location=self.device)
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

        # 其他参数设置
        self.plocX, self.plocY = 0, 0
        self.smoothening = 7
        self.wCam, self.hCam = 640, 480
        self.frameR = 100
        pyautogui.FAILSAFE = False  # 防止鼠标移出边界导致异常

    def select_image(self):
        # 选择图像文件并进行手势检测
        options = QFileDialog.Options()
        file_name, _ = QFileDialog.getOpenFileName(self, "选择图像文件", "", "Images (*.png *.jpg *.jpeg)", options=options)
        if file_name:
            self.process_image(file_name)

    def control_mouse(self):
        # 切换手势控制鼠标的状态
        if not self.mouse_control_active:
            self.mouse_control_active = True
            self.button_control_mouse.setText("停止手势控制鼠标")
            # 启动摄像头
            if not self.cap:
                self.cap = cv2.VideoCapture(0)
                self.cap.set(3, self.wCam)
                self.cap.set(4, self.hCam)
                self.timer.start(20)  # 每20ms获取一帧，用于手势控制
        else:
            self.mouse_control_active = False
            self.button_control_mouse.setText("启动手势控制鼠标")
            # 停止摄像头
            self.stop_camera()

    def start_camera(self):
        # 启动摄像头（用于普通手势检测）
        if not self.cap:
            self.cap = cv2.VideoCapture(0)
            self.cap.set(3, self.wCam)
            self.cap.set(4, self.hCam)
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

        if self.mouse_control_active:
            # 如果鼠标控制功能已经激活，进行手势控制鼠标的逻辑
            img = self.detector.findHands(frame)
            lmList, _ = self.detector.findPosition(img)

            if len(lmList) != 0:
                # 获取食指和中指的坐标
                x1, y1 = lmList[8][1:]  # 食指指尖的坐标
                x2, y2 = lmList[12][1:]  # 中指指尖的坐标

                # 检测哪些手指是伸出的
                fingers = self.detector.fingersUp()

                # 画出控制区域框
                cv2.rectangle(img, (self.frameR, self.frameR), (self.wCam - self.frameR, self.hCam - self.frameR), (255, 0, 255), 2)

                # 只有食指伸出：移动模式
                if fingers[1] == 1 and fingers[2] == 0:
                    # 转换坐标
                    x3 = np.interp(x1, (self.frameR, self.wCam - self.frameR), (0, pyautogui.size().width))
                    y3 = np.interp(y1, (self.frameR, self.hCam - self.frameR), (0, pyautogui.size().height))

                    # 平滑移动
                    clocX = self.plocX + (x3 - self.plocX) / self.smoothening
                    clocY = self.plocY + (y3 - self.plocY) / self.smoothening

                    # 移动鼠标
                    pyautogui.moveTo(clocX, clocY)
                    cv2.circle(img, (x1, y1), 15, (255, 0, 255), cv2.FILLED)
                    self.plocX, self.plocY = clocX, clocY

                # 食指和中指都伸出：点击模式
                if fingers[1] == 1 and fingers[2] == 1:
                    length, img, lineInfo = self.detector.findDistance(8, 12, img)
                    if length < 40:
                        cv2.circle(img, (lineInfo[4], lineInfo[5]), 15, (0, 255, 0), cv2.FILLED)
                        pyautogui.click()

            # 更新显示图像
            imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            image = QImage(imgRGB.data, imgRGB.shape[1], imgRGB.shape[0], QImage.Format_RGB888)
            self.label_video.setPixmap(QPixmap.fromImage(image))

        else:
            # 普通手势识别功能（使用 LiteHRNet 和 ResNet）
            self.detect_and_display(frame)

    def process_image(self, file_path):
        # 对选择的图像进行手势检测
        image = cv2.imread(file_path)
        self.detect_and_display(image)

    def output_keypoints(self):
        # 输出当前检测到的手势关键点
        if self.current_keypoints is not None:
            print("当前手势关键点：")
            print(self.current_keypoints)
        else:
            print("没有检测到手势关键点。")

    def detect_and_display(self, frame):
        # 利用模型进行手势识别并显示结果（保持原有的识别逻辑）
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
            keypoints_tensor = keypoints_coords.float().to(self.device)
            resnet_input = keypoints_tensor.view(B, 21, 2).permute(0, 2, 1).contiguous()
            resnet_input = resnet_input.view(B, -1)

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
        self.stop_camera()
        event.accept()

# 主函数
if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = GestureRecognitionApp()
    window.show()
    sys.exit(app.exec_())
