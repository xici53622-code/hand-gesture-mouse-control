import json
import os
import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms
import numpy as np


class COCOFreiHANDDataset(Dataset):
    def __init__(self, ann_file, img_dir, input_size=(256, 256)):
        # 读取 annotations 文件
        with open(ann_file, 'r') as f:
            self.annotations = json.load(f)

        self.img_dir = img_dir
        self.input_size = input_size
        self.transform = transforms.Compose([
            transforms.Resize(input_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        # 保存 image id 到 annotations 的映射
        self.image_id_to_ann = {ann['image_id']: ann for ann in self.annotations['annotations']}

    def __len__(self):
        return len(self.annotations['images'])

    def __getitem__(self, idx):

        # 获取图像信息
        img_info = self.annotations['images'][idx]
        img_path = os.path.join(self.img_dir, img_info['file_name'])
        image = Image.open(img_path).convert('RGB')
        image = self.transform(image)

        # 获取图像对应的标注信息
        img_id = img_info['id']
        ann = self.image_id_to_ann[img_id]
        keypoints = torch.tensor(ann['keypoints'], dtype=torch.float).view(-1, 3)

        # (x, y) 位置
        keypoints = keypoints[:, :2] / torch.tensor([img_info['width'], img_info['height']])

        return image, keypoints



