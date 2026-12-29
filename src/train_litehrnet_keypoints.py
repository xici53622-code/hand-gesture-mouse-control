import torch.optim as optim
import torch.nn.functional as F
import torch.nn as nn
import torch
from litehrnet import LiteHRNet
from processing import COCOFreiHANDDataset
from torch.utils.data import DataLoader
import os


def generate_heatmap(keypoints, heatmap_size, sigma=2):
    B, K, _ = keypoints.shape
    H, W = heatmap_size
    device = keypoints.device  # 获取 keypoints 所在的设备
    heatmaps = torch.zeros((B, K, H, W), device=device)  # 确保 heatmaps 在同一设备上

    for b in range(B):
        for k in range(K):
            x, y = keypoints[b, k]
            if x < 0 or y < 0:
                continue  # 跳过无效点
            # 将网格张量转移到与 keypoints 相同的设备
            xx, yy = torch.meshgrid(torch.arange(0, W, device=device), torch.arange(0, H, device=device))
            d2 = (xx - x) ** 2 + (yy - y) ** 2
            exp = torch.exp(-d2 / (2 * sigma ** 2))
            heatmaps[b, k] = exp
    return heatmaps


# 主函数放入 __name__ 块中，确保多进程数据加载器在 Windows 上可以正确运行
if __name__ == '__main__':
    train_ann_file = "data/FreiHAND/freihand_coco_train.json"
    train_images_dir = "data/FreiHAND/training/rgb"
    train_dataset = COCOFreiHANDDataset(train_ann_file, train_images_dir)
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=0)

    # GPU 设备指定
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = LiteHRNet(in_channels=3, num_keypoints=21).to(device)
    for param in model.parameters():
        param.requires_grad = True

    # 定义模型、损失函数和优化器
    criterion = nn.MSELoss()  # 使用均方误差作为损失函数
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # 加载之前的模型（如果存在）
    best_model_path = 'weights/litehrnet_best_model.pth'  # 保存最优模型的路径
    best_loss = float('inf')  # 初始化最优损失为无穷大

    if os.path.exists(best_model_path):
        checkpoint = torch.load(best_model_path)
        model.load_state_dict(checkpoint['model_state_dict'])
        start_epoch = checkpoint['epoch']
        best_loss = checkpoint['loss']
        print(f"Loaded best model from epoch {start_epoch} with loss {best_loss:.4f}.")
    else:
        start_epoch = 0

    # 训练循环
    num_epochs = 1
    for epoch in range(start_epoch, num_epochs):
        model.train()
        running_loss = 0.0

        for i, (images, keypoints) in enumerate(train_loader):
            # 将输入图像和关键点转移到 GPU
            images = images.to(device)  # [B, C, H, W]
            keypoints = keypoints.to(device)  # [B, 21, 2]

            # 前向传播
            outputs = model(images)  # 输出为热力图 [B, 21, H, W]

            # 解析输出热力图的最大位置
            B, K, H, W = outputs.size()
            keypoints_heatmap = generate_heatmap(keypoints, heatmap_size=(H, W))

            # 计算损失（关键点位置的均方误差）
            loss = criterion(outputs, keypoints_heatmap)

            # 梯度清零
            optimizer.zero_grad()

            # 反向传播
            loss.backward()

            # 优化器更新
            optimizer.step()

            running_loss += loss.item()

            if (i + 1) % 10 == 0:
                print(f"Epoch [{epoch+1}/{num_epochs}], Step [{i+1}/{len(train_loader)}], Loss: {loss.item():.4f}")

        # 打印每个 epoch 的平均损失
        avg_loss = running_loss / len(train_loader)
        print(f"Epoch [{epoch+1}/{num_epochs}], Average Loss: {avg_loss:.4f}")

        # 如果当前损失小于最优损失，则保存模型
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'loss': avg_loss,
            }, best_model_path)
            print(f"Saved new best model with loss: {avg_loss:.4f}")

    print("Training complete.")
