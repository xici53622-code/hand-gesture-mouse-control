import json
from pathlib import Path

# 数据集路径
data_root = Path("data/FreiHAND")
annotations_dir = data_root / "annotations"
train_images_dir = data_root / "training" / "rgb"

# 加载 annotations 文件
with open(annotations_dir / "freihand_train.json", "r") as f:
    train_data = json.load(f)

# 构建 COCO 格式的标注信息
coco_annotations = {
    "info": train_data["info"],
    "licenses": train_data.get("licenses", []),
    "images": [],
    "annotations": [],
    "categories": [{"id": 1, "name": "hand", "supercategory": "hand"}]
}

# 提取图像和标注信息
image_id_to_info = {image["id"]: image for image in train_data["images"]}

for image in train_data["images"]:
    # 将图片的相对路径替换为绝对路径，确保路径有效
    image["file_name"] = str(train_images_dir / image["file_name"].split("/")[-1])
    coco_annotations["images"].append(image)

for annotation in train_data.get("annotations", []):
    annotation_info = {
        "id": annotation["id"],
        "image_id": annotation["image_id"],  # 图像 ID 对应 images 中的 ID
        "category_id": 1,  # FreiHAND 中只有一个类别 'hand'
        "segmentation": annotation.get("segmentation", []),  # 可选
        "area": annotation["area"],
        "bbox": annotation["bbox"],  # 边界框
        "iscrowd": annotation["iscrowd"],
        "keypoints": annotation.get("keypoints", []),  # 关键点信息
        "num_keypoints": len(annotation.get("keypoints", [])) // 3  # (x, y, v) 三元组
    }
    coco_annotations["annotations"].append(annotation_info)

# 保存 COCO 格式标注文件
output_file = data_root / "freihand_coco_train.json"
with open(output_file, "w") as f:
    json.dump(coco_annotations, f, indent=4)
