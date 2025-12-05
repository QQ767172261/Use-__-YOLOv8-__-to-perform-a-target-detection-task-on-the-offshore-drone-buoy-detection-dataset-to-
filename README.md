使用 **YOLOv8** 对海上无人机浮标检测数据集进行目标检测任务 检测海上漂浮物 浮标的检测与识别
@[toc]
### 海上无人机浮标检测数据集信息表

#### 数据集概述

| 项目 | 内容 |
|------|------|
| **数据集名称** | 海上无人机浮标检测数据集 |
| **图像分辨率** | 1920x1080 |
| **类别数** | 1类：浮标（Buoy） |
| **适用场景** | 海上目标跟踪、无人机监控、多目标检测 |
| **标注格式** | VOC 和 COCO 格式 |

#### 数据集划分及标注统计

| 数据集类型 | 图像数量 | 标注框数量 | 备注 |
|------------|-----------|-------------|------|
| 训练集     | 10,814 张 | 14,811 个   |      |
| 验证集     | 1,350 张  | 1,865 个    |      |
| 测试集     | 1,352 张  | 1,827 个    |      |

#### 总计

| 项目 | 数量 |
|------|------|
| 总图像数量 | 13,516 张 |
| 总标注框数量 | 18,503 个 |

---


![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/7d529bcbad1c44cfa698d4db6a4aa3db.jpeg)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/4de5c67fecad499ba2ad577ea2489109.jpeg)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/5a687ad0d70b45c89686374492464212.jpeg)
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/1dc196fc3fe8450c835e259027851ef5.jpeg)
使用 **YOLOv8** 对海上无人机浮标检测数据集进行目标检测任务，如何设置环境、准备数据、训练模型以及进行推理和评估。以下是详细的步骤：

### 一、环境搭建

#### 1. 安装 CUDA 驱动和 Anaconda

确保您的系统已经安装了 CUDA 驱动，并且可以通过命令 `nvidia-smi` 查看 GPU 信息。

下载并安装 [Anaconda](https://www.anaconda.com/products/distribution) 来管理 Python 环境。

#### 2. 创建 Python 虚拟环境

打开终端或 Anaconda Prompt：

```bash
# 创建名为 buoy_yolo 的环境
conda create -n buoy_yolo python=3.8

# 激活环境
conda activate buoy_yolo
```

#### 3. 安装 PyTorch 和其他依赖

根据您的 CUDA 版本选择合适的 PyTorch 安装命令：

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu117
pip install ultralytics opencv-python matplotlib numpy tqdm tensorboard scikit-learn
```

验证是否成功：

```python
python -c "import torch; print(torch.cuda.is_available())"
```

应输出 `True`。

### 二、数据准备

假设数据集结构如下（以 YOLO 格式为例）：

```
buoy_dataset/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
└── data.yaml
```

同时创建一个 `data.yaml` 文件来描述数据集的路径和类别信息：

```yaml
# data.yaml
train: ./buoy_dataset/images/train
val: ./buoy_dataset/images/val
test: ./buoy_dataset/images/test  # 如果需要测试的话

nc: 1  # 类别数量
names: ['buoy']  # 类别名称
```

请确保每个子文件夹内的图像和标签文件名一一对应，且已经按照 `train`, `val`, `test` 分割好。

### 三、模型训练

#### 1. 加载预训练模型

从 Ultralytics 加载 YOLOv8 的一个预训练模型作为起点：

```python
from ultralytics import YOLO

model = YOLO('yolov8s.pt')  # 或者选择其他尺寸的模型
```

#### 2. 开始训练

使用您的数据集对模型进行微调：

```python
results = model.train(
    data='path/to/data.yaml',  # 替换为您的 data.yaml 文件路径
    epochs=100,                # 根据需要调整
    batch=16,                  # 调整以适应 GPU 内存
    imgsz=640,                 # 图像大小
    project='runs/detect/buoy',
    name='yolov8s_buoy'
)
```

### 四、模型推理

#### 1. 推理单张图片

加载训练好的模型并对新图像进行预测：

```python
from ultralytics import YOLO
import cv2
from PIL import Image

model = YOLO('runs/detect/buoy/yolov8s_buoy/weights/best.pt')
results = model('path/to/new_image.jpg')

# 显示结果
for r in results:
    im_array = r.plot()  # 绘制边界框和标签
    im = Image.fromarray(im_array[..., ::-1])  # RGB PIL image
    im.show()
```

#### 2. 批量推理

可以编写脚本来遍历整个文件夹中的所有图像，并应用上述推理步骤。以下是一个简单的批量推理示例：

```python
import os

source_dir = 'path/to/test_images'  # 测试图像所在目录
output_dir = 'runs/detect/output'

os.makedirs(output_dir, exist_ok=True)

for filename in os.listdir(source_dir):
    if filename.endswith('.jpg') or filename.endswith('.png'):
        img_path = os.path.join(source_dir, filename)
        results = model(img_path)
        
        for r in results:
            im_array = r.plot()
            im = Image.fromarray(im_array[..., ::-1])
            output_path = os.path.join(output_dir, filename)
            im.save(output_path)
            print(f"Saved {output_path}")
```

### 五、模型评估

在验证集上评估模型性能：

```python
metrics = model.val(data='path/to/data.yaml', split='val')
print(f"mAP50: {metrics.box.map50:.4f}")
print(f"mAP50-95: {metrics.box.map:.4f}")
```

以上文字及代码仅供参考学习使用。
