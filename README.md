# 基于 CNN 的 Flowers-5 花卉识别系统

本项目使用 Python 和 TensorFlow/Keras 实现 5 类花卉图像识别，包含数据加载、预处理、CNN 模型搭建、训练、验证、测试、准确率曲线、混淆矩阵和单张图片预测功能，适合课程设计使用。

## 1. 数据集结构

请将 Flowers-5 数据集整理为以下目录结构：

```text
Flowers-5/
  daisy/
  dandelion/
  rose/
  sunflower/
  tulip/
```

每个类别文件夹中放入对应花卉图片，支持 `.jpg`、`.jpeg`、`.png`、`.bmp`、`.webp`。

## 2. 安装依赖

```bash
pip install -r requirements.txt
```

## 3. 训练模型

```bash
python flower_cnn.py --data_dir ./Flowers-5 --epochs 20 --output_dir ./outputs
```

训练结束后，`outputs` 目录会生成：

- `best_flower_cnn.keras`：验证集准确率最高的模型
- `final_flower_cnn.keras`：最终模型
- `training_curves.png`：训练/验证准确率和损失曲线
- `confusion_matrix.png`：测试集混淆矩阵
- `class_names.json`：类别名称

## 4. 单张图片预测

训练后直接预测：

```bash
python flower_cnn.py --data_dir ./Flowers-5 --epochs 20 --predict ./test.jpg
```

加载已有模型预测：

```bash
python flower_cnn.py --data_dir ./Flowers-5 --model_path ./outputs/best_flower_cnn.keras --predict ./test.jpg
```

## 5. 代码说明

`flower_cnn.py` 的主要模块包括：

- `collect_image_paths`：读取数据集路径和标签
- `stratified_split`：按类别分层划分训练集、验证集、测试集
- `make_dataset`：构建 `tf.data` 数据流水线
- `build_cnn_model`：搭建 CNN 分类模型
- `plot_training_curves`：绘制准确率和损失曲线
- `plot_confusion_matrix`：绘制混淆矩阵
- `predict_single_image`：实现单张图片预测

模型结构较简洁，使用卷积层、批归一化、池化层、全局平均池化和 Dropout，兼顾可读性与识别效果。
