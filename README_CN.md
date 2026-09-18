# AsymmetryIQA

论文 **Assessment-Optimization Asymmetry in Perceptual Image Restoration** 的实现。

Jiabei Zhang, Siyu Wu, Qi Wang, Zongliang Huo

[English](README.md) · [实验配置](docs/EXPERIMENTS.md) · [训练指南](docs/TRAINING.md) · [IQA 权重](docs/IQA_WEIGHTS.md)

项目基于 BasicSR，包含 SwinIR、HAT、SRResNet 和 SD3 AutoencoderKL 上的感知损失对比，以及判别器结构和对抗损失权重实验。

## 数据准备

**训练前先执行 sub_crop → LMDB → 配对检查。** DIV2K 的目录结构见[数据准备文档](docs/DATA_PREPARATION.md)。

```bash
python scripts/data_preparation/prepare_div2k.py crop --workers 8
python scripts/data_preparation/prepare_div2k.py lmdb
python scripts/data_preparation/prepare_div2k.py check
```

离线子图尺寸为 512×512 HR / 128×128 LR，训练时随机裁出对齐的 256×256 HR / 64×64 LR。AE 使用同一张 HR 子图作为输入和目标。

## 安装

环境要求：Python 3.10–3.12、PyTorch 2.6、torchvision 0.21。先安装适合 CUDA 环境的 PyTorch，再执行：

```bash
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation -e .
```

所有命令均在项目根目录运行。代码使用 `basicsr` 包名，建议单独创建环境。训练命令面向 Linux 和 NVIDIA GPU。

## 实验配置

| 模型 | 任务 | 感知骨干 | 训练目标 |
| --- | --- | --- | --- |
| SwinIR | ×4 超分辨率 | 6 种 | Per.、Rec.+Per.、Per.+Adv.、Rec.+Per.+Adv. |
| HAT | ×4 超分辨率 | 6 种 | 同上 |
| SRResNet | ×4 超分辨率 | 6 种 | 同上 |
| SD3 AutoencoderKL | 图像重建 | 6 种 | Rec.+Per.、Rec.+Per.+Adv. |

[实验目录](docs/EXPERIMENTS.md)列出了各 YAML 对应的论文表格和图，包括 L1 初始化、主要损失组合、判别器结构对比和对抗权重消融。

[`weights/iqa/`](weights/iqa/README.md) 已包含 VGG、ResNet-50、ConvNeXt、CLIP-ViT 和 Swin 的 alpha/beta 参数，特征骨干的预训练权重另外下载。VGG-16-R 参数尚未包含，其配置暂不能直接运行。IQA 模型训练及评估代码后续补充。

## 训练

第一阶段使用 L1 训练 100K 次，再从该检查点开始第二阶段的 400K 次训练。两个阶段均使用 Adam、2e-4 初始学习率和 32 的总 batch size。第二阶段默认的重建、感知和对抗损失权重分别为 0.01、1、0.005。

```bash
# L1 初始化
python -m torch.distributed.run --nproc_per_node=4 basicsr/train.py -opt custom_options/swinir/train_swinir_x4_l1.yml --launcher pytorch

# 重建 + 感知 + 对抗训练
python -m torch.distributed.run --nproc_per_node=4 basicsr/train.py -opt custom_options/swinir/train_swinir_x4_l1_perceptual_gan_vgg.yml --launcher pytorch
```

第二阶段会加载 `experiments/train_swinir_x4_l1/models/net_g_100000.pth`。其他架构、GPU 数量调整、断点续训和推理见[训练指南](docs/TRAINING.md)，实现细节见[训练说明](docs/TRAINING.md#implementation-notes)。

## 测试

```bash
python scripts/generate_experiment_catalog.py --check
python -m unittest discover -s tests/test_scripts -v
python -m unittest discover -s tests/test_release -v
```

这些测试在 CPU 上运行，SD3 前向及反向测试需要数 GB 内存。

引用格式见 [Citation](README.md#citation)。项目代码采用 [MIT 许可证](LICENSE)，BasicSR 代码遵循 [Apache 2.0](LICENSE.txt)，其他项目的许可与致谢见 [licenses/](licenses/README.md)。
