# KDL-Net 无人机集群三维轨迹预测框架

[English](README.md) · [数据格式](data/README.md) · [MIT 许可](LICENSE)

KDL-Net 是一个精简、自包含的 PyTorch 开源算法框架，面向高机动多无人机集群的**短时三维轨迹预测**。输入 10 Hz 采样的 20 帧历史坐标（`2.0 s`），联合预测集群中所有无人机未来 10 帧（`1.0 s`）的三维轨迹。

## 适用场景

- **短时三维集群预测**（`10 Hz`，`2.0 s` → `1.0 s`）：适合目标跟踪、避碰规划、编队控制与末端拦截辅助等实时任务。
- **机动多旋翼 / 无人机编队**：显式融合速度、切/法向加速度、角速率、曲率与加加速度等 32 维运动基元，在转弯、加减速与非直线段优于纯坐标输入。
- **可变集群规模**：距离门控多头图注意力（`MHGA`）具备置换等变性与规模无关性，小规模训练（如 `N=3`）后只需调整 `--edge-threshold` 即可直接迁移至更大集群（如 `N=6–20+`）。
- **含噪观测场景**：内置可选的零训练因果 Savitzky–Golay 右边界预平滑接口（`--sg-win 5`），在不泄露未来帧的前提下抑制数值微分高频噪声。

> **不适用范围**：多秒级长时意图预测（高机动无人机变化过大）、单帧静态定位或未重采样的非均匀时间序列。

## 核心结构

```text
历史 XYZ (B, 20, N, 3)  [可选因果 SG 预平滑]
  → 32 维运动基元构建
  → 4 头距离门控图注意力 (MHGA，按 --edge-threshold 建图)
  → 3 层 BiGRU + Pre-LN 残差 MHSA + t=20 门控锚点
  → 3 层 GRU 解码器 + 带可学习时间近因偏置的 4 头 Pre-LN 交叉注意力 (TF=0 闭环自回归)
  → 位置 (0.90) / 速度 (0.05) / 加速度 (0.05) 多任务输出头
  → 未来 XYZ (B, 10, N, 3)
```

## 快速开始（无需数据集）

```bash
pip install -r requirements.txt
python demo.py --agents 6
python demo.py --agents 6 --sg-win 5 --device cpu
```

训练完成后，可加载自有权重与训练统计量对任意 `.npy` 轨迹 `(20, N, 3)` 或 `(B, 20, N, 3)` 推理：

```bash
python demo.py --input history.npy \
  --ckpt trained/seed_42/best.pt \
  --stats data/dataset/normalization.json \
  --edge-threshold 25.0 \
  --output forecast.npz
```

## 数据准备、训练与评估

数据格式见 [data/README.md](data/README.md)。默认支持 `--device auto|cuda|cpu`（GPU 自动启用 AMP，CPU 自动使用 FP32）。

```bash
# 1. 预处理自建轨迹（或先用合成数据自检流程）
python scripts/prepare_data.py --synthetic-check
python scripts/prepare_data.py --input-dir raw --output-dir data/dataset

# 2. 训练（支持单种子或多种子）
python train.py --data-dir data/dataset --seeds 42 43 44 --epochs 150 --out-dir trained

# 3. 评估（支持传入多个权重自动汇总均值 ± 标准差；edge<0 表示仅自环）
python evaluate.py --data-dir data/dataset --ckpts trained/seed_42/best.pt --edge-threshold 5.0
python evaluate.py --data-dir data/noisy_test --ckpts trained/seed_42/best.pt --sg-win 5
```

> 不同数据集的传感器噪声、机动强度、采样率与集群密度差异较大，模型误差量级会随场景变化，建议在目标场景数据集上直接训练或评估。

## 开源协议

基于 [MIT License](LICENSE) 发布。
