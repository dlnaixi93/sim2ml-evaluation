# Simulation-to-ML Evaluation Pipeline for Physics-Based Flow Prediction 项目报告

## 1. 项目概述

本项目构建了一个端到端的 simulation-to-ML 评估流程，用于展示如何从物理启发的合成流场数据出发，训练机器学习模型进行流场重建，并使用统计指标与物理一致性指标评估模型表现。

项目核心任务是流场超分辨率重建：输入低分辨率速度/压力场，预测高分辨率速度/压力场。该任务与自动驾驶、机器人、仿真 AI、数字孪生、工程流体仿真等场景高度相关，尤其适合展示面向 Apple、Waymo、PhysicsX 等岗位所需的 simulation、ML、physics-informed evaluation 能力。

## 2. 项目目标

本项目希望证明以下能力：

- 生成具有物理结构的合成仿真数据
- 将仿真数据转化为机器学习监督学习任务
- 使用 PyTorch 训练 CNN 模型进行流场重建
- 使用标准 ML 指标评估预测误差
- 使用物理启发指标分析模型是否满足流体物理约束
- 通过噪声、缺失区域、边界扰动实验分析 sim-to-real gap
- 生成可解释、可展示的专业可视化结果

## 3. 数据生成方法

项目使用二维 lid-driven cavity flow 风格的合成流场。为了保证实现简单且可快速运行，当前版本没有使用完整 CFD 求解器，而是基于 stream function 生成具有不可压缩流体结构的解析速度场。

速度场由 stream function 得到：

```text
u = d psi / dy
v = -d psi / dx
```

这种构造方式可以使速度场在连续形式下天然接近无散度，从而保留不可压缩流动的重要物理特征。

每个样本包含：

- `u`：x 方向速度
- `v`：y 方向速度
- `p`：压力启发的标量场
- Reynolds number
- lid velocity 边界条件
- 网格坐标

边界条件采用 cavity-flow 风格设置：

- 左壁、右壁、底壁速度近似为 0
- 顶部 lid wall 具有给定水平速度
- 法向速度在边界处为 0

## 4. 机器学习任务设计

本项目采用 flow-field super-resolution 作为核心任务。

输入：

```text
低分辨率流场 [u, v, p]
```

输出：

```text
高分辨率流场 [u, v, p]
```

数据处理流程为：

1. 生成高分辨率合成流场
2. 使用 block averaging 构造低分辨率输入
3. 使用训练集统计量对数据进行标准化
4. 划分 train/validation/test 数据集
5. 使用 CNN 学习从低分辨率到高分辨率的映射

该任务与实际工程问题有较强对应关系。例如，在真实系统中，高精度 CFD 或密集传感器测量成本较高，而低分辨率仿真或稀疏测量更容易获得。模型的目标是从低成本输入恢复更完整的物理场。

## 5. 模型结构

模型采用 PyTorch 实现的轻量级 CNN。整体结构包括：

- Bicubic upsampling：先将低分辨率输入上采样到目标分辨率
- Convolutional encoder：提取局部速度/压力特征
- Multi-scale refinement：通过池化和上采样融合不同尺度的信息
- Residual prediction：模型学习对 bicubic baseline 的残差修正

这种结构的优点是简单、稳定、训练成本低，适合作为 simulation-to-ML pipeline 的第一版 baseline。

## 6. 评估指标

本项目的重点不只是训练模型，而是建立完整的评估体系。评估指标分为两类。

### 6.1 标准 ML 指标

- Relative L2 error：整体相对误差
- MAE：平均绝对误差
- RMSE：均方根误差
- PSNR：重建质量指标，常用于图像/场重建
- SSIM：结构相似性指标，用于衡量预测流场的空间结构质量

### 6.2 物理启发指标

- Divergence error：衡量预测速度场是否接近不可压缩
- Boundary-condition violation：衡量预测边界速度是否偏离真实边界条件

这些 physics-informed metrics 是项目的亮点。相比只报告 RMSE，这些指标更能说明模型是否真正学到了物理合理的流场结构。

## 7. Sim-to-Real Gap 实验

为了模拟真实数据与仿真数据之间的分布差异，项目在测试阶段对低分辨率输入加入以下扰动：

- Sensor noise：模拟传感器噪声
- Missing measurements：模拟部分区域缺失
- Boundary perturbation：模拟边界条件误差或实验设置偏差

评估脚本会在不同扰动强度下重新计算误差指标，分析模型在 clean simulation data 和 corrupted realistic data 上的性能差异。

该实验回答的问题包括：

- 噪声增加时，模型 RMSE 如何变化？
- SSIM 是否说明模型仍能保持流场结构？
- 预测速度场的 divergence error 是否恶化？
- 边界扰动是否导致 boundary-condition violation 增加？

这直接对应工业岗位中常见的 “analyze the gap between simulated and real data” 能力要求。

## 8. 可视化结果

项目自动生成以下图像：

- Ground truth flow field
- CNN prediction
- Absolute error heatmap
- Velocity profile comparison
- Metric vs noise level

这些图像可以用于 GitHub README、汇报 slides、面试讲解或作品集展示。

结果输出目录：

```text
results/figures/
```

核心指标输出：

```text
results/metrics.csv
```

## 9. 项目运行方式

安装依赖：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

完整运行流程：

```bash
python src/generate_data.py --samples 600 --grid-size 64
python src/preprocess.py --downsample 4
python src/train.py --epochs 20
python src/evaluate.py
python src/visualize.py
```

快速测试流程：

```bash
python src/generate_data.py --samples 64 --grid-size 32
python src/preprocess.py --downsample 4
python src/train.py --epochs 1 --base-channels 8 --batch-size 8 --cpu
python src/evaluate.py --noise-levels 0.0 0.1 --missing-levels 0.0 --boundary-levels 0.0 0.05
python src/visualize.py
```

## 10. 当前实现的优势

本项目的优势包括：

- 工程结构完整，适合 GitHub 展示
- 数据生成、训练、评估、可视化全部模块化
- 不依赖大型 CFD 软件，便于复现
- 任务设计与 CNN super-resolution 经验高度相关
- 加入 physics-informed metrics，区别于普通图像重建项目
- 包含 sim-to-real gap 实验，契合仿真 AI 和自动驾驶岗位需求

## 11. 当前限制

当前版本使用解析函数生成流场，而不是完整 Navier-Stokes CFD 求解器。因此，它更适合作为 simulation-to-ML evaluation pipeline 的入门版本，而不是高保真 CFD benchmark。

主要限制包括：

- 压力场是 pressure-like scalar field，不是由 Navier-Stokes 方程严格求解得到
- Reynolds number 主要控制流场复杂度，而不是来自真实 CFD 迭代求解
- 模型结构是轻量 CNN，还不是完整 UNet 或 transformer-based operator model
- 当前训练数据规模较小，完整实验需要增加样本数量和训练 epoch

## 12. 后续改进方向

可以继续扩展的方向包括：

- 将模型升级为 UNet
- 加入 Navier-Stokes residual loss 或 divergence penalty
- 引入公开 CFD 数据集作为真实 benchmark
- 加入 flow around cylinder 数据
- 比较 bicubic、CNN、UNet 等多个 baseline
- 增加 uncertainty estimation
- 生成更完整的 experiment report 和 ablation study
- 将结果图和指标表整合进 README

## 13. 面试讲解版本

如果面试官问这个项目，可以这样介绍：

```text
I built an end-to-end simulation-to-ML evaluation pipeline for physics-based flow-field reconstruction. The project generates synthetic 2D flow data, converts it into a super-resolution task, trains a CNN model in PyTorch, and evaluates predictions using both standard ML metrics and physics-informed metrics. A key part of the project is the sim-to-real gap experiment, where I corrupt clean simulation inputs with sensor noise, missing regions, and boundary perturbations, then analyze how reconstruction error and physical consistency degrade.
```

## 14. 简历 Bullet

推荐英文简历写法：

```text
Developed an end-to-end simulation-to-ML pipeline in Python/PyTorch to generate synthetic flow datasets, train a CNN-based flow-field reconstruction model, and evaluate model performance using statistical and physics-informed metrics, including RMSE, PSNR, divergence error, and boundary-condition consistency.
```

更偏岗位匹配的版本：

```text
Built a simulation-to-ML evaluation pipeline for flow-field super-resolution, quantifying model accuracy, physics consistency, and sim-to-real robustness under sensor noise, missing measurements, and boundary-condition perturbations.
```

## 15. 总结

本项目展示了从 synthetic simulation data 到 ML model training，再到 physics-informed evaluation 和 sim-to-real gap analysis 的完整流程。它不仅是一个机器学习重建项目，也强调了工程仿真场景中非常重要的模型可靠性、物理一致性和分布偏移分析能力。

对于申请 Apple、Waymo、PhysicsX、simulation AI、robotics、digital twin 或 scientific ML 相关岗位，这个项目可以作为非常有针对性的作品集项目。
