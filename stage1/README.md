# Stage 1 · 用 Observe 学习事件压缩

**一个 Observe 是一个训练样本。** 直接取 OneStreamer 的标注区间和对应 caption。Stage 1 不调用在线切分器，不合并短于 6 秒的片段，也不把一个完整描述重复分配给多个预测片段。训练结束后，冻结压缩器，先用标注段评测，再换成规则段，比较同一读出头的检索与回答表现。若以后要用预测段做描述训练，需先获得和该段对齐的描述。

## 数据流

1. [observe.py](observe.py) 按 split.csv 的 uid、行号和视频路径匹配 events.jsonl.gz。每个 [start_s, end_s) 从起点按整秒采样 1 FPS。若起点没有正好同时间戳的帧，选窗口内的第一帧。随后用采样时刻及之前的最近帧。忽略 release_s、Summary、问题、历史及原标注 fps。标注正文内的时间文本原样保留。
2. [backbone.py](backbone.py) 用冻结的 Qwen3.5-4B 视觉编码器与 merger 对每帧独立提取特征。原始分辨率经 Qwen 图像处理器对齐。输出形状为 T × H × W × 2560，H、W 是合并后的网格。无全局平均池化。
3. [compressor.py](compressor.py) 将 2560 维视觉特征投影到 1408 维，加上相对事件起点的正弦时间编码及线性投影。12 层 Q-Former 只输入 32 个学习查询和视觉特征，每隔一层做跨注意力。保留查询分支的 FFN 和 LayerNorm。初始化严格读取 LAVIS InstructBLIP Vicuna-7B 查询分支及 query_tokens。输出为 **32 × 768**。
4. 方案 A 将 32 个记忆向量投影到 2560 维作为冻结语言模型的连续前缀。固定提示为 “Describe the visual content of this video event in detail.”。仅计算描述和聊天结束符的因果交叉熵。视觉编码器关闭梯度，语言模型只冻结参数，保留输入梯度。每条描述先对有效 token 求均值，再让各事件等权参与优化。
5. 方案 B 使用时间及二维位置查询，通过宽度 512、8 头的单层交叉注意力从 32 个记忆向量重建视觉特征。目标为适配前的冻结特征，损失为 1 减余弦相似度。A+B 将两个事件级损失相加。B 中不执行语言前向。

每个微批处理一个完整事件，无需 padding。视觉塔按 --frame-batch 分批，跨注意力按 --block 分块，以 logsumexp 合并全局归一化的注意力输出，并在反向时重算各块。不截断至 24 或 32 帧。全部帧特征和适配后的特征仍随时长线性占用显存。

## 安装和运行

先按[仓库说明](../README.md)准备 data/events.jsonl.gz 和 data/split.csv，再进入 stage1 目录。使用 Python 3.12、匹配 GPU 的 PyTorch 和 [依赖版本](requirements.txt)。脚本从本地加载权重。视频、Qwen 和 InstructBLIP 权重需在本地提供。以下环境变量分别指向已解压的视频根目录、完整 Hugging Face 模型快照、LAVIS 检查点和新的训练输出目录。视频根目录下应有 Gemini_New_Annotation/videos_clip。Qwen 参考 revision 为 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a。

```bash
export MEDIA=/data/OneStreamer
export QWEN=/models/Qwen3.5-4B
export BLIP=/models/instruct_blip_vicuna7b_trimmed.pth
export RUN=/scratch/observe32-A
python -m pip install -r requirements.txt
python -m unittest -v test_stage1
python train.py audit --media "$MEDIA"
python smoke.py --qwen "$QWEN" --media "$MEDIA" --blip "$BLIP" --device cuda
python train.py train --media "$MEDIA" --qwen "$QWEN" --blip "$BLIP" --arm A --run "$RUN"
python train.py eval --media "$MEDIA" --qwen "$QWEN" --arm A --checkpoint "$RUN/epoch-001.pt"
```

audit 统计训练路径存在性，不逐条解码。训练入口发现缺文件直接停止。未指定初始权重时不会隐式改用随机初始化。可先用独立目录、--limit 2 --batch 2 跑小样本。B、A+B 分别用 --arm B 和 --arm A+B 在不同目录从相同初始权重开始。

[train.py](train.py) 默认单卡 CUDA BF16，AdamW，1 轮，学习率 1e-4，权重衰减 0.01，3% 预热，余弦衰减，梯度裁剪 1.0，随机种子 31。每 128 个事件更新一次，最后一批按实际事件数求均值。193,985 条训练标注对应 1,516 次更新。验证只用 validation，保留 test 与 development。每步记录 metrics.jsonl，默认每 100 步并在每轮结束保存参数、优化器、步数和随机数状态。检查点不包含 Qwen。

```bash
python train.py train --media "$MEDIA" --qwen "$QWEN" --arm A --run "$RUN" \
  --checkpoint "$RUN/step-000100.pt"
```

恢复时选择最近的完整检查点，保持训练设置、数据和底座路径相同。如需从早期步骤分支，使用新目录以免与已有文件重名。可调 --frame-batch 和 --block 控制单次计算规模，训练中途恢复时与原设置保持一致。

## 下游复用

```python
import torch
from compressor import load_encoder

encoder = load_encoder("epoch-001.pt", device="cuda")
# frames 为同一事件的冻结特征，按时间升序排列，形状为 [T, H, W, 2560]
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    z = encoder(frames)  # [32, 768]
```

写入记忆时保存 z、视频 ID 和起止时间。Stage 2 的检索投影另行训练。本阶段的描述投影和重建头只用于监督。

## 实测范围

- 本地训练索引含 19,386 个视频片段、193,985 条 Observe、5,205,410 个采样点。E00 至 E03 依次有 6,968、9,293、152,983、24,741 条。十个抽样视频的全部 120 段实解码得到 3,413 帧。
- smoke.py 默认选择训练样本 E02.4374 的第 6 个 Observe。用 --uid 和 --index 更换样本，序号从 0 开始。省略 --blip 可用随机初始化的 Q-Former 验证梯度。该检查不执行优化器更新。
- 真实 Qwen3.5-4B 的 CPU 检查使用 E02.4374 第 6 个 Observe，87–91 秒，4 × 17 × 30 × 2560 → 32 × 768。查询、输入适配、时间投影、跨注意力和语言投影梯度均非零，底座无参数梯度。CPU 采用 FP32 视觉塔和逐层 FP32 矩阵乘法适配 BF16 权重。
- 7 项 CPU 单元测试覆盖标注切分、长序列分块前后输出与梯度、权重映射、因果标签、冻结反传、三种损失、优化器更新和恢复。小维度 812 帧测试不代表全分辨率显存测试。尚未在真实 InstructBLIP 权重或 CUDA 全量数据上验证训练效果。
