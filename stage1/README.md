# Stage 1 · 用 Observe 学习事件压缩

**一个 Observe 是一个训练样本。** 直接取 OneStreamer 的标注区间和对应 caption。Stage 1 不调用在线切分器，不合并短于 6 秒的片段，也不把一个完整描述重复分配给多个预测片段。训练结束后，冻结压缩器，先用标注段评测，再换成规则段，比较同一读出头的检索与回答表现。若以后要用预测段做描述训练，需先获得和该段对齐的描述。

## 每 k 秒压缩，按事件生成描述

[分段模型](windowed.py) · [训练与评测](train_windowed.py) · [测试](test_windowed.py)

这条独立实验路径使用 Observe500 的原尺寸视觉特征，按事件起点每 k 秒分一次。每秒包含一对 2 FPS 的采样帧。默认 k 为 2，每段共享一套 32 个查询和 Q-Former 权重。短于 k 秒的尾段单独编码，事件结束时清空缓冲区。训练和离线评测沿用标注边界。

```text
5 秒事件             [0,2)             [2,4)             [4,5)
                       ↓                 ↓                 ↓
共享 Q-Former          Z₁                Z₂                Z₃       各 32 × 768
                       ↓                 ↓                 ↓
共享视觉解码器       还原前 2 秒       还原中间 2 秒       还原最后 1 秒

按时间拼接 [Z₁, Z₂, Z₃] → 96 × 768 → 投影到 96 × 2560 → 冻结 Qwen → 一条事件描述
```

- 窗口内先做视觉适配和 LayerNorm，再加从 0 开始的秒级位置编码。可用 `--no-temporal-pe` 关闭。窗口之间按顺序拼接，使用语言模型自身的位置编码。
- 视觉解码器只读取对应窗口的查询输出和局部时间、行、列坐标。目标是冻结视觉塔 merger 输出的 2560 维特征。每个有效位置计算 1 减余弦相似度，在整个事件的真实位置上取均值。上例的三个窗口权重为 2/5、2/5、1/5。
- 一条事件只计算一次描述及 EOS 的 NTP，损失为 `caption_ce + visual_weight × visual_cosine_loss`，默认权重 1。两路梯度都更新 Q-Former。用 `--visual-weight 0` 关闭重建分支。评测生成只使用查询输出和固定提示。
- 每次更新先固定 32 个事件，仅在这 32 条内按语言模型输入长度排序。每个微批的损失先求和，再除以本次更新的事件总数，累积完才执行一次 AdamW。跨轮拼批，训练末尾不足 32 条时按实际条数归一化。学习率固定 2e-5，最多 10 轮，连续 100 步原始训练 caption CE 未创新低时早停。

### 动态组批

| 参数 | 默认值 | 含义 |
|---|---:|---|
| `--ebs` | 32 | 每次更新包含的事件数 |
| `--event-batch` | 12 | 一次语言模型前向最多并行多少个事件 |
| `--max-lm-tokens` | 4096 | 微批条数乘以最长输入长度的上限，包含提示、视觉前缀和描述。单条超限时独立处理，保留完整事件 |
| `--window-batch` | 16 | 一次 Q-Former 和视觉解码器调用并行处理的同形状窗口数 |

同一微批允许不同事件的同形状窗口一起编码，每个窗口独立计算注意力。按原顺序拼回每个事件的前缀，再把每条描述放在自己的真实前缀后。只在整条序列的末尾补齐，补齐位置不计入损失。反向传播按实际秒数给每条事件的窗口加权，再对不同事件等权平均。

若前向或反向出现 CUDA 显存不足，先拆分出错的微批，单事件再减半窗口并行数。清空当前步梯度后重算同一批事件，优化器更新不会被重试。单事件、单窗口仍超显存时直接报错。日志中 `micro_sizes` 记录每次语言模型调用的事件数，`padded_lm_tokens` 和 `real_lm_tokens` 可用于核对填充开销，`oom_retries` 记录重算次数。

按现有 450/50 清单和默认设置，4,286 条训练事件共 64,811 个窗口，474 条测试事件共 7,099 个窗口。平均每条训练事件向语言模型输入约 484 个视觉 token。最长 812 秒对应 406 个窗口、12,992 个视觉 token。

单张 A10 的缓存特征短测复用了逐事件版的 128 条训练样本。排除预热和压力测试后，两批常规样本的平均耗时从 55.95 降到 41.01 秒/步，NVML 平均利用率从 71.5% 升到 93.6%。包含 812 秒事件的压力批次保留了完整前缀，峰值占用 20.88 / 22.49 GiB。结果仅覆盖 k=2、Q32 和本节的默认组批设置，计时不含远端特征下载、检查点写入或评测。

以下命令在仓库根目录执行。清单目录需要 `events.json`、`test-events.json` 和 `sources.json`。仅执行第一条 audit 就可以核对窗口和前缀规模，不会启动训练。训练和评测各自需要对应划分的已发布特征。也可以将 `--features "$FEATURES"` 换为 `--clips "$CLIPS"`，直接读取原视频，按需重新编码。使用本地拆分权重时，额外传入 `--vision-file "$VISION"`。

```bash
export BUNDLE=runs/observe500-full-q96-20ep/bundle
export FEATURES=/models/vit-source2fps-v1
export QWEN=/opt/qwen3.5-4b
export RUN=runs/windowed-k2-q32
python stage1/train_windowed.py audit --bundle "$BUNDLE" -k 2 --queries 32
python stage1/train_windowed.py train --bundle "$BUNDLE" --features "$FEATURES" \
  --qwen "$QWEN" --init weights/internvideo2-32.safetensors --run "$RUN" -k 2 --queries 32 \
  --ebs 32 --event-batch 12 --max-lm-tokens 4096 --window-batch 16
CKPT=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["checkpoint"])' "$RUN/latest.json")
python stage1/train_windowed.py eval --bundle "$BUNDLE" --features "$FEATURES" \
  --qwen "$QWEN" --checkpoint "$RUN/$CKPT" --run "$RUN/test"
```

使用 `--queries 96 --init weights/internvideo2-96.safetensors` 可对照原生 32+64 查询。恢复时用 `--checkpoint "$RUN/$CKPT"` 替换训练命令的 `--init` 及其参数，复用同一输出目录和配置。每轮保留完整 checkpoint，轮内保留滚动断点。`metrics.jsonl` 分开记录两项损失、总损失和早停计数。评测由 checkpoint 恢复窗口长度与查询数，输出 `test.jsonl` 和 `evaluation.json`。事实正确率仍需对照视频复核。

流式调用时每个事件单独传入一个迭代器，逐秒产生 `[H, W, 2560]` 张量。已满的窗口立即输出，迭代器结束时才输出不足 k 秒的尾段。以下示例在 stage1 目录中使用已加载的冻结语言模型 `frozen`。

```python
import torch
from windowed import load_windowed

model = load_windowed(checkpoint_path, device="cuda")
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    windows = list(model.stream(one_event_grids))
    memory = torch.stack([z for start, end, z in windows])
    reply = model.generate(memory, frozen)
    start, end, z = windows[0]
    decoded = model.visual.reconstruct(z, (end - start, height, width))
```

## 整段压缩的数据流

1. [observe.py](observe.py) 按 split.csv 的 uid、行号和视频路径匹配 events.jsonl.gz。每个 [start_s, end_s) 从起点每 0.5 秒取一帧，按 2 FPS 采样。若起点没有正好同时间戳的帧，选窗口内的第一帧。随后用采样时刻及之前的最近帧。忽略 release_s、Summary、问题、历史及原标注 fps。标注正文内的时间文本原样保留。
2. [backbone.py](backbone.py) 将同一 Observe 的相邻采样帧组成不重叠的帧对。输入按 352×192 的像素预算等比缩小，再将宽高四舍五入到 32 的倍数。16∶9 横屏为 352×192，竖屏为 192×352，方形为 256×256。原文件保持不变。Qwen3VLVideoProcessor 关闭二次抽帧。冻结的 Qwen3.5-4B 视觉塔和 merger 每秒输出一组视觉特征。尾部落单时仅重复本段最后一帧。输出形状为 T × H × W × 2560，T 是帧对数，H、W 是合并后的网格。无全局平均池化。
3. [compressor.py](compressor.py) 将 2560 维视觉特征投影到 1408 维，再对每个 token 的 1408 个通道做 LayerNorm。归一化的缩放和偏置从 1 和 0 开始，与新适配器共同训练。随后为同一组的所有空间 token 加固定正弦时间编码。第 i 对的相对起始时间是 i 秒，从 0 开始。时间编码不含可训练参数。12 层 Q-Former 只输入 32 个学习查询和视觉特征，每隔一层做跨注意力。保留查询分支的 FFN 和 LayerNorm。初始化读取 InternVideo2-Chat 或 LAVIS InstructBLIP Vicuna-7B 的查询分支及 query_tokens。输出为 **32 × 768**。
4. 方案 A 将 32 个记忆向量投影到 2560 维作为冻结语言模型的连续前缀。固定提示为 “Describe the visual content of this video event in detail.”。仅计算描述和聊天结束符的因果交叉熵。视觉编码器关闭梯度，语言模型只冻结参数，保留输入梯度。每条描述先对有效 token 求均值，再让各事件等权参与优化。
5. 方案 B 使用时间及二维位置查询，通过宽度 512、8 头的单层交叉注意力从 32 个记忆向量重建视觉特征。目标为适配前的冻结特征，损失为 1 减余弦相似度。A+B 将两个事件级损失相加。B 中不执行语言前向。

每个微批处理一个完整事件，无需 padding。视觉塔按 --frame-batch 指定的帧对数分批，跨注意力按 --block 分块，以 logsumexp 合并全局归一化的注意力输出，并在反向时重算各块。不截断至 24 或 32 帧。全部帧特征和适配后的特征仍随时长线性占用显存。

例如 [10, 15) 秒的标注取 (10, 10.5)、(11, 11.5)、(12, 12.5)、(13, 13.5)、(14, 14.5) 五组，一次输出 32 个向量。描述损失监督事件内容，训练中没有边界分类头或切分损失。加载旧检查点时沿用 1 FPS 独立图像和学习式时间投影。新训练从预训练查询分支开始，不能直接使用旧单帧特征缓存代替双帧特征。

## 安装和运行

先按[仓库说明](../README.md)准备 data/events.jsonl.gz 和 data/split.csv，再进入 stage1 目录。使用 Python 3.12、匹配 GPU 的 PyTorch 和 [依赖版本](requirements.txt)。训练从本地读取视频、Qwen 和初始化权重。可用下面的脚本单独下载 InternVideo2-Chat 的查询分支。以下环境变量分别指向已解压的视频根目录、完整 Qwen Hugging Face 模型快照、查询分支权重和新的训练输出目录。视频根目录下应有 Gemini_New_Annotation/videos_clip。Qwen 参考 revision 为 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a。

```bash
python -m pip install -r requirements.txt
export MEDIA=/data/OneStreamer
export QWEN=/models/Qwen3.5-4B
export IV2=../weights/internvideo2-32.safetensors
python fetch_internvideo2.py "$IV2"  # 已有该权重时跳过
export RUN=/scratch/observe32-A
python -m unittest -v test_stage1
python train.py audit --media "$MEDIA"
python smoke.py --qwen "$QWEN" --media "$MEDIA" --internvideo2 "$IV2" --device cuda
python train.py train --media "$MEDIA" --qwen "$QWEN" --internvideo2 "$IV2" --arm A --run "$RUN"
python train.py eval --media "$MEDIA" --qwen "$QWEN" --arm A --checkpoint "$RUN/epoch-001.pt"
```

[fetch_internvideo2.py](fetch_internvideo2.py) 从 [InternVideo2-Chat 固定版本](https://huggingface.co/OpenGVLab/InternVideo2_Chat_8B_InternLM2_5/tree/095df6f950d5cebcda3bb841aa0dab067f8255b0) 按范围读取 255 个张量，包含 32 个主查询和查询分支，共 105,162,240 个参数。跳过额外 64 个查询、文本分支以及原模型的视觉和语言底座。接入 Qwen 的视觉适配和描述投影使用新初始化。训练计划记录初始化文件的 SHA-256。对照实验可将 --internvideo2 "$IV2" 替换为 --blip /models/instruct_blip_vicuna7b_trimmed.pth。两者与 --checkpoint 互斥。

audit 统计训练路径存在性，不逐条解码。训练入口发现缺文件直接停止。未指定初始权重时不会隐式改用随机初始化。可先用独立目录、--limit 2 --batch 2 跑小样本。B、A+B 分别用 --arm B 和 --arm A+B 在不同目录从相同初始权重开始。

[train.py](train.py) 默认单卡 CUDA BF16，串行处理 16 个事件后更新一次。使用 [StreamReady 训练配置](https://github.com/shehreen3764azad/StreamReady/blob/main/lavis/projects/streamready/train.yaml) 的 AdamW、β=(0.9, 0.999)、权重衰减 0.05（偏置和归一化参数除外）、5 轮、训练种子 42。只记录梯度范数并检查非有限值。数据划分种子保持 31。

预热按全部轮次的优化器更新总数计算，取 10% 向上取整。从 1e-8 线性增加到 2e-5，之后按更新步做余弦衰减，最低学习率参数为 0。按全局更新序号恢复学习率，显存拆批不改变调度。验证只用 validation，保留 test 与 development。每步记录 metrics.jsonl，默认每 100 步并在每轮结束保存参数、优化器、步数和随机数状态。检查点不包含 Qwen。

```bash
python train.py train --media "$MEDIA" --qwen "$QWEN" --arm A --run "$RUN" \
  --checkpoint "$RUN/step-000100.pt"
```

恢复时选择最近的完整检查点，保持训练设置、数据和底座路径相同。如需从早期步骤分支，使用新目录以免与已有文件重名。可调 --frame-batch 和 --block 控制单次计算规模，训练中途恢复时与原设置保持一致。

## Mac 试训与损失曲线

先在当前进程确认 `torch.backends.mps.is_available()`。在统一内存有限的 Mac 上，`--device mps --cpu-backbone` 将 Q-Former 和投影层放在 GPU，将冻结的 Qwen 放在 CPU。语言模型的梯度通过连续前缀回到投影层。词表投影每次转换 16,384 行权重，避免一次性展开整张 FP32 权重表。下面命令假定标注与本地视频一一对应且包含独立验证集。使用拆分底座时还要传 `--vision-file`。

```bash
python train.py train --media "$MEDIA" --qwen "$QWEN" --internvideo2 "$IV2" \
  --labels "$LABELS" --splits "$SPLITS" --arm A --device mps --cpu-backbone --mps-stats \
  --batch 1 --frame-batch 1 --eval-every 2 --eval-limit 4 --run "$RUN"
```

- `--mps-stats` 在每次更新的计算期间通过 macOS 的 ioreg 约每 0.5 秒采样一次整机 GPU 的 Device Utilization %，原始数据写入 `gpu.csv`。日志包含每步的样本数、均值、峰值和时长。其他应用也会影响读数，采样窗口不含验证或保存检查点的耗时。无法读取时发出警告并保留空值。
- `--eval-every N` 在初始化、每 N 次更新和最后一次更新后，关闭 dropout，分别对固定的训练和验证样本计算事件平均损失。每个划分按清单顺序取前 `--eval-limit` 条，默认上限 16。验证不更新参数。默认 `--eval-every 0` 仅记录训练日志。
- `metrics.jsonl` 保留每步更新前的训练 batch 损失和指定更新后的复测值。启用复测时自动刷新 `loss.csv` 和 `loss.png`。左图显示固定样本均值，右图为各步实际训练 batch 的损失。没有复测的步数对应 CSV 空值。可用 `python curves.py "$RUN"` 从日志重绘。
- `eval` 可传 `--internvideo2` 或 `--blip` 测量第 0 步基线，或传 `--checkpoint` 测量已训练模型。恢复训练时需保持初始化后的运行配置、复测间隔和样本数上限一致。

## Apple Silicon 本地 80/10/10 训练和评测

在仓库根目录执行下列命令。`OBSERVE100` 下需有 `events.jsonl.gz`、`split.csv` 和 `media/`。该入口读取项目本地拆分存储的 Qwen 权重，`QWEN_TEXT` 下含配置、分词器和 `text1.safetensors`、`text2.safetensors`，`VISION` 指向对应的视觉权重文件。

```bash
python stage1/run_observe.py @stage1/observe100-next.args --data "$OBSERVE100" \
  --qwen "$QWEN_TEXT" --vision "$VISION" --init weights/internvideo2-32.safetensors
```

- 用标注的 Observe 区间，2 FPS，连续两帧一组。ViT 和 Q-Former 在 MPS 上运行，训练和 NTP 评测时冻结的语言模型在 CPU 上计算损失。训练时梯度通过语言模型传回 32 个查询及其投影。
- 共 5 轮。按 42 加从 0 开始的轮次重新打乱，每 16 条按时长排序。默认 BS=2、GA=8、EBS=16，769 个事件每轮 49 次更新，合计 245 次。每轮最后 1 个事件单独更新，按实际数量归一化。245 次更新中前 25 次预热。根据填充后的长度将大批拆开，保留完整事件。每次更新的实际微批大小见 `metrics.jsonl` 中的 `microbatches`。
- 第 0 步、每 20 步和末步关闭 dropout，复测固定的 2 条训练和 2 条验证短事件。`loss.png` 和 `loss.csv` 同时记录固定样本和逐步训练损失。`gpu.csv` 记录整机 GPU 利用率。
- 第 1 步、每 5 步和每轮末步替换 `latest.pt`，再次使用同一配置和目录可恢复。训练完成后依次评测全部验证和测试样本，结果写入 `evaluation.json`。逐事件交叉熵见 `validation.jsonl` 和 `test.jsonl`。统计包括 EOS，分别按事件等权和按有效目标 token 等权汇总。
- 完整验证和测试单独使用 `--eval-batch-size`（默认 2，可选 8、4、2、1）。先按时长和文本长度排序，填充后每批最多 124 个一秒组、1,024 个语言模型输入 token。超过预算的单个事件仍完整处理。ViT 逐事件编码，Q-Former 和语言模型按批处理。如遇内存不足或非有限损失，当前划分的批量上限减半并重试，单样本仍失败则报错。训练和固定样本复测不受影响。
- `status.json` 中的 `microbatch` 和 `events` 对应当前评测批次。每批完成后按原始清单顺序原子写入已完成事件，续跑按事件 ID 跳过已有结果。可在续跑时调整评测批量上限。
- Test 的每个事件都保存两种结果。使用同一份 32 个投影向量，按真实描述前缀（teacher forcing）计算逐目标 token 的平均交叉熵 `ntp_loss`（等于旧字段 `caption_ce`，包含 EOS），再用固定提示词和全新的解码缓存贪心生成。生成分支不输入真实描述，无跨事件历史。Validation 仅计算交叉熵。
- Test 先写入 `test_ntp.jsonl` 和 `test_prefixes/`（每条 32 × 2560，BF16）。随后释放视觉塔和 Q-Former，用等长的视觉前缀重新组批。默认 `--generation-device auto` 优先使用 MPS 原生 BF16，加载前在推荐工作集内为解码预留 2 GiB。可捕获的内存不足会触发降批，单条仍失败或设备不兼容时自动切回 CPU。也可用 `--generation-device cpu` 或 `mps` 固定设备。每条生成记录的 `generation_device` 标明实际设备。两个阶段分别支持断点恢复。
- `test.jsonl` 每行含 `event`、`video`、`start`、`end`、`gt_caption`、`generated_caption`、`ntp_loss`、`caption_ce`、`targets`、`generated_tokens` 和 `finish_reason`。时间单位为秒。生成到 EOS 或最多 192 个新 token 为止，结束原因分别记为 `eos` 和 `length`。生成 token 数不含 EOS。旧版只有 loss 的 Test 行会重新评测。解码进度见 `status.json`，完整测试后 `evaluation.json` 汇总生成数量、截断和空文本数量。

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

- 本地训练索引含 19,386 个视频片段、193,985 条 Observe、5,205,410 个一秒组（2 FPS 下共 10,410,820 帧）。E00 至 E03 依次有 6,968、9,293、152,983、24,741 条。历史清单中的 frames_1fps 表示一秒组数。
- smoke.py 默认选择训练样本 E02.4374 的第 6 个 Observe。用 --uid 和 --index 更换样本，序号从 0 开始。同时省略 --blip 和 --internvideo2 可用随机初始化的 Q-Former 验证梯度。该检查不执行优化器更新。
- 旧版 1 FPS 的 CPU 检查使用 E02.4374 第 6 个 Observe，87–91 秒，4 × 17 × 30 × 2560 → 32 × 768。查询、输入适配、时间投影、跨注意力和语言投影梯度均非零，底座无参数梯度。CPU 采用 FP32 视觉塔和逐层 FP32 矩阵乘法适配 BF16 权重。
- CPU 单元测试覆盖标注切分、长序列分块前后输出与梯度、权重映射、因果标签、冻结反传、三种损失、优化器更新和恢复。小维度 812 帧测试不代表全分辨率显存测试。尚未在真实 InstructBLIP 权重或 CUDA 全量数据上验证训练效果。

## 关闭额外时间编码的对照

在 run_observe.py 中加 `--no-temporal-pe` 可跳过正弦时间编码。ViT 继续使用 2 FPS 成对输入。计划在 `memory.positions` 记录 `none`，通用 eval、单独测试和 Stage 2 加载编码器时都沿用该设置。历史 1 FPS 检查点继续使用其学习式时间投影。

新实验用独立的 `--run` 目录，保留原来的训练参数、`--subset` 和模型路径。加入 `--cache-vision --cached-lm mps --vision-cache-from <原运行目录> --no-temporal-pe --test-device mps` 可从 InternVideo2 初始化并复用冻结 ViT 的特征。训练前核验数据划分、标注、视觉配置、权重指纹和每个缓存张量。训练和测试结果都写入新目录。

## 视觉归一化与单视频过拟合

新训练默认启用视觉 LayerNorm，可用 `--no-visual-layernorm` 建立对照。归一化使用新的仿射参数，InternVideo2 初始化文件仍只提供查询分支。评测从 checkpoint 恢复结构，历史 checkpoint 沿用原有路径。启用归一化的实验从初始化权重开始，在新目录训练。ViT 缓存保存在视觉适配器之前，可继续使用。

在 [overfit_observe.py](overfit_observe.py) 中，时间编码默认关闭，`--temporal-pe` 可开启。第一组归一化对照沿用原实验的学习率和调度。若需要单独检验更长的过拟合训练，可加 `--no-dropout --no-lr-decay`，用 `--epochs` 指定轮数。19 条事件在 EBS 16 下每轮更新 2 次，150 轮对应 300 次更新。加 `--no-lr-decay` 时线性预热结束后保持 2e-5。对照结果同时查看原配与交换前缀的 NTP loss，以及自由生成的内容。

## MPS 测试

在原运行参数上追加 `--test-device mps`，测试的 ViT、Q-Former、描述投影和语言模型都在 MPS 上运行。保存每个事件的前缀和 NTP Loss 后，释放视觉塔和压缩模块，复用同一份语言模型做自由生成。显存不足时先减小批量，单个事件仍无法运行时会报错。使用 `--cached-lm mps` 续训时默认启用这一测试路径。

已有最终检查点时，追加 `--test-only --test-device mps` 可直接评测。程序核对训练计划和训练步数，只加载压缩模块权重，跳过优化器。用 test.jsonl 中的 `ntp_device` 和 `generation_device` 核对每个事件的执行设备。

## 按视频抽样

给 run_observe.py 传入 `--subset subset.json`，文件含 train、test 两个视频 UID 数组。省略 validation 会关闭全部验证及固定样本复测。加 `--cache-vision` 可在当前运行目录复用冻结 ViT 特征。10 个训练视频的 102 条事件在 EBS 16 下每轮更新 7 次，5 轮共 35 次，前 4 次预热。

## 在训练缓存完整后切换设备

保留原来的训练参数和运行目录，包括 `--cache-vision`。仅在跳过验证且训练集已有完整特征和检查点时使用下列选项。

- `--cached-lm cpu --benchmark-update` 从 latest.pt 恢复，卸载视觉塔，计时一次完整更新。结果写在 benchmark-cpu 子目录，退出时丢弃该次参数更新。
- `--cached-lm mps` 从同一检查点继续训练。冻结的 BF16 语言模型常驻 MPS，在反向传播时逐层重算激活。训练期间只读视觉缓存，测试阶段重新加载视觉塔。使用 `--cached-lm cpu` 可恢复到 CPU 语言模型并继续读取缓存。

plan.json 保留首次运行的配置。device_history.jsonl 记录续训时的设备配置，metrics.jsonl 记录每次更新的实际设备、微批耗时和内存采样。比较相同 update 的 events 和 microbatches 是否一致，再计算速度比。耗时含优化器更新，不含加载模型和保存检查点。

### Observe100 联合训练：在线事件切分和 Q-Former

在现有 Modal 入口使用 `--observe100 --segmentation --code-revision HEAD` 选择联合训练。在没有传入 `--verified-free` 时，入口在创建 Modal 作业前退出。带 LayerNorm 的 Q-Former 仍按原计划从 InternVideo2 初始化，冻结 ViT 和语言模型。80/10/10 沿用原始划分，BS8 × GA4，EBS 32，三遍共 72 次完整更新。checkpoint 同时保存切分头、Q-Former、caption projector 和优化器。

每收到一组已编码的帧对，就对该一秒区间做一次决定。标为 `t` 的缓存含该秒的两个采样帧，因此决策只在帧对就绪后发布，预测边界归到该组的起点。三组输入分别为上个切点以来截至上一秒的逐 patch 均值、上一秒和当前秒。每组保留原始 H×W×2560。宽屏共有 198 个视觉 tokens，另加一个读出位置。两层 Pre-LN Transformer 各用 8×64 维注意力、2560 维残差及一个 2560→2560 的 GELU 线性层。组类型和二维位置共同区分 patch。动作词表是切分头自己的 `<CONTINUE>` 和 `<CUT>`。

同一次优化器更新累积两项梯度：32 个 GT event 的平均 caption NTP，以及这些 event 中全部有效秒的加权动作交叉熵。两项权重均为 1，动作损失按本次更新的样本权重和归一化。CUT 权重取训练集 CONTINUE/CUT 数量比。首秒初始化、流末尾收尾均不产生训练标签。打乱 caption batch 时，GT 边界的正例仍从上一段缓存读取均值和末帧。验证与测试从每个视频的第一秒在线回放，以模型自己的 CUT 重置均值并封存旧段，固定阈值 0.5。输出每个预测段的起止秒、内部切点数及 0、1、2 秒容差的一对一边界 F1。原有 caption NTP 与 test 自由生成使用 GT 段。推理 API `segmentation.stream_events` 在预测切点和视频末尾返回对应的 Q-Former learnables。

联合训练把冻结 ViT 的缓存保存在独立的 Modal Volume，以视觉配置、标签文件和划分文件的摘要标识。新作业先读取该 Volume，缺项优先导入本地 Observe10 的兼容缓存，其余按需计算。每次作业独立保存优化器与 checkpoint。续跑沿用原运行目录中的 `joint-cache.json`。输入网格由实际视频纵横比决定。
