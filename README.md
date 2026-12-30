# Streaming Video Understanding

[Stage 1 训练说明](stage1/README.md) · [训练入口](stage1/train.py) · [模型](stage1/compressor.py) · [实验配置](config.json)

使用冻结的 Qwen3.5-4B 和无问题输入的 Q-Former，将任意长度的 Observe 片段压缩成 32 × 768 个特征值。训练按 OneStreamer 的 Observe 起止时间以 2 FPS 采样，每对相邻帧联合编码一次，再经视觉适配、LayerNorm 和固定正弦时间编码送入 Q-Former。在线切分和检索留到后续阶段。

## 准备标注

从 [OneStreamer-1M](https://huggingface.co/datasets/MCG-NJU/OneStreamer-1M/tree/47c9043b66a4471ee0b34454c6d93cb1dadfa1f8) 准备 [files.json](data/files.json) 列出的四个 Proactive Caption Memory 标注文件。保持原始相对路径或将四个 JSONL 放在同一目录。以下命令使用 Python 3.12，在仓库根目录执行。

```bash
python data/prepare.py --metadata /data/OneStreamer-1M
```

脚本校验原始文件，提取连续的 Observe 区间，去除描述开头的区间标签，并按视频来源分组生成 data/events.jsonl.gz 和 data/split.csv。若已有项目生成的 events.jsonl.gz，可直接放到 data/ 下并仅执行 `python data/prepare.py --labels data/events.jsonl.gz`。若已具备配套的两个文件，跳过生成步骤。生成脚本不会覆盖已有文件。

| 划分 | 视频片段 | Observe 数量 |
| --- | ---: | ---: |
| 训练 | 19,386 | 193,985 |
| 验证 | 1,074 | 10,620 |
| 测试 | 1,085 | 10,783 |
| 切分规则开发 | 5 | 63 |

以上为标注统计。视频、模型权重和生成的标注文件均不随代码分发。

## 验证代码

```bash
cd stage1
python -m pip install -r requirements.txt
python -m unittest -v test_stage1
python train.py audit --media /data/OneStreamer
```

单元测试不需要视频和模型权重。audit 检查训练集的视频路径。完整训练、验证和断点恢复命令见 [Stage 1](stage1/README.md)。
