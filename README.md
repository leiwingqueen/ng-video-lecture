# Let's build GPT 动手练习

跟着 Andrej Karpathy 的课，用仓库里的 Tiny Shakespeare 语料，从字符级 Bigram 写到能逐字生成台词的 GPT。字符编码、训练集划分、优化器和训练循环已经就绪。打开源码搜索 `TODO` 即可找到练习入口。[课程视频](https://www.youtube.com/watch?v=kCc8FmEb1nY) · [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html)

## 开始第一题

在仓库根目录运行以下命令。项目已用 Python 3.12 验证。

```sh
uv venv --python 3.12 --allow-existing .venv
uv pip install --python .venv/bin/python torch numpy
source .venv/bin/activate
python -m unittest test_practice.Batch
```

首次运行会看到带练习编号的 `NotImplementedError`。打开 `practice.py`，实现 `get_batch` 后重新运行同一条命令。测试使用小张量，可以在 CPU 上运行。

## 练习顺序

每完成一行，运行 `python -m unittest test_practice.检查名`，把「检查名」替换为最后一列的英文名。代码注释里的 B、T、C、V 分别表示批大小、序列长度、嵌入维度和词表大小。

| 顺序 | 实现位置 | 完成目标 | 检查名 |
| --- | --- | --- | --- |
| 1 | `practice.py · get_batch` | 从同一段原文取输入和目标。例如原文是 ABCD，窗口长度为 3 时，ABC 的目标是 BCD。 | `Batch` |
| 2 | `bigram.py · BigramLanguageModel.forward` | 用当前字符预测下一字符，并在给定目标时计算交叉熵。 | `Bigram` |
| 3 | `practice.py · LanguageModel.generate` | 从前缀开始逐字采样，支持生成比上下文窗口更长的文本。 | `Sampling` |
| 4 | `gpt.py · Head.forward` | 实现单头缩放点积注意力。改变未来字符时，之前位置的输出应保持一致。 | `Attention` |
| 5 | `gpt.py · MultiHeadAttention.forward`、`Block.forward` | 拼接多个头，在 Transformer 块中连接归一化、注意力、前馈网络与残差。 | `Transformer` |
| 6 | `gpt.py · GPTLanguageModel.forward` | 组合字符和位置嵌入，经过各层得到每个位置的预测。 | `GPT` |

## 跑通训练和生成

完成前 3 题后运行 `python bigram.py --quick`。完成全部练习后运行以下命令。

```sh
python -m unittest -v test_practice
python gpt.py --quick
```

`--quick` 使用小批次训练 3 步，再生成 32 个字符，用来确认数据、反向传播和采样能连在一起工作。观察生成质量时，运行 `python bigram.py` 或 `python gpt.py`，使用课程的训练规模。GPT 默认训练 5000 步，有 CUDA 时自动使用 GPU。

想在做完后对照课程原版，可用 `git show master:bigram.py` 或 `git show master:gpt.py`。

## License

MIT
