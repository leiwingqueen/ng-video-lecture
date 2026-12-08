"""Bigram 和 GPT 共用的数据、采样接口与训练循环。"""

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


def get_batch(data, batch_size, block_size, device):
    """TODO 1：从一维 token 序列随机取 B 个窗口。返回设备上的 x, y，形状均为 (B, T)。

    每个 y 都是同一段原文中 x 向后错一位的窗口。最后一个合法起点也可以取到。
    """
    x = []
    y = []
    n = len(data) - block_size
    for i in range(n):
        x.append(data[i:i + block_size])
        y.append(data[i + 1:i + 1 + block_size])
    x_tensor = torch.stack(x)
    y_tensor = torch.stack(y)
    r = torch.randint(0, n, (batch_size,))
    print(x_tensor[r])
    return x_tensor[r], y_tensor[r]
    # raise NotImplementedError("练习 1：实现 practice.get_batch")


class LanguageModel(nn.Module):
    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        """TODO 3：每次用最近 self.block_size 个 token 预测并采样一个新 token。

        idx 是 (B, T) 的前缀。保留完整前缀，返回 (B, T + max_new_tokens)。
        从最后一个时间步的概率分布随机采样。
        """
        raise NotImplementedError("练习 3：实现 LanguageModel.generate")


@torch.no_grad()
def estimate_loss(model, datasets, batch_size, block_size, device, eval_iters):
    model.eval()
    losses = {}
    for split, data in datasets.items():
        total = 0.0
        for _ in range(eval_iters):
            x, y = get_batch(data, batch_size, block_size, device)
            _, loss = model(x, y)
            total += loss.item()
        losses[split] = total / eval_iters
    model.train()
    return losses


def train(build_model, *, block_size, batch_size, steps, eval_interval, learning_rate, quick):
    torch.manual_seed(1337)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    text = Path(__file__).with_name("input.txt").read_text(encoding="utf-8")
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    data = torch.tensor([stoi[ch] for ch in text], dtype=torch.long)
    split = int(0.9 * len(data))
    datasets = {"train": data[:split], "val": data[split:]}

    model = build_model(len(chars), block_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    print(f"{sum(p.numel() for p in model.parameters()):,} parameters on {device}")
    for step in range(3 if quick else steps):
        if step % eval_interval == 0 or step == (2 if quick else steps - 1):
            losses = estimate_loss(model, datasets, batch_size, block_size, device,
                                   eval_iters=2 if quick else 200)
            print(f"step {step}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
        x, y = get_batch(datasets["train"], batch_size, block_size, device)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    model.eval()
    context = torch.zeros((1, 1), dtype=torch.long, device=device)
    tokens = model.generate(context, max_new_tokens=32 if quick else 500)
    print("".join(chars[i] for i in tokens[0].tolist()))
