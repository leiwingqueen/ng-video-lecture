import argparse
import math
from functools import partial

import torch
from torch import nn
from torch.nn import functional as F

from practice import LanguageModel, train


class Head(nn.Module):
    def __init__(self, head_size, n_embd, block_size, dropout):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        # 三角矩阵，用来控制attention只需要关注前面的token相关
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        """ 4：实现缩放点积注意力。每个位置只能看到自己和之前的位置。

        x 为 (B, T, C)，输出为 (B, T, head_size)。支持 T 小于 block_size。
        用 head_size 缩放分数，对注意力概率使用 dropout。
        """
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)
        v = self.value(x)
        # 计算相关性,shape是(B,T,T)
        score = q @ k.transpose(-2, -1)
        # print(f"x.shape:{x.shape},k.shape:{k.shape},score.shape:{score.shape}")
        head_size = k.shape[-1]
        score = score / math.sqrt(head_size)
        # 计算自注意力权重,用来控制attention只需要关注前面的token相关
        score = score.masked_fill(self.tril[:T, :T] == 0, float('-inf'))  # (B, T, T)
        # weights的shape是(B,T,T)
        weights = F.softmax(score, dim=-1)
        # TODO: 这里的作用是？
        self.dropout(weights)
        # 加权求和,output的size是(B,T,head_size)
        output = weights @ v
        # print(f"output.shape:{output.shape}")
        return output
        # raise NotImplementedError("练习 4：实现 Head.forward")


class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size, n_embd, block_size, dropout):
        super().__init__()
        self.heads = nn.ModuleList(
            [Head(head_size, n_embd, block_size, dropout) for _ in range(num_heads)]
        )
        self.proj = nn.Linear(head_size * num_heads, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        """TODO 5a：合并各个头的输出，再做输出投影和 dropout。保留 (B, T, C)。"""
        outs = []
        for head in self.heads:
            outs.append(head(x))
        multi_heads = torch.cat(outs, dim=-1)
        p = self.proj(multi_heads)
        p = self.dropout(p)
        return p
        # raise NotImplementedError("练习 5a：实现 MultiHeadAttention.forward")


class FeedFoward(nn.Module):
    def __init__(self, n_embd, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()
        self.sa = MultiHeadAttention(n_head, n_embd // n_head, n_embd, block_size, dropout)
        self.ffwd = FeedFoward(n_embd, dropout)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        """TODO 5b：依次接入注意力和前馈网络。每个子层使用 pre-norm 和残差连接。"""
        raise NotImplementedError("练习 5b：实现 Block.forward")


class GPTLanguageModel(LanguageModel):
    def __init__(self, vocab_size, block_size=256, n_embd=384, n_head=6, n_layer=6, dropout=0.2):
        super().__init__()
        self.block_size = block_size
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[
            Block(n_embd, n_head, block_size, dropout) for _ in range(n_layer)
        ])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        """TODO 6：组合 token 与位置嵌入，经 Transformer、最终归一化和词表投影预测。

        输入 idx 为 (B, T)。推理与训练时的返回约定同 Bigram 练习 2。
        """
        raise NotImplementedError("练习 6：实现 GPTLanguageModel.forward")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="用小型 GPT 训练 3 步并生成短文本")
    args = parser.parse_args()
    build_model = partial(GPTLanguageModel, n_embd=32, n_head=4, n_layer=2) if args.quick else GPTLanguageModel
    train(build_model, block_size=16 if args.quick else 256, batch_size=4 if args.quick else 64,
          steps=5000, eval_interval=500, learning_rate=3e-4, quick=args.quick)
