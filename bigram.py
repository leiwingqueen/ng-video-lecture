import argparse

from torch import nn
from torch.nn import functional as F

from practice import LanguageModel, train


class BigramLanguageModel(LanguageModel):
    def __init__(self, vocab_size, block_size=8):
        super().__init__()
        self.block_size = block_size
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        """2：根据当前 token 查表，预测下一个 token。

        返回 (logits, loss)。沿用课程接口：推理时 logits 为 (B, T, V)，
        loss 为 None；有 targets 时 logits 为 (B*T, V)，loss 为平均交叉熵。
        """
        # logits的shape就是(B,T,V)
        logits = self.token_embedding_table(idx)
        B = logits.shape[0]
        T = logits.shape[1]
        C = logits.shape[2]
        loss = None
        if targets is not None:
            logits = logits.view(B * T, C)
            targets = targets.view(B * T)
            loss = F.cross_entropy(logits, targets)
        return logits, loss
        # raise NotImplementedError("练习 2：实现 BigramLanguageModel.forward")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="用小批次训练 3 步并生成短文本")
    args = parser.parse_args()
    train(BigramLanguageModel, block_size=8, batch_size=4 if args.quick else 32,
          steps=3000, eval_interval=300, learning_rate=1e-2, quick=args.quick)
