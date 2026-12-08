"""按 README 中的类名运行单个练习的检查。"""

import unittest

import torch
from torch.nn import functional as F

from bigram import BigramLanguageModel
from gpt import Block, GPTLanguageModel, Head, MultiHeadAttention
from practice import LanguageModel, get_batch


class Batch(unittest.TestCase):
    def test_windows_and_targets(self):
        torch.manual_seed(1337)
        data = 3 * torch.arange(11)
        x, y = get_batch(data, 128, 4, "cpu")
        self.assertEqual(x.shape, (128, 4))
        self.assertEqual(x.dtype, torch.long)
        self.assertEqual(x.device.type, "cpu")
        self.assertEqual(set(x[:, 0].tolist()), set(data[:-4].tolist()))
        torch.testing.assert_close(x, x[:, :1] + 3 * torch.arange(4))
        torch.testing.assert_close(y, x + 3)

    def test_only_one_valid_window(self):
        data = torch.tensor([2, 9, 1, 7])
        x, y = get_batch(data, 1, 3, "cpu")
        torch.testing.assert_close(x, data[:3].unsqueeze(0))
        torch.testing.assert_close(y, data[1:].unsqueeze(0))


def check_predictions(case, model):
    x = torch.tensor([[1, 3, 2], [0, 1, 2]])
    y = torch.tensor([[3, 2, 0], [1, 2, 3]])
    logits, loss = model(x)
    case.assertEqual(logits.shape, (2, 3, 4))
    case.assertIsNone(loss)
    flat, loss = model(x, y)
    torch.testing.assert_close(flat, logits.reshape(6, 4))
    torch.testing.assert_close(loss, F.cross_entropy(flat, y.flatten()))
    loss.backward()
    for name, p in model.named_parameters():
        case.assertIsNotNone(p.grad, name)
        case.assertTrue(torch.isfinite(p.grad).all(), name)
    return logits


class Bigram(unittest.TestCase):
    def test_next_token_logits(self):
        model = BigramLanguageModel(4)
        logits = check_predictions(self, model)
        torch.testing.assert_close(logits[0, 0], model.token_embedding_table.weight[1])


class Sampling(unittest.TestCase):
    def test_context_and_sampling(self):
        class ToyModel(LanguageModel):
            block_size = 2

            def forward(self, idx, targets=None):
                self.windows.append(idx.clone())
                # 两个候选 token 等概率，其余 token 不可能出现。
                logits = torch.full((*idx.shape, 4), -torch.inf)
                logits.scatter_(-1, (idx % 2 * 2).unsqueeze(-1), 0.)
                logits.scatter_(-1, (idx % 2 * 2 + 1).unsqueeze(-1), 0.)
                return logits, None

        torch.manual_seed(1337)
        model = ToyModel()
        model.windows = []
        prompt = torch.tensor([[2, 0, 1]]).repeat(64, 1)
        torch.testing.assert_close(model.generate(prompt, 0), prompt)
        result = model.generate(prompt, 3)
        self.assertEqual(result.shape, (64, 6))
        torch.testing.assert_close(result[:, :3], prompt)
        self.assertEqual(len(model.windows), 3)
        for step, window in enumerate(model.windows):
            torch.testing.assert_close(window, result[:, step + 1:step + 3])
            next_token = result[:, step + 3]
            torch.testing.assert_close(next_token // 2, window[:, -1] % 2)
        self.assertEqual(set(result[:, 3].tolist()), {2, 3})


class Attention(unittest.TestCase):
    def test_scaled_causal_attention(self):
        torch.manual_seed(1337)
        head = Head(head_size=3, n_embd=8, block_size=7, dropout=0.).eval()
        x = torch.randn(2, 5, 8)
        expected = F.scaled_dot_product_attention(head.query(x), head.key(x), head.value(x),
                                                  is_causal=True)
        torch.testing.assert_close(head(x), expected)
        torch.testing.assert_close(head(x[:, :2]), head(x)[:, :2])


class Transformer(unittest.TestCase):
    def test_parallel_heads(self):
        layer = MultiHeadAttention(2, 4, 8, 7, 0.)
        x = torch.randn(2, 3, 8)
        out = layer(x)
        self.assertEqual(out.shape, x.shape)
        out.sum().backward()
        for name, p in layer.named_parameters():
            self.assertIsNotNone(p.grad, name)

    def test_residual_path(self):
        block = Block(8, 2, 7, 0.)
        with torch.no_grad():
            for p in block.parameters():
                p.zero_()
        x = torch.randn(2, 3, 8)
        torch.testing.assert_close(block(x), x)


class GPT(unittest.TestCase):
    def test_training_and_causality(self):
        model = GPTLanguageModel(4, block_size=4, n_embd=8, n_head=2, n_layer=2, dropout=0.)
        check_predictions(self, model)
        a, _ = model(torch.tensor([[1, 2, 3]]))
        b, _ = model(torch.tensor([[1, 2, 0]]))
        torch.testing.assert_close(a[:, :2], b[:, :2])
