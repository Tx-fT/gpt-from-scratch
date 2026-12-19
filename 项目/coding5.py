# ============================================================
# 手搓 GPT · 阶段 6：放大模型 + Dropout + 长期训练
# 相对阶段5的改动：
#   1. 放大：block_size 8→64，n_embd 32→128，n_layer 3→4
#   2. 加 Dropout：注意力、FFN、残差、词嵌入后
#   3. 学习率 1e-2 → 1e-3，训练 4000 步
#   4. 加梯度裁剪，稳定训练
# 运行：python 项目/coding5.py
# ============================================================
import sys
from pathlib import Path
import torch
import torch.nn as nn
from torch.nn import functional as F

sys.stdout.reconfigure(encoding="utf-8")
torch.manual_seed(1337)

device = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------- 超参数 ----------------
block_size = 64       # 上下文长度 T（阶段6放大）
batch_size = 32       # B
n_embd = 128          # 词向量维度 d
n_head = 4            # 注意力头数
head_size = n_embd // n_head   # 每个头的维度 = 128/4 = 32
n_layer = 4           # 堆叠几个 Block
dropout = 0.1         # Dropout 概率
max_iters = 4000
eval_interval = 500
eval_iters = 100
learning_rate = 1e-3

# ---------------- 阶段1：数据 + 词表（与阶段2相同） ----------------
DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "input.txt"
text = DATA_PATH.read_text(encoding="utf-8")
print(f"文本长度: {len(text)}")

chars = sorted(set(text))
vocab_size = len(chars)
print(f"词表大小: {vocab_size}")

stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]
decode = lambda ids: "".join(itos[i] for i in ids)
assert decode(encode(text[:100])) == text[:100]

data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]
print(f"train: {len(train_data)}, val: {len(val_data)}")

def get_batch(split):
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - block_size, (batch_size,))
    x = torch.stack([d[i : i + block_size] for i in ix])
    y = torch.stack([d[i + 1 : i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)

# ---------------- 单头因果自注意力（阶段3核心） ----------------
class Head(nn.Module):
    """单头因果自注意力：
       x (B,T,C) -> q,k,v (B,T,head_size) -> alpha (B,T,T) -> out (B,T,head_size)"""
    def __init__(self, n_embd, head_size, block_size, dropout):
        super().__init__()
        # 对应笔记：q = x @ Wq，k = x @ Wk，v = x @ Wv
        # nn.Linear 内部就是 x @ W.T + b；bias=False 表示不要偏置
        self.key   = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.dropout = nn.Dropout(dropout)   # 对注意力权重做 dropout
#  ▎ self.dropout = nn.Dropout(dropout) 是"用构造参数 dropout（比如 0.1）创建一个 Dropout 模块，并把它存成模型的属性
#  ▎ self.dropout"。左边是属性名，右边括号里是丢弃概率；之后在 forward 里用 self.dropout(x) 调用它，model.eval()
#  ▎ 会自动把它切到关闭状态。
        # 因果掩码：下三角全 1，上三角全 0（不参与训练，所以 register_buffer）
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):
        B, T, C = x.shape

        k = self.key(x)      # (B, T, head_size)
        q = self.query(x)    # (B, T, head_size)
        v = self.value(x)    # (B, T, head_size)

        # 笔记里的 scores = q @ k.T / sqrt(d_k)，得到 B 张 T×T 的相似度表
        wei = q @ k.transpose(-2, -1) * (k.shape[-1] ** -0.5)   # (B, T, T)

        # 因果掩码：右上角换成 -inf，softmax 后权重变成 0
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))

        # 每一行在"所有 key"上归一化 -> alpha（每行和为 1）
        wei = F.softmax(wei, dim=-1)                            # (B, T, T)
        wei = self.dropout(wei)                                 # 训练时随机丢一些注意力

        # 笔记里的 b = alpha @ V
        out = wei @ v                                           # (B, T, head_size)
        return out

class MultiHeadAttention(nn.Module):
    """多头注意力：n_head 个 Head 并行，各自独立算 alpha，
       输出拼回 n_embd 维，再用 Wo 融合。"""
    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()
        head_size = n_embd // n_head
        # 对应笔记："做 h 组独立的注意力机制"
        self.heads = nn.ModuleList(
            [Head(n_embd, head_size, block_size, dropout) for _ in range(n_head)]
        )
        # 对应笔记：Concat(head_1,...,head_h) @ Wo，把维度拉回 n_embd
        self.proj = nn.Linear(n_embd, n_embd)
        self.resid_dropout = nn.Dropout(dropout)   # 投影后的 dropout

    def forward(self, x):
        # 每个头输出 (B,T,head_size)，沿最后一维拼接 → (B,T,n_embd)
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.resid_dropout(self.proj(out))      # Wo 融合 → (B,T,n_embd)

class FeedForward(nn.Module):
    """前馈网络：每个位置独立做 n_embd -> 4*n_embd -> n_embd 的非线性加工"""
    def __init__(self, n_embd, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),      # FFN 输出后 dropout
        )

    def forward(self, x):
        return self.net(x)      # (B,T,C) -> (B,T,C)

class Block(nn.Module):
    """Pre-LN 的 Transformer 块：
       x = x + Attention(LN(x))
       x = x + FFN(LN(x))"""
    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.sa = MultiHeadAttention(n_embd, n_head, block_size, dropout)
        self.ln2 = nn.LayerNorm(n_embd)
        self.ffwd = FeedForward(n_embd, dropout)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))       # 残差 + 多头注意力
        x = x + self.ffwd(self.ln2(x))     # 残差 + FFN
        return x

# ---------------- 完整 GPT 模型（N 层 Block） ----------------
class GPTLanguageModel(nn.Module):
    def __init__(self, vocab_size, n_embd, n_head, n_layer, block_size, dropout):
        super().__init__()
        self.block_size = block_size
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)    # 词嵌入
        self.position_embedding_table = nn.Embedding(block_size, n_embd) # 位置编码（可学习）
        self.blocks = nn.Sequential(
            *[Block(n_embd, n_head, block_size, dropout) for _ in range(n_layer)]
        )
        self.ln_f = nn.LayerNorm(n_embd)        # Pre-LN 的 final LayerNorm
        self.lm_head = nn.Linear(n_embd, vocab_size)                     # 输出头
        self.dropout = nn.Dropout(dropout)      # 词嵌入+位置编码后的 dropout

    def forward(self, idx, targets=None):
        B, T = idx.shape

        tok = self.token_embedding_table(idx)                     # (B,T,C)
        pos = self.position_embedding_table(torch.arange(T, device=idx.device))  # (T,C)
        x = self.dropout(tok + pos)                               # (B,T,C)
        x = self.blocks(x)                                        # (B,T,C) 过 N 层 Block
        x = self.ln_f(x)                                          # final LN
        logits = self.lm_head(x)                                  # (B,T,vocab)

        loss = None
        if targets is not None:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            # 位置编码只有 block_size 个位置，上下文超过就裁掉最前面的
            idx_cond = idx[:, -self.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx

# ---------------- 训练（和阶段2完全相同） ----------------
def main():
    model = GPTLanguageModel(
        vocab_size, n_embd, n_head, n_layer, block_size, dropout
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    print("参数量:", sum(p.numel() for p in model.parameters()))

    @torch.no_grad()
    def estimate_loss():
        out = {}
        model.eval()
        for split in ["train", "val"]:
            losses = torch.zeros(eval_iters)
            for k in range(eval_iters):
                X, Y = get_batch(split)
                _, loss = model(X, Y)
                losses[k] = loss.item()
            out[split] = losses.mean().item()
        model.train()
        return out

    for it in range(max_iters):
        if it % eval_interval == 0:
            l = estimate_loss()
            print(f"step {it:4d} | train {l['train']:.4f} | val {l['val']:.4f}")

        xb, yb = get_batch("train")
        logits, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # 梯度裁剪
    #  ▎ clip_grad_norm_(model.parameters(), 1.0) 在所有参数的梯度上算一个总 L2 长度，超过 1.0 就把所有梯度按同一个比例缩短到
    #  ▎ 1.0，方向不变。它放在 loss.backward() 之后、optimizer.step()
    #  ▎ 之前，作用是防止偶发的梯度爆炸把参数带飞；末尾下划线表示原地修改梯度。
        optimizer.step()

    model.eval()   # 生成前关闭 dropout
    context = torch.zeros((1, 1), dtype=torch.long, device=device)
    out = model.generate(context, max_new_tokens=300)
    print("---- 生成结果（放大 + Dropout）----")
    print(decode(out[0].tolist()))


if __name__ == "__main__":
    main()