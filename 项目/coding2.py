# ============================================================
# 手搓 GPT · 阶段 3：单头因果自注意力
# 相对阶段2的改动：
#   1. 词嵌入 65→65 改成 65→n_embd（真正的词向量）
#   2. 加入可学习的位置编码（对应笔记里的"位置信息"）
#   3. 把"查表"换成 Q/K/V + 因果掩码 + alpha@V
#   4. 输出头改成 Linear(n_embd → vocab)
# 运行：python 项目/coding2.py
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
block_size = 8        # 上下文长度 T
batch_size = 32       # B
n_embd = 32           # 词向量维度 d（阶段3开始真正使用）
max_iters = 3000
eval_interval = 300
eval_iters = 100
learning_rate = 1e-2

# ---------------- 阶段1：数据 + 词表（与阶段2相同） ----------------
DATA_PATH = Path(__file__).resolve().parents[1]/ "data" / "input.txt"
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
    def __init__(self, n_embd, head_size, block_size):
        super().__init__()
        # 对应笔记：q = x @ Wq，k = x @ Wk，v = x @ Wv
        # nn.Linear 内部就是 x @ W.T + b；bias=False 表示不要偏置
        self.key   = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)

        # 因果掩码：下三角全 1，上三角全 0（不参与训练，所以 register_buffer）
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
    # 一、self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
    #  从里往外拆：
    #    torch.ones(B,B)   全1矩阵
    #    torch.tril(...)   只保留下三角(含对角线)，上三角变0
    #    register_buffer   注册成缓冲区：不训练，但随模型 .to(device)，存进 state_dict
    #  block_size=4 时：
    #    1 0 0 0
    #    1 1 0 0
    #    1 1 1 0
    #    1 1 1 1
    #  含义：第i行第j列=1 表示位置i能看位置j；0=未来，不能看
    #
    #  参数 / 缓冲区 / 普通属性 对比：
    #    参数 nn.Parameter/Linear：有梯度，训练，随模型搬设备，存state_dict
    #    缓冲区 register_buffer  ：无梯度，不训练，随模型搬设备，存state_dict
    #    普通属性 self.x=tensor  ：无梯度，不训练，不随模型搬设备，不存state_dict
    #  所以掩码必须用 register_buffer，否则 .to("cuda") 后仍在 CPU，报 device 错
    #  可选 persistent=False：不存进 state_dict（可由 block_size 重建）
    #
    def forward(self, x):
        B, T, C = x.shape

        k = self.key(x)      # (B, T, head_size)
        q = self.query(x)    # (B, T, head_size)
        v = self.value(x)    # (B, T, head_size)

        # 笔记里的 scores = q @ k.T / sqrt(d_k)，得到 B 张 T×T 的相似度表
        wei = q @ k.transpose(-2, -1) * (k.shape[-1] ** -0.5)   # (B, T, T)
        #transpose(-2,-1)：把 (B,T,hs) 的最后两维交换成 (B,hs,T)，这样才能和 (B,T,hs) 相乘。
        # 因果掩码：右上角换成 -inf，softmax 后权重变成 0
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))

        # 每一行在"所有 key"上归一化 -> alpha（每行和为 1）
        wei = F.softmax(wei, dim=-1)                            # (B, T, T)

        # 笔记里的 b = alpha @ V
        out = wei @ v                                           # (B, T, head_size)
        return out#多维实际上是最后二维矩阵乘法

# ---------------- 只有单头注意力的语言模型 ----------------
class SingleHeadLanguageModel(nn.Module):
    def __init__(self, vocab_size, n_embd, block_size):
        super().__init__()
        self.block_size = block_size
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)   # 词嵌入
        self.position_embedding_table = nn.Embedding(block_size, n_embd) # 位置编码（可学习）
        self.sa_head = Head(n_embd, n_embd, block_size)                  # 单头注意力
        self.lm_head = nn.Linear(n_embd, vocab_size)                     # 输出头

    def forward(self, idx, targets=None):#推理时不传targets默认参数为None
        B, T = idx.shape

        tok = self.token_embedding_table(idx)                     # (B,T,C)idx先传的是B*T然后才有查表的C
        pos = self.position_embedding_table(torch.arange(T, device=idx.device))  # (T,C)
        #位置编码也有一张表，查出T*（64向量）
        x = tok + pos                                             # (B,T,C)
        x = self.sa_head(x)                                       # (B,T,C)
        logits = self.lm_head(x)                                  # (B,T,vocab)
        #做平均

        loss = None
        # 训练/评估：给 targets → 算 loss
        # 生成：不给 targets（默认 None）→ loss 为 None
        if targets is not None:
            B, T, C = logits.shape#c是词表大小，这一维表示权重
            loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))#把 (B, T, C) 摊平成 (B*T, C)
        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            # 位置编码只有 block_size 个位置，上下文超过就裁掉最前面的
            idx_cond = idx[:, -self.block_size:]#二维，有“，”分隔，取得是每一批次的后block_size个位置
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]#取每批的最后一个元素的权重
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx

# ---------------- 训练（和阶段2完全相同） ----------------
def main():
    model = SingleHeadLanguageModel(vocab_size, n_embd, block_size).to(device)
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
                _, loss = model(X, Y)#只前向传播算loss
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
        optimizer.zero_grad(set_to_none=True)#清空上一步留下的 .grad。
        loss.backward()#反向传播
        optimizer.step()#更新参数

    context = torch.zeros((1, 1), dtype=torch.long, device=device)
#  - 形状 (1, 1)：1 条样本、1 个起始 token
#   - id = 0：词表里第 0 个字符（排序后通常是换行符 \n）
#   - dtype=long：embedding 要求整数索引
#   - device=device：模型在 cuda，起点也要在 cuda
    out = model.generate(context, max_new_tokens=300)
    print("---- 生成结果（单头注意力）----")
    print(decode(out[0].tolist()))


if __name__ == "__main__":
    main()
