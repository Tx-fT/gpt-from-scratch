# ============================================================
# 手搓 GPT · 阶段 7：温度采样 + top-k + KV Cache
# 相对阶段6的改动：
#   1. generate 支持 temperature 和 top_k
#   2. 新增 forward_cached / generate_cached：缓存每层的 K/V
#   3. 对比朴素生成与 KV Cache 生成的输出一致性和速度
# 运行：python 项目/coding6.py
# ============================================================
import sys
import time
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

# ---------------- 采样函数（阶段7） ----------------
def sample_next_token(logits, temperature=1.0, top_k=None):
    """logits: (B, vocab) -> 下一个 token id (B, 1)"""
    if temperature == 0:                       # 0 表示贪婪：直接取最大
        return torch.argmax(logits, dim=-1, keepdim=True)

    logits = logits / temperature              # 温度：<1 更保守，>1 更随机
#举例：logits = [2.0, 1.0, 0.0]，三个词的分数差距是 1.0 和 1.0
  #
  # ┌─────────────┬─────────────────┬───────────────────────┬──────────────┐
  # │ temperature │  缩放后 logits  │    softmax 后概率     │  最高词概率  │
  # ├─────────────┼─────────────────┼───────────────────────┼──────────────┤
  # │ 0.5         │ [4.0, 2.0, 0.0] │ [0.867, 0.117, 0.016] │ 0.867 很尖锐 │
  # ├─────────────┼─────────────────┼───────────────────────┼──────────────┤
  # │ 1.0         │ [2.0, 1.0, 0.0] │ [0.665, 0.245, 0.090] │ 0.665 原始   │
  # ├─────────────┼─────────────────┼───────────────────────┼──────────────┤
  # │ 2.0         │ [1.0, 0.5, 0.0] │ [0.507, 0.307, 0.186] │ 0.507 很平坦 │
  # └─────────────┴─────────────────┴───────────────────────┴──────────────┘
  #
  # 原因在于：softmax 是 e^z 归一化，指数函数会放大差距。
    if top_k is not None:                      # 只在概率最高的 k 个词里采样
        k = min(top_k, logits.size(-1))
        top_vals, _ = torch.topk(logits, k, dim=-1)
    #  torch.topk 返回两个张量：
  # - top_vals：每行最大的 k 个值，从大到小排好，形状 (B, k)
  # - 第二个返回的是这些值对应的列下标，本函数不需要，用 _ 忽略掉
        threshold = top_vals[:, [-1]]          # 第 k 大的值
#  top_vals[:, -1]     # 形状 (B,)     ← 少了一维
#   top_vals[:, [-1]]   # 形状 (B, 1)   ← 用列表索引，保留维度
        logits = logits.masked_fill(logits < threshold, float("-inf"))
#要计算本质维度相应
    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)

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
#训练时每个神经元以概率 p 被随机置 0，存活的按 1/(1-p) 放大；推理时不做任何丢弃。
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

    def forward_cached(self, x, past_kv=None):
        """带 KV Cache 的注意力：x 是新增的 token（T 可为 1），
           past_kv 是之前缓存的 (k, v)，形状 (B, T_past, hs)。
           返回 (out, (k_all, v_all))。"""
        B, T, C = x.shape
        k = self.key(x)      # (B, T, hs)
        q = self.query(x)
        v = self.value(x)

        if past_kv is not None:
            past_k, past_v = past_kv#解包元组，获取 past_k 和 past_v，q是新的token
            past_len = past_k.shape[1]
            k = torch.cat([past_k, k], dim=1)      # (B, T_past+T, hs)第二个维度相加
            v = torch.cat([past_v, v], dim=1)
        else:
            past_len = 0

        L = k.shape[1]#所以 shape[1]就是“已经缓存了几个 token”
        wei = q @ k.transpose(-2, -1) * (k.shape[-1] ** -0.5)   # (B, T, L)T：是新的长度，L：是加上之前的总长

        # 掩码：第 i 个 query（全局位置 past_len+i）只能看 key 位置 <= past_len+i
        q_pos = torch.arange(past_len, past_len + T, device=x.device).unsqueeze(1)  # (T,1)
        #[[2],
        #[3]]
        k_pos = torch.arange(L, device=x.device).unsqueeze(0)                       # (1,L)
        # [[0, 1, 2, 3]]
        allow = k_pos <= q_pos #把超出范围的 key 位置设为 False                                                      # (T,L)：广播机制bool矩阵，T与L一一对应
        wei = wei.masked_fill(~allow, float("-inf"))#~allow：取反，把超出范围的 key 位置设为 True

        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        out = wei @ v
        return out, (k, v)
#forward_cached 只给新 token 算 Q/K/V，把历史 K/V 拼在后面得到 L 个 key；用“key 位置 ≤ query 全局位置”动态构造掩码替代固定 tril；在 L 个 key 上 softmax 后加权全量 V，输出新
#token 的结果，并把完整的 (k, v) 作为下一步的缓存返回。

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

    def forward_cached(self, x, past_kv=None):
        outs = []
        presents = []
        for i, h in enumerate(self.heads):
            past = None if past_kv is None else past_kv[i]
            o, present = h.forward_cached(x, past)
            outs.append(o)
            presents.append(present)
        out = torch.cat(outs, dim=-1)
        return self.resid_dropout(self.proj(out)), presents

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

    def forward_cached(self, x, past_kv=None):
        sa_out, present = self.sa.forward_cached(self.ln1(x), past_kv)
        x = x + sa_out
        x = x + self.ffwd(self.ln2(x))
        return x, present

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
        x = self.blocks(x)                                         # (B,T,C) 过 N 层 Block
        x = self.ln_f(x)                                          # final LN
        logits = self.lm_head(x)                                  # (B,T,vocab)

        loss = None
        if targets is not None:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        for _ in range(max_new_tokens):
            # 位置编码只有 block_size 个位置，上下文超过就裁掉最前面的
            idx_cond = idx[:, -self.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            idx_next = sample_next_token(logits, temperature, top_k)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx

    @torch.no_grad()
    def forward_cached(self, idx, past_kv=None):
        """KV Cache 版前向：只计算 idx 这些新 token，复用 past_kv。
           返回 (logits, 新的 past_kv)。"""
        B, T = idx.shape
        if past_kv is None:
            past_len = 0
        else:
            past_len = past_kv[0][0][0].shape[1]   # block0-head0 的 k 的长度
        if past_len + T > self.block_size:
            raise ValueError(
                f"总长度 {past_len + T} 超过 block_size={self.block_size}，KV Cache 无法继续"
            )

        tok = self.token_embedding_table(idx)
        pos_idx = torch.arange(past_len, past_len + T, device=idx.device)
        pos = self.position_embedding_table(pos_idx)
        x = self.dropout(tok + pos)

        presents = []
        for i, block in enumerate(self.blocks):
            past = None if past_kv is None else past_kv[i]
            x, present = block.forward_cached(x, past)
            presents.append(present)

        x = self.ln_f(x)
        logits = self.lm_head(x)
        return logits, presents

    @torch.no_grad()
    def generate_cached(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        if idx.shape[1] + max_new_tokens > self.block_size:
            raise ValueError(
                f"KV Cache 下总长度不能超过 block_size={self.block_size}，"
                f"当前前缀 {idx.shape[1]}，最多还能生成 {self.block_size - idx.shape[1]} 个"
            )
        logits, past = self.forward_cached(idx, None)   # 先处理已有前缀，建立 cache
        out = idx
        for step in range(max_new_tokens):
            idx_next = sample_next_token(logits[:, -1, :], temperature, top_k)
            out = torch.cat((out, idx_next), dim=1)
            if step != max_new_tokens - 1:
                logits, past = self.forward_cached(idx_next, past)   # 只喂新 token
        return out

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
        optimizer.step()

    CKPT_PATH = Path(__file__).resolve().parent / "gpt_model.pt"
    torch.save(model.state_dict(), CKPT_PATH)   # 保存训练好的权重，方便离线测试

    model.eval()   # 生成前关闭 dropout
    context = torch.zeros((1, 1), dtype=torch.long, device=device)

    # 温度 + top-k 采样
    out = model.generate(context, max_new_tokens=300, temperature=0.8, top_k=40)
    print("---- 生成结果（温度 0.8 + top_k=40）----")
    print(decode(out[0].tolist()))

    # KV Cache 正确性与速度验证
    print("---- KV Cache 验证与测速 ----")
    _ = model.generate(context, 5, temperature=0)          # 预热
    _ = model.generate_cached(context, 5, temperature=0)

    a = model.generate(context, 60, temperature=0)
    b = model.generate_cached(context, 60, temperature=0)
    print("贪婪生成：朴素 vs KV Cache 完全一致:", torch.equal(a, b))

    t0 = time.perf_counter()
    model.generate(context, 60, temperature=0)
    t1 = time.perf_counter()
    t2 = time.perf_counter()
    model.generate_cached(context, 60, temperature=0)
    t3 = time.perf_counter()
    naive_t, cached_t = t1 - t0, t3 - t2
    print(f"朴素 {naive_t:.3f}s | KV Cache {cached_t:.3f}s | 加速 {naive_t / cached_t:.2f}x")

    # 批量更大时再对比一次（GPU 才吃得饱）
    context_big = torch.zeros((32, 1), dtype=torch.long, device=device)
    _ = model.generate(context_big, 5, temperature=0)
    _ = model.generate_cached(context_big, 5, temperature=0)
    t0 = time.perf_counter()
    model.generate(context_big, 60, temperature=0)
    t1 = time.perf_counter()
    t2 = time.perf_counter()
    model.generate_cached(context_big, 60, temperature=0)
    t3 = time.perf_counter()
    print(f"[B=32] 朴素 {t1 - t0:.3f}s | KV Cache {t3 - t2:.3f}s | 加速 {(t1 - t0) / (t3 - t2):.2f}x")


if __name__ == "__main__":
    main()
