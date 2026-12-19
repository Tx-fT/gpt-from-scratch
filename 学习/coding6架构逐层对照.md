# 按 Transformer 架构把 `项目/coding6.py` 从头到尾捋一遍

> 目的：把代码的每一块对应到 Transformer 架构图上，同时标出训练和推理时向量怎么流、形状怎么变。
> 行号对应当前版本的 `项目/coding6.py`。

先看整张架构图，代码就是按这个顺序写的：

```
文本 "…"
  │ ① 编码
  ▼
token id  (B, T)
  │ ② 查表
  ▼
词嵌入 tok (B,T,C) + 位置编码 pos (T,C)
  │ ③ dropout
  ▼
┌──────────────── Block × 4 ────────────────┐
│  x ─► LN ─► MultiHeadAttention ─► + ─┐    │
│  ▲                                   │    │
│  └────────────── 残差 ────────────────┘    │
│  x ─► LN ─► FeedForward ─► + ────────┐    │
│  ▲                                   │    │
│  └────────────── 残差 ────────────────┘    │
└───────────────────────────────────────────┘
  │ ④ final LN
  ▼
lm_head (Linear C→vocab)
  │ ⑤
  ▼
logits (B, T, 65)
  ├── 训练：cross_entropy(logits, y) ──► loss ──► 反向传播 ──► 更新参数
  └── 推理：取最后一行 ──► 温度 / top-k ──► softmax ──► 采样 ──► 新 token
```

---

## 0. 超参数（`coding6.py:22-32`）—— 架构的尺寸

| 变量 | 值 | 架构里的名字 | 含义 |
|---|---|---|---|
| `block_size` | 64 | 上下文长度 `T` | 一次看 64 个字符 |
| `batch_size` | 32 | `B` | 一次并行 32 段 |
| `n_embd` | 128 | `d_model` / `C` | 每个 token 的向量维度 |
| `n_head` | 4 | `h` | 多头数量 |
| `head_size` | 32 | `d_k = d_v` | 每个头分到的维度 = 128/4 |
| `n_layer` | 4 | `N` | Block 堆叠层数 |
| `dropout` | 0.1 | — | 训练时随机丢弃比例 |
| `max_iters` / `eval_interval` / `eval_iters` | 4000 / 500 / 100 | — | 训练步数、每 500 步评估、评估采样 100 批 |
| `learning_rate` | 1e-3 | — | AdamW 学习率 |

---

## 1. 数据与词表（`coding6.py:35-60`）—— 架构的输入

```python
DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "input.txt"
text = DATA_PATH.read_text(encoding="utf-8")        # 1,115,394 个字符
chars = sorted(set(text))                           # 去重排序 → 65 个字符
vocab_size = len(chars)                             # 65，输出层最后一维
stoi / itos / encode / decode
data = torch.tensor(encode(text), dtype=torch.long) # (1115394,)
n = int(0.9 * len(data))
train_data = data[:n]      # 1003854
val_data  = data[n:]       # 111540
```

`get_batch`（`coding6.py:55-60`）：

```python
ix = torch.randint(len(d) - block_size, (batch_size,))        # 随机 32 个起点
x = torch.stack([d[i : i + block_size] for i in ix])          # (32, 64)
y = torch.stack([d[i + 1 : i + block_size + 1] for i in ix])  # (32, 64)
```

**输入去向**：`x` 的每个位置是字符 id，`y[b, t] = x[b, t+1]`，即“下一个字符”。
`32 × 64 = 2048` 个位置，每个位置都是一个训练样本（位置 t 的上下文 → 预测第 t+1 个）。
训练时 `x, y` 都喂给模型；推理时只有 `x`，没有 `y`。

---

## 2. 词嵌入 + 位置编码（`GPTLanguageModel.__init__` 240-241，`forward` 252-254）

```python
self.token_embedding_table    = nn.Embedding(vocab_size, n_embd)    # 表 65×128
self.position_embedding_table = nn.Embedding(block_size, n_embd)    # 表 64×128

tok = self.token_embedding_table(idx)                     # (B,T) → (B,T,128)
pos = self.position_embedding_table(torch.arange(T))      # (T,) → (T,128)
x = self.dropout(tok + pos)                               # (B,T,128)
```

- **词嵌入**：`nn.Embedding` 是查表，给 id 返回表里那一行。65 个字符各有 128 维向量。
- **位置编码**：GPT 用的是**可学习**位置编码，不是原论文的 sin/cos；64 个位置各有一行 128 维参数。
- **相加**：`pos` 是 `(T,128)`，自动广播到每个 batch → `(B,T,128)`。此时 x 里每个位置 = “我是谁（词向量）+ 我在哪（位置向量）”。

> 对应架构图：**Input Embedding + Positional Encoding** 那一块。

---

## 3. 单头因果自注意力 `Head`（97-131）—— 架构的 Self-Attention 单元

### 3.1 初始化（100-110）

```python
self.key   = nn.Linear(n_embd, head_size, bias=False)   # 128 → 32
self.query = nn.Linear(n_embd, head_size, bias=False)
self.value = nn.Linear(n_embd, head_size, bias=False)
self.dropout = nn.Dropout(dropout)
self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
```

对应笔记 `q = xWq, k = xWk, v = xWv`。`bias=False` 表示不要偏置；`tril` 是 64×64 的下三角矩阵，注册为 buffer（跟着搬设备、存 state_dict，但不训练）。

### 3.2 forward（112-131）—— 向量去向

```python
k = self.key(x)    # (B,T,128) @ (128,32) → (B,T,32)
q = self.query(x)  # (B,T,32)
v = self.value(x)  # (B,T,32)
```

每个 token 的 128 维向量被**三个不同的投影矩阵**分别压成 32 维的 q、k、v。

```python
wei = q @ k.transpose(-2, -1) * (k.shape[-1] ** -0.5)   # (B,T,T)
```

- `q @ kᵀ`：每个位置 i 的 q 和每个位置 j 的 k 做 32 维点积 → 相似度表 `(B,T,T)`
- `* 32**-0.5`：除以 `√d_k`，防止分数过大导致 softmax 饱和（梯度消失）

```python
wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
wei = F.softmax(wei, dim=-1)                            # alpha (B,T,T)
wei = self.dropout(wei)
out = wei @ v                                           # (B,T,32)
```

- 遮住未来（上三角）→ `-inf`，softmax 后精确为 0
- 每行在 T 个 key 上归一化，行和为 1
- 训练时对注意力权重做 dropout
- `alpha @ V`：每个位置按权重把各位置的 v 加权求和 → 输出 `(B,T,32)`

> 对应架构图：**Scaled Dot-Product Attention** 的 `softmax(QKᵀ/√d_k)V`，带 causal mask。

---

## 4. 多头注意力 `MultiHeadAttention`（169-197）—— h 组并行的 Head

```python
self.heads = nn.ModuleList([Head(n_embd, head_size, block_size, dropout) for _ in range(n_head)])
self.proj = nn.Linear(n_embd, n_embd)     # Wo：128 → 128
self.resid_dropout = nn.Dropout(dropout)
```

```python
out = torch.cat([h(x) for h in self.heads], dim=-1)   # 4 个 (B,T,32) 拼成 (B,T,128)
return self.resid_dropout(self.proj(out))             # Wo 融合 → (B,T,128)
```

- **4 个头**结构完全相同、参数各自独立，每个头自己学一套 Q/K/V 和注意力模式
- 每个头输出 32 维，沿最后一维拼回 128 维
- `proj`（Wo）把拼接结果再混合一次，形状回到 `(B,T,128)`，才能接残差

> 对应架构图：**Multi-Head Attention**（h=4，`d_k = d_model/h = 32`）。

---

## 5. 前馈网络 `FeedForward`（199-211）—— 架构的 FFN

```python
self.net = nn.Sequential(
    nn.Linear(n_embd, 4 * n_embd),   # 128 → 512
    nn.ReLU(),
    nn.Linear(4 * n_embd, n_embd),   # 512 → 128
    nn.Dropout(dropout),
)
```

- 对**每个位置独立**做“扩维 → 非线性 → 压回”，不跨位置交流（跨位置交流由注意力负责）
- 中间维是 4 倍（512），是 Transformer 的标准配置
- 输出 `(B,T,128)`

> 对应架构图：**Feed Forward** 子层（position-wise MLP）。

---

## 6. Transformer Block（213-233）—— 残差 + Pre-LN

```python
self.ln1 = nn.LayerNorm(n_embd)
self.sa  = MultiHeadAttention(...)
self.ln2 = nn.LayerNorm(n_embd)
self.ffwd = FeedForward(...)

def forward(self, x):
    x = x + self.sa(self.ln1(x))       # 残差 + 多头注意力
    x = x + self.ffwd(self.ln2(x))     # 残差 + FFN
    return x
```

- **Pre-LN**：先 LayerNorm 再进子层，子层输出加到主干 `x` 上。和原论文 Post-LN（先加残差再 LN）不同，训练更稳
- 两个残差都要求输出形状和输入一致 `(B,T,128)`，所以能一路加下去
- 输入输出都是 `(B,T,128)` → 可以无限堆叠

> 对应架构图：**Add & Norm** 两个子层，只是 LN 挪到了前面（Pre-LN）。

---

## 7. 完整模型 `GPTLanguageModel`（236-263）—— 组装整张图

```python
self.token_embedding_table = nn.Embedding(65, 128)
self.position_embedding_table = nn.Embedding(64, 128)
self.blocks = nn.Sequential(*[Block(...) for _ in range(4)])   # 4 层
self.ln_f = nn.LayerNorm(128)                                   # final LN
self.lm_head = nn.Linear(128, 65)                               # 输出头
self.dropout = nn.Dropout(0.1)
```

`forward(idx, targets=None)`（249-263）：

```python
tok = self.token_embedding_table(idx)                      # (B,T,128)
pos = self.position_embedding_table(torch.arange(T))       # (T,128)
x = self.dropout(tok + pos)                                # (B,T,128)
x = self.blocks(x)                                         # 过 4 个 Block (B,T,128)
x = self.ln_f(x)                                           # final LN
logits = self.lm_head(x)                                   # (B,T,65) 每个位置 65 个词分数

if targets is not None:
    loss = F.cross_entropy(logits.view(B*T, 65), targets.view(B*T))
```

- `lm_head` 把每个位置的 128 维向量映射成 65 个字符的分数
- 训练时：把 `(B,T,65)` 展平为 `(2048,65)`，和 `y` 展平后的 `(2048,)` 算交叉熵，**2048 个位置平均**
- 推理时 `targets=None`，只返回 logits，不算 loss
- `ln_f` 是 Pre-LN 架构才有的“最后一道归一化”，在 lm_head 之前

> 对应架构图：**Linear + Softmax** 输出层；本实现 softmax 放在 `cross_entropy` / 采样里做。

---

## 8. 训练路径（322-356）—— 整段并行 + 反向传播

```python
model = GPTLanguageModel(...).to(device)                  # 816,705 个参数
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

for it in range(max_iters):
    if it % eval_interval == 0:
        l = estimate_loss()                                # eval 模式，不计算图
        print(...)
    xb, yb = get_batch("train")                            # (32,64)
    logits, loss = model(xb, yb)                           # forward：整段一次算完
    optimizer.zero_grad(set_to_none=True)
    loss.backward()                                        # 反向传播
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # 梯度裁剪，防梯度爆炸
    optimizer.step()                                       # 更新参数
```

**训练时的向量流**：

```
xb (32,64) ─► 嵌入+位置 (32,64,128) ─► Block×4 ─► ln_f ─► lm_head (32,64,65)
                                                                 │
yb (32,64) ──────────── cross_entropy ───────────────────────────┘
                          │
                        loss（标量）
                          │ backward
                          ▼
              每个参数的 .grad（Q/K/V、Wo、FFN、嵌入表、ln、lm_head）
                          │ AdamW + 梯度裁剪
                          ▼
                      参数更新
```

`estimate_loss`（329-341）：`model.eval()` 关 dropout → 对 train/val 各采 100 批 `get_batch`，走 `model(X, Y)` 的 `forward`，算平均 loss → `model.train()` 恢复。这一步是判断“有没有在学”的依据（train 降、val 也降 = 在学）。

训练结束 `torch.save(model.state_dict(), CKPT_PATH)`（355-356）保存权值。

---

## 9. 推理路径 A：朴素生成（63-94 + 265-274）

### 9.1 `generate`（265-274）

```python
@torch.no_grad()
def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -self.block_size:]        # 只保留最近 64 个（位置表上限）
        logits, _ = self(idx_cond)                  # 走 forward：(B,T,65)
        logits = logits[:, -1, :]                   # 只要最后位置 → (B,65)
        idx_next = sample_next_token(logits, temperature, top_k)  # (B,1)
        idx = torch.cat((idx, idx_next), dim=1)     # 接在末尾
    return idx
```

**为什么只要最后一个位置？** 生成是“用前 t 个预测第 t+1 个”。前面位置的 logits 预测的是它们各自的下一个字符，已经生成过了，只有最后一行回答“接下来是什么”。

**向量流（每步）**：

```
idx (1, L) → [forward] → logits (1, L, 65) → 取 [:, -1, :] → (1,65)
  → 温度 / top-k → softmax → multinomial → (1,1) 新 token id
  → cat 到 idx 末尾 → L+1 → 下一步
```

### 9.2 `sample_next_token`（63-94）

```python
if temperature == 0:
    return torch.argmax(logits, dim=-1, keepdim=True)   # 贪婪 → (B,1)
logits = logits / temperature                          # 调分布尖锐/平坦
if top_k is not None:
    k = min(top_k, logits.size(-1))                    # 不超过词表 65
    top_vals, _ = torch.topk(logits, k, dim=-1)        # (B,k)
    threshold = top_vals[:, [-1]]                      # 第 k 大 (B,1)
    logits = logits.masked_fill(logits < threshold, float("-inf"))
probs = F.softmax(logits, dim=-1)                      # (B,65) 行和为 1
return torch.multinomial(probs, num_samples=1)         # (B,1) 按概率抽
```

---

## 10. 推理路径 B：KV Cache（133-167、188-197、229-233、276-319）

同一套架构，但**被拆成两步**：

- **prefill**：第一次给整段提示词，`forward_cached(idx, None)` —— 和 `forward` 基本一样，但顺带返回每层的 K/V
- **decode**：之后每次只喂 **1 个**新 token，复用之前缓存的 K/V

### 10.1 `Head.forward_cached`（133-165）

```python
k = self.key(x); q = self.query(x); v = self.value(x)   # 只给新 token 算 → (B,T,32)

if past_kv is not None:
    past_k, past_v = past_kv
    past_len = past_k.shape[1]                  # 历史长度（拼接前取）
    k = torch.cat([past_k, k], dim=1)           # (B, past+T, 32)
    v = torch.cat([past_v, v], dim=1)
else:
    past_len = 0

L = k.shape[1]                                  # 总 key 数 = past_len + T
wei = q @ k.transpose(-2,-1) * (k.shape[-1] ** -0.5)   # (B,T,L)  T ≠ L 了

q_pos = torch.arange(past_len, past_len + T, device=x.device).unsqueeze(1)  # (T,1) 全局位置
k_pos = torch.arange(L, device=x.device).unsqueeze(0)                       # (1,L)
allow = k_pos <= q_pos                          # (T,L) 布尔：key ≤ query 才允许看
wei = wei.masked_fill(~allow, float("-inf"))
wei = F.softmax(wei, dim=-1)
wei = self.dropout(wei)
out = wei @ v                                   # (B,T,32)
return out, (k, v)                              # 返回完整 K/V 作为下一步缓存
```

**和 `forward` 的差别**：

| `forward` | `forward_cached` |
|---|---|
| q、k、v 都是 T 行，wei `(B,T,T)` | q 是 T 行，k/v 是 L 行（历史+新增），wei `(B,T,L)` |
| 固定 `tril[:T,:T]` 掩码 | 用 `q_pos/k_pos` 动态比较生成掩码 |
| 不返回缓存 | 返回拼接后的 `(k, v)` 存起来 |

关键点：**query 永远是新 token 的，key/value 是全部历史 + 新 token**。历史 token 的 K/V 不变，所以不用重算。

### 10.2 `MultiHeadAttention.forward_cached`（188-197）

```python
for i, h in enumerate(self.heads):
    past = None if past_kv is None else past_kv[i]   # 每头各自的缓存
    o, present = h.forward_cached(x, past)
    outs.append(o); presents.append(present)
out = torch.cat(outs, dim=-1)                        # (B,T,128)
return self.resid_dropout(self.proj(out)), presents  # presents: 4 个 (k,v)
```

### 10.3 `Block.forward_cached`（229-233）

```python
sa_out, present = self.sa.forward_cached(self.ln1(x), past_kv)
x = x + sa_out
x = x + self.ffwd(self.ln2(x))
return x, present
```

结构不变：LN → 多头注意力 → 残差 → LN → FFN → 残差。FFN 只对 T 个新 token 做。

### 10.4 `GPTLanguageModel.forward_cached`（276-303）

```python
past_len = past_kv[0][0][0].shape[1]   # block0 → head0 → k → 序列长度
if past_len + T > self.block_size: raise ValueError(...)

tok = self.token_embedding_table(idx)                        # (B,T,128)
pos_idx = torch.arange(past_len, past_len + T, device=...)   # 位置从历史长度开始！
pos = self.position_embedding_table(pos_idx)                 # (T,128)
x = self.dropout(tok + pos)

presents = []
for i, block in enumerate(self.blocks):
    past = None if past_kv is None else past_kv[i]
    x, present = block.forward_cached(x, past)
    presents.append(present)
x = self.ln_f(x)
logits = self.lm_head(x)                                     # (B,T,65)
return logits, presents                                      # 每层一个 present
```

`past_kv` 的嵌套结构：`[层0:[头0:(k,v), 头1:(k,v), ...], 层1:[...], ...]`。共 4 层 × 4 头 × 2 张表。

### 10.5 `generate_cached`（305-319）

```python
if idx.shape[1] + max_new_tokens > self.block_size: raise ValueError(...)
logits, past = self.forward_cached(idx, None)          # prefill：整段提示词，建 cache
out = idx
for step in range(max_new_tokens):
    idx_next = sample_next_token(logits[:, -1, :], temperature, top_k)
    out = torch.cat((out, idx_next), dim=1)
    if step != max_new_tokens - 1:
        logits, past = self.forward_cached(idx_next, past)  # decode：只喂 1 个新 token
return out
```

**向量流对比**：

```
朴素 generate（每步）：
  idx (1,L) ─► forward 全段 ─► logits (1,L,65) ─► 取最后一行

KV Cache（每步）：
  idx_next (1,1) ─► forward_cached(新 token, past) ─► logits (1,1,65)
                    内部：q 只算 1 个，k/v 拼历史 → L 个 key，掩码位置比较，返回新 cache
```

---

## 11. `main()` 后半段（358-394）

```python
model.eval()                                                     # 关 dropout
context = torch.zeros((1, 1), dtype=torch.long, device=device)   # 从字符 0（'\n'）开始
out = model.generate(context, 300, temperature=0.8, top_k=40)    # 采样生成
...
a = model.generate(context, 60, temperature=0)                   # 贪婪
b = model.generate_cached(context, 60, temperature=0)
print(torch.equal(a, b))                                         # 正确性验证
... 计时对比 朴素 vs KV Cache（B=1 和 B=32）
```

---

## 12. 架构 ↔ 代码 总对照表

| Transformer 架构组件 | 代码位置 | 关键形状 |
|---|---|---|
| 输入文本 → token id | `coding6.py:35-53` | `(1115394,)` |
| 训练样本对 `(x, y)` | `get_batch` 55-60 | `(32,64)` / `(32,64)` |
| Token Embedding | 240、252 | `(B,T) → (B,T,128)` |
| Positional Encoding（可学习） | 241、253 | `(T,) → (T,128)`，广播相加 |
| Q / K / V 投影 | `Head.__init__` 104-106 | `128 → 32`，`bias=False` |
| 缩放点积打分 `QKᵀ/√d_k` | `Head.forward` 120 | `(B,T,T)` |
| Causal Mask | 110、123 | `tril[:T,:T] == 0` → `-inf` |
| Softmax → alpha | 126 | `(B,T,T)` 每行和为 1 |
| alpha @ V | 130 | `(B,T,32)` |
| 多头拼接 + Wo | 176-180、185-186 | `(B,T,128)` |
| FFN（128→512→128, ReLU） | 203-208 | `(B,T,128)` |
| LayerNorm（Pre-LN） | 219/221/245 | 对最后一维 128 归一化 |
| 残差连接 | 225-226 | `x = x + sublayer(LN(x))` |
| Block × 4 | 242-244 | 形状不变 |
| Final LN | 245、256 | `(B,T,128)` |
| lm_head | 246、257 | `(B,T,128) → (B,T,65)` |
| 交叉熵 loss | 260-262 | 标量，2048 行平均 |
| 采样（温度/top-k） | 63-94 | `(B,65) → (B,1)` |
| KV Cache | 133-165、276-303 | 每层每头 `(B,L,32)` |

**和原论文经典 Transformer 的差异**（GPT 类 decoder-only）：

| 经典 Transformer（翻译模型笔记） | 本项目 GPT |
|---|---|
| Encoder + Decoder 两段 | 只有 Decoder（因果自注意力） |
| 交叉注意力 | 没有 |
| Post-LN | **Pre-LN** + 最终 LN |
| sin/cos 固定位置编码 | **可学习**位置 embedding |
| Q/K/V 带 bias | `bias=False` |
| 训练：shifted right `<bos>` | 连续文本切片 `x → y=x+1`（等价错位） |
| 推理：编码器算一次 K/V，解码器每步算 Q | 每个 token 自己既是 Q 也是 K/V 来源 |

---

## 13. 一句话总结

> **`coding6.py` 就是一张 Transformer 架构图的逐块实现：数据 → 词嵌入 + 位置编码 → 4 层 (LN → 多头因果注意力 → 残差 → LN → FFN → 残差) → final LN → lm_head → logits。训练时整段走 `forward` 算交叉熵反传；推理时 `generate` 每步取最后一行 logits 经温度/top-k 采样，`generate_cached` 用同样架构但只算新 token、复用每层每头的 K/V。**
