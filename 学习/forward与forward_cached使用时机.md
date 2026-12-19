# 什么时候用 `forward`，什么时候用 `forward_cached`？

> 对应代码：`项目/coding6.py`
> 一句话：`forward` = 一眼看完整段（训练、算 loss、朴素推理）；`forward_cached` = 一个字一个字接着往后写（推理逐 token 生成）。

---

## 一、两种函数对比

| | `forward` | `forward_cached` |
|---|---|---|
| 输入 | 整段 `x: (B, T, C)`，T 个 token 一起进 | 只有新 token，通常 T=1 |
| 内部 K/V | 现算现用，用完就丢 | 和历史 K/V 拼起来用，并返回留给下一步 |
| 掩码 | 固定 `tril` | 按位置动态比较 |
| 记忆 | 无，每次调用独立 | 有，`past_kv` 把上一次状态传进来 |
| 调用环境 | 训练循环、`estimate_loss`、朴素 `generate` | `generate_cached` 的循环里，`@torch.no_grad()` + `eval()` |

两者数学结果等价（贪婪模式下逐 token 一致）。

---

## 二、`forward` 用在哪些地方

### 1. 训练（最主要）

```python
xb, yb = get_batch("train")       # xb: (32, 64)
logits, loss = model(xb, yb)      # ← 走 forward
loss.backward()
optimizer.step()
```

为什么训练不能用 `forward_cached`：

- **训练是并行算所有位置的**。一个 64 长度的样本里有 64 个训练样本（位置 t 预测 t+1），一次 `forward` 全部算完、一起反传。缓存版只能 1 个 token 1 个 token 往前推，速度慢几十倍。
- **训练要保留所有中间激活来算梯度**；缓存版是推理用的（`@torch.no_grad()`），把之前结果当常量复用，训练时前面 token 的输出也需要梯度。
- **dropout 冲突**。训练时每层都会随机 dropout，同一个 token 两次前向结果不同，缓存到的 K/V 和现算的对不上。
- **训练时不存在"前缀已经生成过"**。训练数据是给定完整序列，所有位置同时可见（只是掩码挡住未来）。

### 2. 验证 / 算 loss（`estimate_loss`）

```python
X, Y = get_batch(split)
_, loss = model(X, Y)      # 走 forward
```

### 3. 朴素生成（对比基线）

```python
def generate(self, idx, ...):        # 用 forward
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -self.block_size:]
        logits, _ = self(idx_cond)   # 每次把整段重新过一遍
```

保留它是因为逻辑直观，也用来验证缓存版的正确性和速度。

### 4. 任何"一次给整段、不要后续"的任务

分类、打分、给一段文本算总 loss / 困惑度、一次性批处理。

---

## 三、`forward_cached` 用在哪些地方

### 1. 逐 token 自回归生成

```python
def generate_cached(self, idx, max_new_tokens, ...):
    logits, past = self.forward_cached(idx, None)    # 第一次：处理整个提示词，顺手建 cache
    out = idx
    for step in range(max_new_tokens):
        idx_next = sample_next_token(logits[:, -1, :], ...)
        out = torch.cat((out, idx_next), dim=1)
        if step != max_new_tokens - 1:
            logits, past = self.forward_cached(idx_next, past)   # 之后每步只喂 1 个新 token
    return out
```

满足这些条件才用：

| 条件 | 原因 |
|---|---|
| 推理中（`model.eval()`） | dropout 关闭，结果确定 |
| `@torch.no_grad()` | 不需要梯度，也不留计算图，省显存 |
| 一次一步、前缀逐步变长 | 缓存就是为"接龙"设计的 |
| 前后两次调用的大致前缀相同 | 缓存的 K/V 必须和当前上下文一致 |

### 2. 第一次调用 `forward_cached(idx, None)` 相当于 prefill

整段提示词并行算完，`allow` 退化成标准下三角（和 `tril` 等效），只是额外返回 `past`：

```
提示词整段 ──► forward_cached(past_kv=None) ──► 拿到 cache   （prefill）
之后每步  ──► forward_cached(1 个新 token, past)             （decode）
```

### 3. 缓存不能用的几种情况

| 情况 | 为什么不行 |
|---|---|
| 训练 | 需要全体位置并行 + 梯度 + dropout |
| 换了提示词/换了一批样本 | 缓存绑定"这段前缀"，换了就得扔掉重建 |
| 批里不同样本上下文长度不一 | 本实现缓存是规整的 `(B, L, hs)`，所有样本共享 L |
| 输出超过 `block_size` | 位置表只有 `block_size` 行，缓存继续变长会越界（朴素版靠 `idx[:, -block_size:]` 裁头） |
| 需要回溯 / beam search 回退 | 得恢复旧 cache，本实现没做 |

---

## 四、代码调用流程图（对应 `coding6.py`）

```
├─ 训练：main() 的 for it in range(max_iters)
│    └─ model(xb, yb) ──► GPTLanguageModel.forward
│                          ├─ Block.forward
│                          │   ├─ MultiHeadAttention.forward ──► Head.forward
│                          │   └─ FeedForward.forward
│                          └─ lm_head
│
├─ 评估：estimate_loss()
│    └─ model(X, Y) ──► forward（同上）
│
├─ 朴素生成：generate()           （对比基线）
│    └─ self(idx_cond) ──► forward
│
└─ 缓存生成：generate_cached()     （推理真正用的）
     └─ forward_cached(idx, None)   首次 prefill
        └─ forward_cached(idx_next, past)  每步 decode
             └─ GPTLanguageModel.forward_cached
                  └─ Block.forward_cached
                       └─ MultiHeadAttention.forward_cached ──► Head.forward_cached
```

---

## 五、判断口诀

1. "我在训练 / 算 loss / 要梯度吗？" → 是，用 `forward`。
2. "我在一步一步蹦新 token、上一步的 K/V 下一步还能用吗？" → 是，用 `forward_cached`（前提 `eval()` + `no_grad`）。
3. 其他情况（分类、整段打分、一次性批处理）→ 用 `forward`。
