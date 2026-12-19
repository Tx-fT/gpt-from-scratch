# 手搓 GPT 路线（基于 karpathy/ng-video-lecture）

> 目标：不看/少看参考代码，自己从零写出一个 decoder-only GPT，
> 在 tiny shakespeare 上训练到能生成"莎士比亚风格"的文本。
> 数据集：`data/input.txt`（约 1.1MB，约 111 万字符，字符级词表 65 个）

---

## 0. 准备（已完成）

- `data/input.txt`：**1,115,394 字符，字符级词表 65 个**（tiny shakespeare）✅
- `reference/ng-video-lecture/`：`gpt.py`、`more.py`、`README.md` ✅
- 环境：Python 3.10+ + PyTorch 2.x（GPU 可选，CPU 也能跑完）
  - 运行方式：`python 项目/coding6.py`

> 记录：GitHub 直连不通时，`gh-proxy.com` 镜像可用：
> `https://gh-proxy.com/https://raw.githubusercontent.com/karpathy/ng-video-lecture/master/input.txt`

> 参考代码只在你卡住时看。每阶段代码在 `项目/coding1.py` ~ `coding6.py`，不要直接改参考代码。

---

## 阶段 1：读数据 + 字符级词表

- 读 `data/input.txt`
- 统计所有字符，建 `stoi` / `itos`（词表大小约 65）
- `encode(s)` / `decode(ids)`
- 按 90% / 10% 切 train / val

**验收**：随便取一段，`decode(encode(s)) == s`。

---

## 阶段 2：Bigram 基线（先把训练循环跑通）

```
TokenEmbedding(v, d) → Linear(d, v)
输入 x: B×T 的字符 id
输出 logits: B×T×v
```

- 取 `block_size=8` 的随机片段
- `x = data[i:i+T]`，`y = data[i+1:i+1+T]`（每位置预测下一个字符）
- loss = 交叉熵（logits 展平后和 y 算）

**验收**：训练几百步后 loss 从 4.17（随机）降到 **~2.4**，能生成乱码但像字母的文本。

这一步的意义：**先确认 forward → loss → backward → optimizer.step() 这条链是通的**。

---

## 阶段 3：单头自注意力（核心，对照笔记）

```
q = x @ Wq      (B,T,dh)
k = x @ Wk
v = x @ Wv
scores = q @ k.transpose(-2,-1) / sqrt(dh)     (B,T,T)
scores 上三角置 -inf（因果掩码）
alpha = softmax(scores, dim=-1)                (B,T,T)
out = alpha @ v                                (B,T,dh)
```

**必须自检（我到时候帮你 review）**：
- `scores` 形状是 B×T×T
- `alpha` 每行和为 1
- `alpha[0, 0, 1] == 0`（位置 0 看不到位置 1）
- 对照笔记里 `alpha = softmax(QK^T/√dk)`、`b = alpha@V` 完全一致

一句话检验：**位置 t 只能看到 ≤ t 的信息**。

---

## 阶段 4：多头注意力

- 8 个头（或先用 4 个），每头 `dh = d / n_head`
- reshape / transpose：`B,T,d → B,T,nh,dh → B,nh,T,dh`
- 各头独立做注意力 → 拼回 `B,T,d` → `Wo`
- 注意：因果掩码在 reshape 后广播要对齐

**验收**：输出形状回到 B×T×d；和单头版相比 loss 更低或至少不差。

---

## 阶段 5：Block（通信 + 计算）

```
x = x + MultiHeadAttention(LayerNorm(x))    # Pre-LN
x = x + FeedForward(LayerNorm(x))           # 512→4d→512, ReLU
```

- `FeedForward`: `Linear(d, 4d) → ReLU → Linear(4d, d)`
- 每个子层外面套残差
- 最后（整个模型输出前）加一个 `final LayerNorm`

**验收**：块能堆叠、形状不变；单块训练 loss 明显低于 bigram。

---

## 阶段 6：拼完整模型 + 训练

```python
class GPT(nn.Module):
    # token_embedding + position_embedding
    # N 层 Block
    # final LN
    # lm_head: Linear(d, v)
```

建议配置（先小后大）：

| 参数 | 第一版 | 加大版 |
|---|---|---|
| n_layer | 4 | 6 |
| n_head | 4 | 6 |
| d_model | 128 | 384 |
| block_size | 128 | 256 |

训练：AdamW，lr≈3e-4，每 300 步在 val 上估一次 loss。

**验收**：val loss 降到 **1.5 左右**（nanoGPT shakespeare_char 约 1.47）。

---

## 阶段 7：生成文本

- 从空上下文/换行开始
- 每次取最后一个位置的 logits → softmax → 按温度采样一个字符
- 把新字符接到上下文后面，循环 500 步

**验收**：输出里有类似人名、对话、换行和莎士比亚式拼写。

---

## 阶段 8：可选进阶

- 加 KV Cache，对比推理速度（已在 `coding6.py` 实现）
- 把 sinusoidal 位置编码换成可学习 embedding，对比
- 改成 encoder-decoder 小翻译模型（用你笔记里的交叉注意力）

---

## 和你笔记的对应/差异表

| 笔记（encoder-decoder 翻译） | 本项目（GPT） |
|---|---|
| 编码器 Z + 交叉注意力 | **没有**（decoder-only，只有自注意力） |
| sin/cos 位置编码（不可学习） | **可学习** position embedding |
| shifted right + `<bos>` / `<eos>` | 连续文本切片，第 t 位预测第 t+1 位（等价错位） |
| Post-LN（原论文） | **Pre-LN** + final LN |
| 因果掩码 | **同样有**（本质不变） |
| 输出 m×v 概率 + 每位置交叉熵 | **完全一样** |

---

## 我的建议节奏

1. 今天：阶段 0~2（数据 + bigram 跑通，看到 loss 2.4）
2. 明天：阶段 3（单头注意力 + 掩码自检，这是最重要的一步）
3. 之后：多头 → Block → 训练 → 生成

每完成一个阶段，把代码发我，我帮你查形状、掩码、梯度问题。
