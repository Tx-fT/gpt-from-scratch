# 手搓 GPT：从零实现一个字符级 Transformer 语言模型

> 不依赖任何预训练模型和现成组件，只用 PyTorch 的基础算子，从 Bigram 开始一步一步手写一个 Decoder-only GPT，并在 Tiny Shakespeare 上训练到能生成莎士比亚风格的文本。

这个项目记录了我从零理解并实现 Transformer 的全过程：**6 个递进版本**（对应学习路线 8 个阶段中的第 1~7 阶段）的代码、配套的中文学习笔记，以及每一版的参数量和验证集 loss 对比。

---

## 效果示例

训练完成后，用 `temperature=0.8, top_k=40` 从空上下文生成 300 个字符：

```text
I knees a man poor unprayers state; death,
As that damne me sentlement to use;
Four was I must do thou Romeo cannot come in the heirs preserve
When her not marry wish him eyes wear for shall be you.

KING HENRY VI:
If thy hate content, it the be these of their traitor,
Will so like in the recoldh's
```

模型是字符级的、只有 81 万参数，拼写和语法还不完美，但已经学会了人名、对话格式、换行和莎士比亚式的用词。

---

## 项目亮点

- **纯手写**：多头注意力、因果掩码、残差连接、Pre-LayerNorm、FeedForward、Dropout、梯度裁剪、采样策略、KV Cache，全部是自己实现，没有用 `nn.MultiheadAttention`、`nn.Transformer` 等高层模块。
- **循序渐进**：每个版本一个文件，改动能直接横向对比；参数量和 loss 一路对比（见下表与训练曲线）。
- **推理优化**：实现了完整的 KV Cache（每层每头缓存 K/V + 动态位置掩码 + prefill/decode），并用贪婪模式验证与朴素生成逐 token 完全一致。
- **中文笔记**：把注意力、掩码、反向传播（带手算实数例子）都写成了文档。

---

## 各阶段进度

| 文件 | 阶段内容 | 参数量 | val loss |
|---|---|---|---|
| [项目/coding1.py](项目/coding1.py) | 读数据 + 字符词表 + Bigram 基线 | 4,225 | 2.473 |
| [项目/coding2.py](项目/coding2.py) | 单头因果自注意力（Q/K/V + `tril` 掩码 + 可学习位置编码） | 7,553 | 2.433 |
| [项目/coding3.py](项目/coding3.py) | 多头注意力 + 输出投影 `Wo` | 8,609 | 2.287 |
| [项目/coding4.py](项目/coding4.py) | Transformer Block：FFN + 残差 + Pre-LN + final LN | 42,369 | 2.118 |
| [项目/coding5.py](项目/coding5.py) | 放大模型（`n_embd=128, n_layer=4, block_size=64`）+ Dropout + 梯度裁剪 | 816,705 | 1.671 |
| [项目/coding6.py](项目/coding6.py) | 温度采样 + top-k + KV Cache（`forward_cached` / `generate_cached`） | 816,705 | 1.671 |

最终模型配置：

```text
vocab_size = 65      # 字符级词表
block_size = 64      # 上下文长度
n_embd     = 128     # 词向量维度
n_head     = 4       # 4 头，每头 32 维
n_layer    = 4       # 4 层 Transformer Block
dropout    = 0.1
参数量      = 816,705
```

![Tiny Shakespeare 训练曲线](assets/loss_curve.svg)

> 每 500 步在验证集上评估一次（100 个 batch 平均）：step 0 val 4.335 → step 3500 val **1.671**。train 与 val 差距一直不大，没有明显过拟合。

---

## 快速开始

需要 Python 3.10+ 和 PyTorch 2.x（CPU 或 GPU 都可以，GPU 训练更快）。

```bash
pip install -r requirements.txt

# 训练 + 生成 + KV Cache 验证（约几千步，GPU 几分钟）
python 项目/coding6.py
```

运行成功后会在 `项目/gpt_model.pt` 保存训练好的权重（已被 `.gitignore` 忽略，不入库）。

想从零看每一步的演进，也可以依次运行 `项目/coding1.py` ~ `coding6.py`。所有脚本都用 `__file__` 定位数据文件，**从仓库根目录运行即可**，不依赖当前工作目录。

---

## 项目结构

```text
.
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── data/
│   └── input.txt                       # Tiny Shakespeare，1,115,394 字符，65 个字符
├── assets/
│   └── loss_curve.svg                  # 训练/验证 loss 曲线
├── 项目/
│   ├── coding1.py ~ coding6.py         # 6 个递进版本（阶段 1~7）的完整代码
│   ├── 手搓GPT路线.md                   # 8 阶段学习路线与验收标准
│   └── 笔记.ipynb
└── 学习/
    ├── 笔记.py                          # Transformer 概念笔记（注意力/掩码/残差/LN/训练推理等）
    ├── 反向传播与QKV实数例子.md           # lm_head、QKV、softmax 手算反向传播全过程
    ├── 因果掩码与注意力语法.md            # register_buffer / tril / 注意力三行代码逐语法解释
    ├── forward与forward_cached使用时机.md # 训练用 forward、推理用 KV Cache 的判断
    ├── coding6架构逐层对照.md             # 按 Transformer 架构逐层对照 coding6.py 代码与张量形状
    ├── Pre-LN与Post-LN.md                # 残差梯度通道、两种 LN 位置对比、为什么需要 ln_f
    └── *.jpg                            # 架构/训练/推理示意图
```

---

## 核心实现一览（`项目/coding6.py`）

### 1. 因果自注意力（`Head`）

```python
k = self.key(x); q = self.query(x); v = self.value(x)
wei = q @ k.transpose(-2, -1) * (k.shape[-1] ** -0.5)   # QKᵀ / √d_k
wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
wei = F.softmax(wei, dim=-1)
out = wei @ v                                           # alpha @ V
```

### 2. Transformer Block（Pre-LN）

```python
x = x + self.sa(self.ln1(x))       # 残差 + 多头注意力
x = x + self.ffwd(self.ln2(x))     # 残差 + FFN（n_embd → 4·n_embd → n_embd）
```

### 3. 采样：温度 + top-k

```python
logits = logits / temperature       # <1 更保守，>1 更随机
# top-k：只保留前 k 大的 logits，其余置 -inf
probs = F.softmax(logits, dim=-1)
return torch.multinomial(probs, num_samples=1)
```

### 4. KV Cache

逐 token 生成时，旧 token 的 K/V 只依赖前缀、不会改变，所以缓存起来复用：

- `Head.forward_cached`：只给新 token 算 Q/K/V，和历史 K/V 拼接；用 `k_pos <= q_pos` 动态生成因果掩码；
- `GPTLanguageModel.forward_cached`：位置编码从 `past_len` 开始，逐层收集每层的 K/V 作为下一步缓存；
- `generate_cached`：首次整段 prefill 建立 cache，之后每步只喂 1 个新 token；
- 贪婪模式下与朴素 `generate` 的输出逐 token 完全一致（`torch.equal` 验证为 `True`）。

**实测**（贪婪生成 60 个 token，结果为 朴素 → KV Cache）：

| 设备 | B=1 | B=32 |
|---|---|---|
| CPU（16 线程，torch 2.15+cpu） | 0.11s → 0.12s（≈0.9x） | 0.36s → 0.17s（**≈2.1x**） |
| GPU（RTX 5060 8GB，torch 2.11+cu128） | 0.28s → 0.31s（≈0.9x） | 0.30s → 0.33s（≈0.9x） |

> 怎么理解这组"不全是加速"的数字：这是 81 万参数的小模型 + ≤64 的短序列 + Python 逐步循环，B=1 时每步的张量拼接和调度开销盖过了省下的计算；批量上来（CPU B=32）收益才显现。KV Cache 的理论收益随序列长度增长（每步注意力从 O(T²) 降到 O(T)），真实大模型推理引擎（如 vLLM 的 PagedAttention）正是围绕它做显存管理——**这里省的是计算，代价是显存**。

---

## 学习笔记

- [反向传播与QKV实数例子.md](学习/反向传播与QKV实数例子.md)：从 token 到参数更新一步的手算全过程，一次更新让目标词概率 5.2% → 21.4%，loss 2.97 → 1.54
- [因果掩码与注意力语法.md](学习/因果掩码与注意力语法.md)：`register_buffer`、`torch.tril` 和注意力三行代码的逐语法解释
- [forward与forward_cached使用时机.md](学习/forward与forward_cached使用时机.md)：训练与推理分别走哪条前向路径
- [coding6架构逐层对照.md](学习/coding6架构逐层对照.md)：按 Transformer 架构把 `coding6.py` 从头到尾捋一遍——每块代码对应架构哪个组件、训练/推理向量流向和形状变化、与经典 Encoder-Decoder 的差异对照
- [Pre-LN与Post-LN.md](学习/Pre-LN与Post-LN.md)：两种 LayerNorm 位置的写法区别、残差恒等梯度通道、为什么 Pre-LN 需要 `ln_f`
- [手搓GPT路线.md](项目/手搓GPT路线.md)：8 阶段路线图、验收标准，以及和经典 Encoder-Decoder 笔记的差异对照

---

## 说明

- 数据集 `data/input.txt` 为 Tiny Shakespeare（1,115,394 字符，65 个字符的字符级词表），来自 [karpathy/ng-video-lecture](https://github.com/karpathy/ng-video-lecture)。
- 项目思路受 Andrej Karpathy 的 *ng-video-lecture / nanoGPT* 启发，代码全部重写并加上了中文注释和自己的学习笔记。
- 目前 KV Cache 实现为教学简化版：总长度不能超过 `block_size`（64），没有做滑窗或 RoPE 外推；实测加速比见上文 KV Cache 一节（小模型短序列下 B=1 无明显收益，CPU 批量 B=32 约 2.1x）。

---

## License

[MIT](LICENSE)
