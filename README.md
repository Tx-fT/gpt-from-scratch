# 手搓 GPT：从零实现一个字符级 Transformer 语言模型

> 不依赖任何预训练模型和现成组件，只用 PyTorch 的基础算子，从 Bigram 开始一步一步手写一个 Decoder-only GPT，并在 Tiny Shakespeare 上训练到能生成莎士比亚风格的文本。

这个项目记录了我从零理解并实现 Transformer 的全过程：**7 个递进阶段**的代码、配套的中文学习笔记，以及每一阶段的参数量和验证集 loss 对比。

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
- **循序渐进**：每个阶段一个文件，改动能直接横向对比；参数量和 loss 一路可视化。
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
├── 项目/
│   ├── coding1.py ~ coding6.py         # 7 个阶段的完整代码
│   ├── 手搓GPT路线.md                   # 8 阶段学习路线与验收标准
│   ├── 笔记.ipynb
│   └── 备份.ipynb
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
- 目前 KV Cache 实现为教学简化版：总长度不能超过 `block_size`（64），没有做滑窗或 RoPE 外推；GPU 上因模型小、序列短、kernel 启动开销大，实际加速不如长上下文大模型明显，CPU 批量较大时可见约 1.5x 加速。

---

## License

[MIT](LICENSE)
