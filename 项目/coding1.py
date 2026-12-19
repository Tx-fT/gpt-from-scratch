import sys
from pathlib import Path

import torch
import torch.nn as nn#模型层
from torch.nn import functional as F
#函数式接口

sys.stdout.reconfigure(encoding="utf-8")#系统.输出.重新配置，编码设置为utf-8
torch.manual_seed(1337)#随机种子设置为1337,使结果可复现
#1.超参数
device = 'cuda' if torch.cuda.is_available() else 'cpu'#如果cuda可用则使用cuda，否则使用cpu
block_size=8# 一次看多少个字符（上下文长度 T）
batch_size=32# 一次并行多少段文本（B）
n_embd=32# 词嵌入维度 d（现在没用，阶段3开始用）
max_iters=3000# 训练多少步
eval_interval=300# 每多少步评估一次
eval_iters=100# 每次评估取多少批求平均
learning_rate=1e-2# 学习率

#2.读数据建词表
# coding1.py 在 transformer/项目/ 下：parents[0]=项目，parents[1]=transformer
DATA_PATH=Path(__file__).resolve().parents[1]/"data"/"input.txt"
text=DATA_PATH.read_text(encoding="utf-8")
print(f"文本长度：{len(text)}")

chars=sorted(set(text))#把字符去重排序
vocab_size=len(chars)#字符种类数

stoi={ch:i for i,ch in enumerate(chars)}#字符到索引的映射
itos={i:ch for i,ch in enumerate(chars)}#索引到字符的映射
# enumerate()遍历可迭代对象时同时拿到索引和元素，不用手动维护计数器。
encode=lambda s:[stoi[c] for c in s]#是个函数，把字符串s编码成字符索引列表
decode=lambda l:"".join(itos[i] for i in l)#索引列表 -> 字符串，必须 join
#自检：如果这行不报错，说明词表映射没写错。这是你以后写任何 tokenizer 都该保留的习惯
assert decode(encode(text[:100]))==text[:100]
data=torch.tensor(encode(text),dtype=torch.long)
#1.把111万个Python int转成一个PyTorch张量，形状(1115394, )(一维元组要加，)
#2.dtype = torch.long（int64）是硬性要求：nn.Embedding的输入必须是long，因为它是"索引"
#3.内存约1115394 × 8字节 ≈ 8.9MB
n=int(0.9*len(text))
train_data=data[:n]#训练集
val_data=data[n:]#验证集

#3.get_batch：把长文本切成训练样本
def get_batch(split):
    d=train_data if split=='train' else val_data
    ix=torch.randint(len(d)-block_size,(batch_size,))
    #torch.randint(low, size)，返回 size 形状的随机整数张量(一维一数，一元元组加，)，范围 [0,low)——左闭右开，不含 low。
    x=torch.stack([d[i:i+block_size] for i in ix])
    y=torch.stack([d[i+1:i+block_size+1] for i in ix])#32*8维
    x,y=x.to(device),y.to(device)
    return x,y#即 y[t] = x[t+1]。这就是下一个 token 预测的训练对

#4.Bigram模型
class BigramLanguageModel(nn.Module):# 继承自nn.Module的类名(父类)#
    def __init__(self,vocab_size):
        super().__init__()#super() 指父类必须在这一层的最前面，父类的初始化会建好内部记账结构
        self.token_embedding_table=nn.Embedding(vocab_size,vocab_size)
        #1.nn.Embedding(行数, 列数)：建一个 (vocab_size, vocab_size)的权重矩阵，作用是查表——给个整数 id，返回矩阵的第 id 行。等价于"one-hot乘这个矩阵"，但不用真的做 50k 维乘法。
        #__setattr__ 是"所有属性赋值"的必经关口
        #改写：追加记入 _modules 清单:  {"token_embedding_table": <Embedding对象>}
        #：声明"我的内部有一个可训练的子模块"，而不是普通赋值。token向量

    def forward(self,idx,targets=None):#idx是x，targets是y
        logits=self.token_embedding_table(idx)# (B,T) → (B,T,C)每个token都产一个C维向量
        #就是**"独热 +线性层"这个操作的省事写法**：存一张 65×65 表，输入 id 3 就直接返回第 3行。数学上和笔记里"独热 65 维 × 权重矩阵"一模一样，只是省掉了 65 次没意义的乘0。它省下的是计算，不是原理。
        #65 个数代表0~64号的可能性分数
        loss=None
        if targets is not None:
            B,T,C=logits.shape
            logits=logits.view(B*T,C)#view语法见笔记
            targets=targets.view(B*T)
            loss=F.cross_entropy(logits,targets)
        return logits, loss
          # loss = F.cross_entropy(
          #     logits.view(-1, logits.size(-1)),   # (32,8,65) → (256,65)
          #     targets.view(-1)                     # (32,8)    → (256,)
          # )也可以这么写
#反向传播推导见笔记
    def generate(self,idx,max_new_tokens):#生成新token
        # logits是预测值，probs是概率值，idx_next是预测的下一个token，idx是所有token
        for _ in range(max_new_tokens):#max_new_tokens=300 就是"生成 300 个字"
            logits,_=self(idx)#self 是"当前这个模型对象"也就是 BigramLanguageModel 这个实例self(idx)  就是  model(idx)
            #def __call__(self, x):return x + self.n语法糖
            #self(idx) 是"把这个对象当函数调用"，括号触发__call__，最终落到forward(idx)
            #子类必须自己实现"。所以 forward 有两个候选：父类的占位版、你写的真身
            logits=logits[:,-1,:]#只取最后一个位置。因为只有最后一个位置是在"预测下一个字符"；前面的位置都在预测它们各自的下一个字符，与我们无关
            probs=F.softmax(logits,dim=-1)#dim=-1 表示在最后一个维度上归一化——每行 65个数各自除以自己的总和。形状不变，还是 (B, 65)，但每行加起来等于 1
            idx_next=torch.multinomial(probs,num_samples=1)#multinomial 按权重随机抽。每个样本给一行概率，num_samples=1 表示每行抽 1 个
            idx=torch.cat((idx,idx_next),dim=1)#在列上拼接
        return idx

#5.优化和评估：
def main():
    # 模型参数必须和数据在同一设备上：数据在GPU，模型也要搬到GPU
    model=BigramLanguageModel(vocab_size).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=learning_rate)#AdamW：优化器，负责按梯度更新参数,model.parameters()：模型所有可学习参数（这里就那张 65×65 表）
    print("参数量：",sum(p.numel() for p in model.parameters()))#numel() 数元素个数，输出 4225

    @torch.no_grad()#评估不需要梯度计算图，省内存也更快
    def estimate_loss():
        out={}
        model.eval()#model.eval() / model.train() —— 模式开关
        for split in ["train","val"]:
            losses=torch.zeros(eval_iters)# 预分配 100 个 0 的容器，形状 (100,)
            for k in range(eval_iters):
                x,y=get_batch(split)#(32,8) 输入，(32,8) 下一个字的答案
                _,loss=model(x,y)# 传了 targets → forward 内部算 cross_entropy
                losses[k]=loss.item()# 第 k 格写入
            out[split]=losses.mean().item()
        model.train()#model.eval() / model.train() —— 模式开关
        return out
        #train 降、val 也降 → 真在学
        #train 降、val 不降甚至上升 → 过拟合：模型在背训练集，没学到通用规律
#6. 训练循环
    for it in range(max_iters):
        if it % eval_interval==0:
            l=estimate_loss()
            print(f"step {it:4d} | train {l['train']:.4f} | val {l['val']:.4f}")
        xb, yb = get_batch("train")
        logits, loss = model(xb, yb)          # 前向
        optimizer.zero_grad(set_to_none=True)  # 清梯度清空上一步的梯度把梯度置为 None 而不是 0
        loss.backward()                        # 反向传播，算出每个参数的梯度
        optimizer.step()                       # 按梯度更新参数

# ---------------- 生成一段看看 ----------------
    context = torch.zeros((1, 1), dtype=torch.long, device=device)   # 从一个字符开始（也要和设备一致）
    #这是"整段生成"的起点——一个只有 1 个字的小输入
    out = model.generate(context, max_new_tokens=300)
    print("---- 生成结果（Bigram，还没注意力）----")
    print(decode(out[0].tolist()))#tolist())[id, id, ...]  转成 Python 列表

if __name__ == "__main__":
    main()















