# StateBridge 架构说明

## 一句话定义

StateBridge 是一种有状态的双模型记忆系统架构：

- `Updater` 负责更新状态
- `Executor` 负责使用状态
- 二者之间通过固定长度 `state_t` 连接

## 核心对象

### `state_t`

`state_t` 是固定长度的 memory tokens。

建议形式：

- token 数量：`K = 8` 或 `16`
- 每个 token 维度：等于 `Qwen3.5-4B` 的 hidden size

所以：

`state_t ∈ R^{K × d_model}`

它不是：

- KV cache
- 文本摘要
- 普通 embedding 平均池化

它是系统中唯一跨时间传递的显式状态。

## 双模型分工

### 1. Updater

输入：

- 上一时刻状态 `state_t`
- 当前输入块 `chunk_t`

输出：

- 新状态 `state_{t+1}`

职责：

- 保留仍然有效的事实
- 覆盖失效的旧事实
- 忽略无关噪声

### 2. Executor

输入：

- 当前状态 `state_t`
- 用户 query

输出：

- 最终答案

职责：

- 消费当前状态
- 不负责状态更新

## 状态循环

系统运行时的主循环是：

```text
state_t + chunk_t -> Updater -> state_{t+1}
state_t + query   -> Executor -> answer
```

这意味着：

- 历史不会无限累积
- 每个 chunk 用完就丢
- 只保留固定长度状态

## 为什么不继续走 Mamba

前一条线的问题已经确认：

1. 现成 Mamba checkpoint 有一定历史信号
2. 但 update / forget 方向不正确
3. 抽出来的 state 也不够稳定可控

所以 StateBridge 的判断是：

- 先选一个语义空间更稳定、更容易训练 update 行为的 backbone
- 用显式 state 设计来实现有状态系统

## 这是不是新基础架构

不是。

StateBridge 不是新的底层神经网络架构，而是：

**一种新的有状态记忆系统架构**

它的创新点在于：

- 显式 state
- updater / executor 解耦
- 固定状态递归更新
- 可训练的 memory update 行为
