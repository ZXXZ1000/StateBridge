# StateBridge 状态接口

## 一、状态对象

StateBridge 中的 `state_t` 是一组固定长度的连续 memory tokens。

当前第一版定义为：

- 形状：`[state_token_count, hidden_size]`
- 默认来源：`Updater` 输出槽位 hidden 经过状态投影得到
- 当前 smoke 设定：
  - `state_token_count = 8`
  - `hidden_size = Qwen3.5-4B hidden size`

它不是：

- KV cache
- 自然语言 summary
- 事后从 LM 输出 hidden 中随意截取的前 K 个 token

## 二、Updater 输入接口

Updater 每一步接收三部分：

1. `state_t`
2. `chunk_t`
3. `state_out_slots`

拼接逻辑是：

`[state_t] + [chunk_t embeddings] + [state_out_slots]`

然后 forward 一次，从 `state_out_slots` 对应的 hidden 读取本轮更新结果。

## 三、Updater 输出接口

从 `state_out_slots` hidden 经过：

- `state_out_norm`
- `state_delta`
- `state_gate`

得到新的 `state_{t+1}`。

所以状态更新不是“覆盖式替换”，而是：

`state_t + gated_delta -> state_{t+1}`

## 四、Executor 输入接口

Executor 不直接吃原始 history。

Executor 的输入是：

1. `state_t`
2. `query`
3. `candidate answers`

其中 `state_t` 先经过 `StateReaderBridge`，映射为一组 executor prefix tokens，再和 query prompt 拼接。

## 五、为什么要分 Updater / Executor

这样分离后：

- `Updater` 只负责记忆更新
- `Executor` 只负责读取当前状态并回答

好处：

1. 训练目标更清晰
2. 显存可控
3. 状态接口可单独诊断
4. 后续可以替换 executor，而不必重训 updater

## 六、当前第一版 bridge 形态

当前 `Executor` 侧的 `StateReaderBridge` 不是大扁平线性层，而是轻量状态重采样器：

1. 对 state tokens 做 `LayerNorm`
2. 用一组可学习 `prefix_queries` 对 state tokens 做注意力池化
3. 对池化后的 prefix tokens 做 token-wise MLP

这样可以把 bridge 参数量控制在可接受范围，而不是使用 4 亿级的扁平投影。

## 七、当前约束

第一版接口约束如下：

- 状态长度固定
- 单步更新只保留 `state_t`
- 不保留旧 chunk 的 KV
- 不依赖外部仓库路径

这保证 StateBridge 的运行闭环始终在本仓内。
