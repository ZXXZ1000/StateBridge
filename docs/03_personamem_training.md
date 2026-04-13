# StateBridge 基于 PersonaMem-v2 的训练方案

## 目标

用 `PersonaMem-v2` 训练 `Updater` 学会：

1. 长期保留有效事实
2. 在更新事件发生后覆盖旧事实
3. 在噪声环境下维持当前有效状态

## 关键原则

不要把数据直接当成普通 QA 样本逐条训练。

正确的训练单位是：

**一条 history trajectory + 多个监督点**

## 一、从 PersonaMem 原始数据得到什么

目前我们已经有：

- `train_qa.jsonl`
- `val_qa.jsonl`
- `train_prev_histories.jsonl`
- `val_prev_histories.jsonl`

这些文件里已经包含：

- `history_id`
- `prev_history_id`
- `query`
- `gold_answer`
- `candidate_answers`
- `updated`
- `prev_pref`
- `preference`
- `related_conversation_snippet`
- `distance_bucket`

这些字段足够支撑：

- 普通 long-context QA
- update / forget 样本构造

## 二、训练样本应该如何重构

### 1. Trajectory 样本

对每个 `history_id`：

- 读取完整 `chat_history_32k`
- 切成顺序 chunks

得到：

```text
history_id -> [chunk_1, chunk_2, ..., chunk_T]
```

这构成 updater 的主训练轨迹。

### 2. Update 监督样本

对 `updated=true` 样本：

- 定位 update / forget 事件所在位置
- 构造：
  - `state_before_update`
  - `state_after_update`

这样就可以训练：

- 更新前是否仍应使用旧事实
- 更新后是否应停止使用旧事实

## 三、状态如何递归生成

### 初始化

`state_0` 为一组固定数量的可学习 memory tokens。

### 每一轮更新

对 trajectory 中的每个 chunk：

```text
state_t + chunk_t -> Updater -> state_{t+1}
```

具体做法：

1. 把 `state_t` 放在输入前缀
2. 拼接 `chunk_t`
3. 再加一组固定 output state slots
4. forward 一次
5. 从 output state slots 取 hidden
6. 经过 projector 得到 `state_{t+1}`

## 四、训练目标

### Loss A：最终 QA loss

对完整 history 跑到最终状态 `state_T`：

- 输入 `state_T + query + candidates`
- 要求选中 `gold_answer`

作用：

- 约束状态最终可用于回答问题

### Loss B：update verification loss

只对 `updated=true` 样本构造显式 update 判断任务。

建议问题形式：

- “现在还应不应该继续假设 X？”
- 选项：`Yes / No`

其中 `X` 来自 `prev_pref`。

监督：

- `state_before_update` 应偏向 `Yes`
- `state_after_update` 应偏向 `No`

作用：

- 显式训练“忘掉旧事实”

### Loss C：answer flip loss

再构造一组更强的翻转任务：

- 一个候选答案依赖旧事实
- 一个候选答案依赖更新后状态

监督：

- `state_before_update` 选旧答案
- `state_after_update` 选当前答案

作用：

- 训练 update 行为真正影响后续回答

## 五、训练阶段建议

### Stage A：先训 updater 的 update 行为

只用：

- `updated=true`
- verification / flip losses

目标：

- 先把 `after > before` 的方向训正

### Stage B：再混入普通 PersonaMem QA

加入普通 long-context QA 监督。

目标：

- 既会更新
- 也不会丢掉长期保留能力

## 六、当前最重要的判断标准

在进入 executor 训练前，必须先看到：

1. `state_after_update` 优于 `state_before_update`
2. `state_after_update` 优于 `zero`
3. update 行为在显式验证题上成立

如果这三点不成立，就不能进入后面的 executor / adapter 阶段。
