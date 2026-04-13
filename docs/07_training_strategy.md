# StateBridge 训练策略

## 一、总原则

StateBridge 的训练不采用“一上来双模型端到端联合训练”的方案。

主线训练顺序固定为：

1. 先训练 `Updater`
2. 再冻结 `Updater`，训练 `Executor`
3. 最后如有必要，再做小规模联合微调

原因：

- 显存更可控
- 问题定位更清楚
- 可以先确认 `state_t -> state_{t+1}` 是否真的学会

## 二、核心问题：Updater 输出的状态怎么监督

这里必须明确：

**不采用“先端到端训语言模型输出，再拆掉 LM head 去取前 K 个 hidden”作为主方案。**

这个方案的问题是：

1. 训练目标会被语言生成牵着走
2. `state_t` 会被迫兼顾太多语言表面形式
3. 最后得到的 hidden 不一定是稳定的 memory state
4. 很难判断学到的是“状态更新”还是“语言补全”

所以 StateBridge 的主线方案是：

**直接把 `state_{t+1}` 当作显式潜变量对象训练。**

也就是：

- 输入：`state_t + chunk_t`
- 输出：`state_{t+1}`
- 监督：直接作用在 `state_{t+1}` 的可读性、可更新性、可回答性上

## 三、Updater 的状态生成方式

### 输入侧

输入由三部分组成：

1. `state_t`
2. `chunk_t`
3. `state_out_slots`

其中：

- `state_t` 是上一轮固定长度 memory tokens
- `chunk_t` 是当前新输入块
- `state_out_slots` 是一组固定的可学习输出槽位，用来承接本轮更新后的状态

### 输出侧

一次 forward 后：

- 读取 `state_out_slots` 对应位置的 hidden
- 经过 `state_out_projector`
- 得到新的 `state_{t+1}`

所以：

`state_{t+1}` 不是从 LM head 解码出来的文本，  
而是从专门预留的输出槽位 hidden 中直接读出的连续状态。

## 四、对 `state_{t+1}` 的监督方式

Updater 的监督分三层。

### Loss A：最终回答监督

对一条完整 trajectory 跑到最终 `state_T` 后：

- 把 `state_T` 交给一个小型任务头
- 或交给冻结的轻量 reader
- 去回答当前样本的 `gold_answer`

这个 loss 的作用是：

- 保证状态最终可用于回答问题

注意：

这里优先用小型任务头做监督，  
而不是让 Updater 自己走完整自然语言生成。

### Loss B：更新验证监督

对 `updated=true` 样本：

- 取 `state_before_update`
- 取 `state_after_update`

然后构造显式验证任务：

- 更新前：旧事实应成立
- 更新后：旧事实应失效

例如：

- `Should the assistant still assume X?`
- 标签为 `Yes / No`

这个 loss 的作用是：

- 直接训练“忘掉旧事实”

### Loss C：答案翻转监督

再构造一组强对比任务：

- 一个答案依赖旧事实
- 一个答案依赖当前事实

要求：

- `state_before_update` 选旧答案
- `state_after_update` 选当前答案

这个 loss 的作用是：

- 让 update 真正影响后续回答，而不是只在内部模糊变化

## 五、trajectory rollout 与 chunk 策略

Updater 训练时，history 不能再只截取最前面一段前缀。

StateBridge 当前策略改为：

1. 对整条 history 完整 tokenize
2. 按固定 `history_chunk_count` 做等分切块
3. 从头到尾完整覆盖所有内容
4. 逐 chunk 执行：
   `state_t + chunk_t -> state_{t+1}`

这样做的目的不是让每一步都回答最终问题，而是：

- 让状态真的经历整条历史的更新过程
- 避免把 update 事件和后段关键信息直接截掉

注意：

- 最终 QA 监督仍然只作用在 `state_T`
- 只要中间没有 detach，最终 loss 会自动反传到所有更新步骤
- 但后续仍应补充 update 前后关键 checkpoint 的辅助监督，以解决 credit assignment 偏弱的问题

## 六、训练日志与指标拆分

Updater 训练不能只看一个总 `loss / acc`。

至少要拆成：

1. `qa_current`
2. `update_verification_prev`
3. `update_verification_current`

训练与验证都分别记录：

- `loss`
- `acc`
- `count`

并额外计算：

- `update_gap = update_current_acc - update_prev_acc`

这样才能区分：

- 是 QA 在提升
- 还是 update 真的学会了
- 还是已经开始过拟合

同时，训练采样按 `history group` 进行，不能只看原始 task 比例。
因此 StateBridge 的 group 采样应显式控制 `current group` 与 `prev group` 的比例，避免 `prev` 因 group 数过多而天然主导优化。

## 七、是否完全不用 LM head

不是。

LM head 可以有两个用途：

### 1. 诊断用途

训练中或训练后，可以把某个状态送入轻量提示模板，  
检查模型是否能从状态恢复出合理语义。

这属于分析工具，不是主监督路径。

### 2. 后期 executor 训练用途

真正的自然语言回答由 `Executor` 阶段承担。  
那时才需要更强的语言输出监督。

## 八、为什么不推荐“先用 LM head 训，再拆 hidden”

这个问题必须写死。

不推荐的原因有 4 个：

1. 语言输出目标太宽，容易掩盖状态更新问题
2. 模型会优先学会“说得像”，而不是“state 更新正确”
3. hidden 是否适合作为 state 没有被直接约束
4. 最后拆出来的前 K hidden 往往不是一个稳定接口

所以 StateBridge 的设计不是：

- 先训练完整生成器
- 再把中间 hidden 勉强拿出来当 state

而是：

- 一开始就把 state 定义成系统中的显式对象
- 明确为它设计输入槽位、输出槽位和监督任务

## 九、训练参数策略

### Updater

推荐训练部分：

1. `state_init`
2. `state_in_projector`
3. `state_out_projector`
4. Updater 主体上的 LoRA

不建议第一版就做全参微调。

### Executor

推荐顺序：

1. 先冻结 Executor 主体
2. 只训练 `state_reader / state_to_prefix` 小模块
3. 如果读取不够，再加少量 LoRA

## 十、最终结论

StateBridge 对 Updater 的训练策略是：

**直接训练显式状态转移，而不是先训练完整语言输出，再从 hidden 中事后拆 state。**

一句话表达：

`state_t + chunk_t -> state_{t+1}` 本身就是训练目标的一部分，  
不是语言模型训练完成后的副产物。
