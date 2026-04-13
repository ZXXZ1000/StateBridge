# StateBridge 实施顺序

## 当前阶段：只落文档，不写实现

当前先完成：

1. 项目命名
2. 目录结构
3. 路径闭环
4. 训练任务定义

## 后续实现顺序

### Step 0：搬运资源

- 把 `Qwen3.5-4B` 复制到 `models/Qwen/Qwen3.5-4B`
- 把 `PersonaMem-v2` 数据复制到 `data/`

### Step 1：准备数据

- 重建 history trajectories
- 生成 update verification 样本

### Step 2：实现 state updater

- 定义 `state_t`
- 实现 `state_t + chunk_t -> state_{t+1}`

### Step 3：先只训 updater

- 先不接 executor
- 只验证 update 行为

### Step 4：实现 executor

- 输入 `state_t + query`
- 输出 answer

### Step 5：端到端评测

- retention
- update correctness
- noisy long-context robustness
