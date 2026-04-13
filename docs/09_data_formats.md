# StateBridge 数据格式

## 一、原始数据

原始 PersonaMem-v2 迁入：

- `data/personamem_v2_raw/`

这是外部原始资源的本地副本，不参与训练脚本直接读取的主逻辑。

## 二、标准化 QA

路径：

- `data/standardized/train_qa.jsonl`
- `data/standardized/val_qa.jsonl`

每条样本至少包含：

- `qa_id`
- `history_id`
- `query`
- `candidate_answers`
- `gold_index`
- `updated`
- `preference`
- `prev_pref`

用途：

- 最终回答监督
- executor 训练与评测

## 三、history 级数据

路径：

- `data/standardized/train_histories.jsonl`
- `data/standardized/val_histories.jsonl`
- `data/standardized/train_prev_histories.jsonl`
- `data/standardized/val_prev_histories.jsonl`

每条样本至少包含：

- `history_id`
- `history_text`
- `updated`
- `persona_id`

用途：

- 历史抽取
- 构造 trajectory
- 构造 prev/current 对照

## 四、trajectory 数据

路径：

- `data/trajectories/train_trajectories.jsonl`
- `data/trajectories/val_trajectories.jsonl`
- `data/trajectories/train_prev_trajectories.jsonl`
- `data/trajectories/val_prev_trajectories.jsonl`

每条样本至少包含：

- `history_id`
- `history_text`
- `chunks`
- `updated`
- `update_turn_index`

用途：

- Updater rollout
- state 抽取
- before/after update 对照

## 五、update 任务

路径：

- `data/update_tasks/train_update_verification.jsonl`
- `data/update_tasks/val_update_verification.jsonl`
- `data/update_tasks/train_updater_tasks.jsonl`
- `data/update_tasks/val_updater_tasks.jsonl`

### verification 任务

字段包括：

- `history_id`
- `query`
- `choices`
- `label`
- `task_type`
- `updated`

用途：

- 训练或评测旧事实是否仍成立
- 训练 update 后是否应翻转

### updater 任务

字段包括：

- `history_id`
- `query`
- `candidate_answers`
- `gold_index`
- `task_type`
- `updated`

用途：

- 直接把 end-to-end 标签挂到 `state_t` 上训练

## 六、state cache

路径示例：

- `artifacts/prepare/val_states_smoke.pt`

字段包括：

- `history_ids`
- `states`
- `state_token_count`
- `hidden_size`

其中：

- `states.shape = [num_histories, state_token_count, hidden_size]`

用途：

- executor 训练
- executor 评测
- state 接口诊断
