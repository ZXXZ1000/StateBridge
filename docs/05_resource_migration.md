# StateBridge 资源迁移规划

## 目标

StateBridge 作为独立开源库，运行时必须满足：

- 模型权重在仓库自己的 `models/` 内
- 数据在仓库自己的 `data/` 内
- 配置不再引用旧仓库路径
- 文档明确记录每份资源从哪里来、迁到哪里去

## 一、模型迁移

### 当前来源

当前唯一保留的主线模型为：

- `/root/rivermind-data/.cache/huggingface/models--Qwen--Qwen3.5-4B`

### 目标落点

迁入：

- `StateBridge/models/Qwen/Qwen3.5-4B/`

### 迁移原则

1. 采用复制，不做软链接
2. 保留完整 tokenizer、config、权重文件
3. 后续所有配置统一引用 `models/Qwen/Qwen3.5-4B`

## 二、PersonaMem-v2 原始数据迁移

### 当前来源

- `/root/rivermind-data/Mamba_Updater/data/personamem_v2_raw`

### 目标落点

- `StateBridge/data/personamem_v2_raw/`

### 迁移内容

至少包括：

- `benchmark/text/train.csv`
- `benchmark/text/val.csv`
- `data/chat_history_32k/`
- `data/raw_data/`

## 三、标准化数据迁移

### 当前来源

- `/root/rivermind-data/Mamba_Updater/data/week2_train_qa.jsonl`
- `/root/rivermind-data/Mamba_Updater/data/week2_val_qa.jsonl`
- `/root/rivermind-data/Mamba_Updater/data/week2_train_prev_histories.jsonl`
- `/root/rivermind-data/Mamba_Updater/data/week2_val_prev_histories.jsonl`

### 目标落点

- `StateBridge/data/standardized/train_qa.jsonl`
- `StateBridge/data/standardized/val_qa.jsonl`
- `StateBridge/data/standardized/train_prev_histories.jsonl`
- `StateBridge/data/standardized/val_prev_histories.jsonl`

## 四、后续派生数据

这些文件不从旧仓复制，而是在 StateBridge 内重建：

- `data/trajectories/train_trajectories.jsonl`
- `data/trajectories/val_trajectories.jsonl`
- `data/update_tasks/train_update_verification.jsonl`
- `data/update_tasks/val_update_verification.jsonl`

原因：

- 这些文件属于 StateBridge 新架构专用数据形态
- 逻辑不应继续依赖旧仓的 week1/week2 假设

## 五、迁移完成标准

只有同时满足下面 4 条，才算迁移完成：

1. `models/` 内存在完整的 `Qwen3.5-4B`
2. `data/personamem_v2_raw/` 内存在完整原始 PersonaMem-v2
3. `data/standardized/` 内存在当前需要复用的 JSONL
4. `grep` 全仓配置后，不再出现 `Mamba_Updater` 运行期路径
