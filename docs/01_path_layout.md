# StateBridge 路径规划

## 目标

StateBridge 后续要作为独立开源库存在，因此运行闭环必须在仓库内部完成。

这意味着：

- 运行时不依赖旧仓库路径
- 配置文件不引用外部项目目录
- 模型和数据要有明确的仓库内落点

## 顶层目录

建议结构如下：

```text
StateBridge/
  README.md
  docs/
  configs/
  data/
  models/
  scripts/
  src/
  artifacts/
```

## 目录职责

### `docs/`

只放中文设计文档。

当前阶段先写：

- `01_path_layout.md`
- `02_architecture.md`
- `03_personamem_training.md`

### `configs/`

后续只放 StateBridge 自己的配置：

- updater 训练配置
- executor 训练配置
- 评测配置

所有路径必须写成仓库内相对路径。

### `data/`

最终数据要复制到这里，而不是继续依赖 `Mamba_Updater/data/`。

建议最终布局：

```text
data/
  personamem_v2_raw/
  standardized/
    train_qa.jsonl
    val_qa.jsonl
    train_prev_histories.jsonl
    val_prev_histories.jsonl
  trajectories/
    train_trajectories.jsonl
    val_trajectories.jsonl
  update_tasks/
    train_update_verification.jsonl
    val_update_verification.jsonl
```

### `models/`

最终模型也放到仓库内部，不继续依赖全局缓存路径。

建议布局：

```text
models/
  Qwen/
    Qwen3.5-4B/
```

说明：

- 这里只放当前主线模型
- 旧的 `Mamba` / `Falcon3-Mamba` 已经放弃，不再进入 StateBridge

### `scripts/`

后续分成三类：

```text
scripts/
  prepare/
  train/
  eval/
```

### `src/`

后续正式代码按系统角色拆：

```text
src/statebridge/
  updater/
  executor/
  state/
  training/
  eval/
```

### `artifacts/`

只放本仓训练和评测输出，不与旧项目共享。

建议布局：

```text
artifacts/
  prepare/
  train_updater/
  eval_updater/
  train_executor/
  eval_system/
```

## 当前已存在资源

目前资源实际位置如下：

- 模型权重：
  `/root/rivermind-data/.cache/huggingface/models--Qwen--Qwen3.5-4B`
- PersonaMem 数据：
  `/root/rivermind-data/Mamba_Updater/data/personamem_v2_raw`
- PersonaMem 标准化 JSONL：
  `/root/rivermind-data/Mamba_Updater/data/week2_train_qa.jsonl`
  `/root/rivermind-data/Mamba_Updater/data/week2_val_qa.jsonl`
  `/root/rivermind-data/Mamba_Updater/data/week2_train_prev_histories.jsonl`
  `/root/rivermind-data/Mamba_Updater/data/week2_val_prev_histories.jsonl`

## 后续搬运原则

当前先不复制大文件，先把文档与代码路径定死。

下一步会做两件事：

1. 把 `Qwen3.5-4B` 复制到 `StateBridge/models/Qwen/Qwen3.5-4B`
2. 把 `PersonaMem-v2` 原始数据和标准化数据复制到 `StateBridge/data/`

复制完成后，所有新配置都只引用 StateBridge 自己的内部路径。
