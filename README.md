# StateBridge

StateBridge 是一个有状态的双模型记忆架构。

它不再把记忆核心交给 `Mamba`，而是使用两个 `Qwen3.5-4B`：

- `Updater`：负责把连续输入压缩并更新到固定长度 `state_t`
- `Executor`：负责读取当前 `state_t` 并回答问题

整个系统的核心循环是：

`state_t + chunk_t -> Updater -> state_{t+1}`

`state_t + query -> Executor -> answer`

这里的 `state_t` 不是 KV cache，而是一组固定长度的连续 memory tokens。

这条线的目标不是发明新的基础模型架构，而是构建一种新的有状态记忆系统架构：

- 状态显式存在
- 更新与回答分工明确
- 输入历史不会无限累积
- 状态可以被训练成“保留有效事实、覆盖失效事实、忽略噪声”

## 当前主线

- Backbone：`Qwen3.5-4B`
- Memory form：固定长度 memory tokens
- Training source：`PersonaMem-v2`
- Primary objective：训练 `Updater` 学会持续更新 `state_t`

## 当前阶段

当前仓库已经完成第一版最小实现，并跑通了仓内 smoke 闭环：

1. 资源迁移到 `StateBridge/models` 与 `StateBridge/data`
2. PersonaMem-v2 重构为 trajectory / update task
3. `Updater` smoke 训练
4. updater state 抽取
5. `Executor` smoke 训练

当前产物已落在：

- `artifacts/prepare/`
- `artifacts/train_updater/smoke/`
- `artifacts/train_executor/smoke/`

## 目录原则

StateBridge 后续会作为独立开源库维护，因此要求：

- 模型权重最终放在仓库自己的 `models/` 路径下
- 数据最终放在仓库自己的 `data/` 路径下
- 配置只引用仓库内部路径
- 不再依赖 `Mamba_Updater` 中的路径作为运行时前提

具体路径规范见：

- [docs/00_docs_index.md](/root/rivermind-data/StateBridge/docs/00_docs_index.md)
- [docs/01_path_layout.md](/root/rivermind-data/StateBridge/docs/01_path_layout.md)
- [docs/02_architecture.md](/root/rivermind-data/StateBridge/docs/02_architecture.md)
- [docs/03_personamem_training.md](/root/rivermind-data/StateBridge/docs/03_personamem_training.md)
- [docs/04_implementation_order.md](/root/rivermind-data/StateBridge/docs/04_implementation_order.md)
- [docs/05_resource_migration.md](/root/rivermind-data/StateBridge/docs/05_resource_migration.md)
- [docs/06_runtime_contract.md](/root/rivermind-data/StateBridge/docs/06_runtime_contract.md)
- [docs/07_training_strategy.md](/root/rivermind-data/StateBridge/docs/07_training_strategy.md)
- [docs/08_state_interface.md](/root/rivermind-data/StateBridge/docs/08_state_interface.md)
- [docs/09_data_formats.md](/root/rivermind-data/StateBridge/docs/09_data_formats.md)

## 当前可用脚本

### 环境准备

- `scripts/setup/bootstrap_env.sh`

示例：

```bash
bash scripts/setup/bootstrap_env.sh
source .venv/bin/activate
```

### 准备阶段

- `scripts/prepare/migrate_resources.py`
- `scripts/prepare/prepare_personamem.py`
- `scripts/prepare/extract_updater_states.py`

### 训练阶段

- `scripts/train/train_updater.py`
- `scripts/train/train_executor.py`

### 评测阶段

- `scripts/eval/eval_updater.py`
- `scripts/eval/eval_executor.py`

### 闭环 smoke

- `scripts/pipeline/run_smoke.py`

示例：

```bash
bash scripts/setup/bootstrap_env.sh
source .venv/bin/activate
python scripts/pipeline/run_smoke.py --config configs/pipeline/smoke.yaml
```
