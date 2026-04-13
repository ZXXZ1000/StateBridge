# StateBridge 文档索引

## 当前阶段

当前阶段有两件事：

1. 把系统定义清楚
2. 把最小可运行闭环落到仓内并跑通 smoke

当前仓库应当能回答下面几个问题：

- StateBridge 是什么
- Updater / Executor / State 各自负责什么
- 模型和数据最终放在哪里
- 训练数据如何从 PersonaMem-v2 重构
- 资源搬运和配置引用如何避免跨仓依赖
- 当前最小 smoke 是怎么串起来的

## 文档顺序

### `00_docs_index.md`

文档总入口。

### `01_path_layout.md`

定义仓库目录、模型目录、数据目录、产物目录。

### `02_architecture.md`

定义系统架构、状态对象、Updater / Executor 分工。

### `03_personamem_training.md`

定义基于 PersonaMem-v2 的训练样本重构方法和训练目标。

### `04_implementation_order.md`

定义实施顺序，强调当前阶段只落文档、不写实现。

### `05_resource_migration.md`

定义模型权重、原始数据、标准化数据如何迁入 StateBridge 内部路径。

### `06_runtime_contract.md`

定义后续所有配置、脚本、训练产物必须遵守的路径与运行契约。

### `07_training_strategy.md`

定义 updater / executor 的训练顺序、状态监督方式，以及为什么不采用“先训 LM 输出再拆 hidden”。

### `08_state_interface.md`

定义 `state_t` 的 token 形态、输入槽位、输出槽位、Updater / Executor 的状态接口。

### `09_data_formats.md`

定义标准化后的 JSONL、trajectory、update task、state cache 的字段格式。

## 当前结论

StateBridge 当前已经明确并初步实现：

- 主线模型：`Qwen3.5-4B`
- 系统形态：双模型有状态记忆系统
- 主线任务：训练 updater 学会 `state_t -> state_{t+1}` 的持续更新
- 数据来源：`PersonaMem-v2`
- 当前已完成：资源迁移、数据重构、updater smoke、state 抽取、executor smoke
