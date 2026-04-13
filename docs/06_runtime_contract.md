# StateBridge 运行契约

## 目标

这份文档定义后续所有代码、配置、脚本必须遵守的运行规则。

它的作用是防止出现：

- 跨仓路径依赖
- 模型路径写死到全局缓存
- 数据准备和训练脚本使用两套不一致目录

## 一、路径契约

### 1. 配置文件只允许引用仓库内路径

允许：

- `models/Qwen/Qwen3.5-4B/...`
- `data/personamem_v2_raw/...`
- `data/standardized/...`
- `artifacts/...`

不允许：

- `/root/rivermind-data/Mamba_Updater/...`
- `/root/rivermind-data/.cache/huggingface/...`

### 2. 训练脚本默认工作目录为仓库根目录

即：

- `StateBridge/`

所有相对路径都相对于仓库根目录解释。

## 二、状态契约

StateBridge 里唯一允许跨 chunk 传递的显式状态是：

- `state_t`

不把下面这些当系统级长期状态：

- 完整历史文本
- Transformer KV cache
- 旧仓中的任何缓存特征文件

## 三、模块契约

### Updater

只负责：

- `state_t + chunk_t -> state_{t+1}`

不负责最终回答。

### Executor

只负责：

- `state_t + query -> answer`

不负责更新状态。

## 四、产物契约

所有训练、验证、测评输出统一落到：

- `artifacts/prepare/`
- `artifacts/train_updater/`
- `artifacts/eval_updater/`
- `artifacts/train_executor/`
- `artifacts/eval_system/`

不再写回旧仓目录。

## 五、阶段契约

### 当前阶段

只允许：

- 文档设计
- 目录设计
- 资源迁移

### 下一阶段

在资源迁移完成后，才允许：

- 数据重建脚本
- updater 实现
- updater 训练配置

### 再下一阶段

只有 updater 验证成立后，才允许：

- executor 实现
- end-to-end 系统评测
