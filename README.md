# 同一组 2:4 稀疏权重的训练换位和端侧读契约

交换资料和读取程序可在 Node.js 22.23.4 下离线使用。数据均为合成输入，常规交换批位于 `data/scene.json`，变体批位于 `data/variant.json`。这两个文件采用同一份[交换约定](exchange.md)。

使用 `npm ci --offline --ignore-scripts` 恢复锁定的依赖清单。`npm run inspect` 打印常规批各资料段的类型与规模，也可把文件路径传给 `node src/inspect.mjs data/variant.json`。`npm test` 检查资料的读取和关键值表示。`readScene(file)` 是供其他 Node.js 程序使用的 JSON 读取入口。

## 训练衔接算子

`src/` 在读取入口之外实现了剪枝训练器与两种固件之间的 CPU 算子，全部为零依赖 ESM：

| 模块 | 职责 |
| --- | --- |
| `float32.mjs` | binary32 数值口径、roundTiesToEven 舍入、float32 乘加 |
| `model.mjs` | canonical 物理身份合并、forward/transpose 的 4 槽分组、锁定与掩码往返 |
| `solver.mjs` | 双向组内 2:4 联合稀疏投影：容量、锁定、改块承诺、分数覆盖、确定性同分打破、不可行诊断 |
| `quantize.mjs` | 共同 `codeScale` 下的有符号码、两位宽边界、双向打包/解包与跨方向物理值核对 |
| `kernel.mjs` | 两固件各自格式的乘和 `y=Wx` 与输入伴随 `dx=Wᵀcotangent`，含稠密参考核对 |
| `workspace.mjs` | `workspaceScalars` 口径的同时持有载荷记账与峰值预算 |
| `firmware-store.mjs` | 端侧逐块版本管理：旧版钉住完成本次观测、新组暂存、确认后追上 |
| `session.mjs` | 训练会话编排：投影 → 量化 → 动量归属 → 暂存 → 确认交割 |
| `train.mjs` | 端到端命令行驱动，`npm run train` 或 `node src/train.mjs [资料…]` |

### 关键约束的落点

- **联合容量**：`solver.project` 在同一物理身份集合上同时满足 forward 与 transpose 每组至多 2 个真实槽；`null` 补齐槽不可选。
- **共享身份**：canonical 坐标合并为一个身份，同选同不选，分数为各实际坐标分数之和，值与动量只有一份。
- **改块不破坏承诺**：未列入 `mutable` 的身份沿用上一代掩码；求解器先做冻结承诺与锁定冲突检查，再做容量边界检查。
- **可排查的不可行**：返回 `feasible:false` 与结构化 `violations`，指出方向、组号、已用槽位、每个占用者的锁定来源，以及可由训练器释放的锁定（硬锁 on 不在建议内）。
- **量化交割**：码为最近、等距取偶的有符号整数；任一位宽方向溢出即拒绝交割并附 overflow 明细。
- **同值契约**：两种固件格式解包后按物理身份核对 float32 物理值；补齐槽（`pad`，无坐标）与真实零值（带坐标、码为 0）身份不同。
- **动量归属**：硬锁 off 强制清零且拒绝任何写入（不积攒隐藏更新）；合法未选候选保留动量延续训练；选中身份随权重交割。
- **内存预算**：制品按方向流式准备，任何时刻不存在两份全长展开矩阵；`WorkspaceLedger` 保证同时持有的稠密 + 稀疏数值载荷不超过 `workspaceScalars`，已交给固件的制品立即出账。
- **块版本**：部分块可钉在旧版完成一次观测，训练侧继续暂存新组，观测结束后钉块追上当前版本。
- **交付前复核**：`verifyWithInputs` 可换任意输入重跑两个方向，并与稠密参考逐值比对。

### 命令行

`npm run train` 依次处理两个资料批，打印每次请求的最优分、掩码、工作区峰值、乘和与输入伴随、动量归属，以及不可行请求的边界诊断和释放建议。
