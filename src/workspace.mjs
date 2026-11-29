// 工作区标量记账。
//
// 交换约定：workspaceScalars 计两个方向制品准备时持有的稠密和稀疏数值载荷，
// 不含已消费制品。本实现的口径为：
//   稠密 values 按 shape 全量计（16）；稀疏制品按实际编码槽中的数值标量计
//   （每个非补齐编码槽 1 个量化物理值；pad 不占数值载荷；两方向各 6）。
// 动量属于优化器状态，按物理身份在 TrainingSession 单独记账，不在此预算内。
//
// 记账器只数“同时持有”的数值标量并记录峰值，帮助训练器确认内存预算
// （资料给定 28 = 16 稠密 + 6+6 稀疏），同时代码层面保证
// 不会有两份全长展开矩阵同时存在。

export class WorkspaceLedger {
  constructor(limit) {
    this.limit = limit;
    this.holders = new Map();
    this.current = 0;
    this.peak = 0;
  }

  retain(name, scalarCount, kind) {
    if (this.holders.has(name)) {
      throw new Error(`工作区载荷 ${name} 已登记，不能重复持有`);
    }
    if (!Number.isInteger(scalarCount) || scalarCount < 0) {
      throw new TypeError('载荷标量数应为非负整数');
    }
    // 先校验预算，拒绝时不得污染当前持有与峰值
    if (this.limit !== undefined && this.current + scalarCount > this.limit) {
      throw new RangeError(
        `工作区标量 ${this.current + scalarCount} 超过预算 ${this.limit}（载荷 ${name}）`,
      );
    }
    this.holders.set(name, { scalarCount, kind });
    this.current += scalarCount;
    this.peak = Math.max(this.peak, this.current);
  }

  release(name) {
    const holder = this.holders.get(name);
    if (!holder) throw new Error(`工作区载荷 ${name} 不在持有中`);
    this.holders.delete(name);
    this.current -= holder.scalarCount;
  }

  snapshot() {
    return {
      current: this.current,
      peak: this.peak,
      limit: this.limit,
      holders: [...this.holders.entries()].map(([name, v]) => ({ name, ...v })),
    };
  }
}

/** 稠密数值载荷标量数（values / momentum 等全长矩阵）。 */
export function denseScalars(model) {
  const [rows, cols] = model.shape;
  return rows * cols;
}

/** 稀疏制品的数值标量数：非补齐编码槽计数。 */
export function sparseScalars(artifact) {
  let count = 0;
  for (const group of artifact.groups) {
    for (const slot of group.slots) {
      if (!slot.pad) count += 1;
    }
  }
  return count;
}
