// 端侧固件块版本管理。
//
// 一个“块”即一个方向上的一个 4 槽组。端侧可以把部分块钉在某次观测的旧版本上：
// 被钉的块继续用旧版码完成本次观测，未钉的块接收新组；训练侧继续准备新组，
// 直到观测结束后统一换版。任何块同一时刻只保留一个在用版本，不存两份全长展开。

export class FirmwareStore {
  constructor(direction) {
    this.direction = direction;
    // groupIndex -> { version, slots, confirmedAt }
    this.committed = new Map();
    // groupIndex -> { version, slots, preparedAt }（已准备、待确认）
    this.staged = new Map();
    // groupIndex -> 观测期间钉住的版本号
    this.pinned = new Map();
    this.versionCounter = 0;
  }

  /** 训练侧准备新一代制品：逐块放入暂存区，不动在用版本。 */
  stage(artifact, label) {
    const version = (this.versionCounter += 1);
    for (const group of artifact.groups) {
      this.staged.set(group.index, {
        version,
        label,
        slots: group.slots.map((slot) => ({ ...slot })),
      });
    }
    return version;
  }

  /** 钉住某些块的在用版本；未钉的块在 confirm 时换新版。 */
  pinForObservation(groupIndexes) {
    for (const index of groupIndexes) {
      const active = this.committed.get(index);
      if (!active) throw new Error(`块 ${index} 尚无在用版本，无法钉住`);
      this.pinned.set(index, active.version);
    }
  }

  /**
   * 确认新版权重：未钉块换暂存新版，被钉块保留旧版继续完成本次观测。
   * 返回逐块的实际去向，供交割清单核对。
   */
  confirm(stagedVersion) {
    const decisions = [];
    for (const [index, candidate] of this.staged) {
      if (candidate.version !== stagedVersion) continue;
      const pinnedVersion = this.pinned.get(index);
      if (pinnedVersion !== undefined) {
        decisions.push({
          groupIndex: index,
          action: 'retained-old',
          activeVersion: pinnedVersion,
          stagedVersion: candidate.version,
        });
      } else {
        this.committed.set(index, {
          version: candidate.version,
          label: candidate.label,
          slots: candidate.slots,
          confirmedAt: Date.now(),
        });
        decisions.push({
          groupIndex: index,
          action: 'activated-new',
          activeVersion: candidate.version,
        });
      }
    }
    this.staged.clear();
    return decisions;
  }

  /** 观测结束，解除钉住并让旧块追上当前已确认版本。 */
  releasePins(stagedArtifact, label) {
    const decisions = [];
    for (const [index, version] of this.pinned) {
      const group = stagedArtifact.groups.find((g) => g.index === index);
      if (!group) throw new Error(`暂存制品缺少块 ${index}`);
      const version2 = (this.versionCounter += 1);
      this.committed.set(index, {
        version: version2,
        label,
        slots: group.slots.map((slot) => ({ ...slot })),
      });
      decisions.push({ groupIndex: index, action: 'caught-up', fromVersion: version, version: version2 });
    }
    this.pinned.clear();
    return decisions;
  }

  /** 端侧读取：被钉块读旧版，其余读在用版，按块拼成一次观测的视图。 */
  readView() {
    const groups = [];
    const indexes = [...this.committed.keys()].sort((a, b) => a - b);
    for (const index of indexes) {
      const block = this.committed.get(index);
      groups.push({
        index,
        version: this.pinned.get(index) ?? block.version,
        pinned: this.pinned.has(index),
        slots: block.slots,
      });
    }
    return { direction: this.direction, groups };
  }

  activeVersions() {
    return new Map([...this.committed].map(([i, b]) => [i, b.version]));
  }
}
