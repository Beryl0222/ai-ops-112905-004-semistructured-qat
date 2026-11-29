// 剪枝训练会话：投影求解 -> 量化交割 -> 动量归属 -> 端侧块版本管理。
//
// 动量归属规则（交换约定）：
//   - off 槽强制清除动量，且被冻结的禁止项不得积攒隐藏更新；
//   - 合法未选槽（候选但本代未选中）允许延续动量，保留训练资料；
//   - 选中槽动量随权重一起交割，共享物理身份只有一份动量。

import { buildModel, maskToSelection, selectionToMask } from './model.mjs';
import {
  attachScoreGrid,
  effectiveScores,
  project,
  solveRequest,
  validateInheritedMask,
} from './solver.mjs';
import { crossCheck, packDirection } from './quantize.mjs';
import { runBothDirections } from './kernel.mjs';
import { WorkspaceLedger, denseScalars, sparseScalars } from './workspace.mjs';
import { FirmwareStore } from './firmware-store.mjs';
import { f32 } from './float32.mjs';

export class TrainingSession {
  constructor(scene, options = {}) {
    this.scene = scene;
    this.model = attachScoreGrid(buildModel(scene), scene);
    this.generation = 0;
    this.selection = maskToSelection(this.model, scene.mask);
    const inheritedCheck = validateInheritedMask(this.model, this.selection);
    if (!inheritedCheck.valid) {
      const error = new Error('初始掩码不满足双向容量或硬锁');
      error.violations = inheritedCheck.violations;
      throw error;
    }
    // 每物理身份一份动量（共享坐标同值，buildModel 已校验）
    this.momentum = new Map();
    for (const [id, identity] of this.model.identities) {
      this.momentum.set(id, f32(identity.momentum));
    }
    this.ledger = new WorkspaceLedger(scene.workspaceScalars);
    this.forwardStore = new FirmwareStore('forward');
    this.transposeStore = new FirmwareStore('transpose');
    this.history = [];
    this.quiet = options.quiet ?? false;
  }

  isWritable(id) {
    // 硬锁 off 的禁止项冻结，任何更新都不得写入
    return !this.model.hardLocks.off.has(id);
  }

  /**
   * 训练侧写入候选更新（如带动量的权重微调）。
   * 被冻结的禁止项直接拒绝；未选中的合法候选允许更新并保留训练资料。
   */
  applyUpdate(coord, nextValue, nextMomentum) {
    const id = this.model.coordIdentity.get(`${coord[0]},${coord[1]}`);
    if (!this.isWritable(id)) {
      const error = new Error(`物理身份 ${id} 为硬锁 off，禁止积攒更新`);
      error.code = 'FROZEN_OFF';
      error.identity = id;
      throw error;
    }
    const identity = this.model.identities.get(id);
    identity.value = f32(nextValue);
    if (nextMomentum !== undefined) this.momentum.set(id, f32(nextMomentum));
    return id;
  }

  /**
   * 应用资料中的一次改块请求。
   * @returns 求解结果；不可行时带结构化诊断，会话状态不变。
   */
  applyRequest(requestIndex) {
    const result = solveRequest(this.model, this.scene, requestIndex);
    if (!result.feasible) return result;

    const previous = this.selection;
    this.selection = result.selected;
    this.generation += 1;

    // 动量归属：off（本代不选且不是合法延续候选）强制清除。
    // 硬锁 off 恒清除；其余未选身份仍为合法候选，动量延续。
    for (const id of this.model.identityOrder) {
      if (this.model.hardLocks.off.has(id)) {
        this.momentum.set(id, f32(0));
      }
    }

    this.history.push({
      generation: this.generation,
      requestIndex,
      score: result.score,
      mask: selectionToMask(this.model, this.selection),
      changed: this.model.identityOrder.filter(
        (id) => previous.has(id) !== this.selection.has(id),
      ),
      result,
    });
    if (!this.quiet) {
      // 记录但不打印，CLI 负责呈现
    }
    return result;
  }

  /**
   * 构建双向制品并暂存到两个固件，全程受 workspaceScalars 预算约束。
   *
   * 口径与持有顺序（任何时刻都没有两份全长展开矩阵）：
   *   阶段 A：持有稠密 values（16）-> 流式打 forward 包（+7 稀疏值，峰值 23）；
   *   阶段 B：释放稠密载荷，只带 forward 稀疏 -> 流式打 transpose 包（+8，15）；
   *   阶段 C：仅持两份稀疏制品做跨方向物理值核对（15）；
   *   阶段 D：交给固件暂存区后全部视为已消费，工作区清零。
   * 动量是优化器状态，按物理身份单独记账，不计入 workspaceScalars。
   */
  prepareArtifacts() {
    const ledger = this.ledger;
    const scale = f32(this.scene.codes.codeScale);

    // 阶段 A：稠密 values + forward 稀疏
    ledger.retain('dense:values', denseScalars(this.model), 'dense');
    const fwd = packDirection(
      this.model, this.selection, 'forward', this.scene.codes.forwardBits, scale,
    );
    if (fwd.overflow.length) {
      ledger.release('dense:values');
      const error = new Error('forward 存在超出位宽的真实参数，拒绝交割');
      error.code = 'QUANT_OVERFLOW';
      error.overflow = fwd.overflow;
      throw error;
    }
    ledger.retain('sparse:forward', sparseScalars(fwd.artifact), 'sparse');
    ledger.release('dense:values');

    // 阶段 B：仅稀疏载荷在持，打 transpose 包
    const trn = packDirection(
      this.model, this.selection, 'transpose', this.scene.codes.transposeBits, scale,
    );
    if (trn.overflow.length) {
      ledger.release('sparse:forward');
      const error = new Error('transpose 存在超出位宽的真实参数，拒绝交割');
      error.code = 'QUANT_OVERFLOW';
      error.overflow = trn.overflow;
      throw error;
    }
    ledger.retain('sparse:transpose', sparseScalars(trn.artifact), 'sparse');

    // 阶段 C：两份稀疏制品交叉核对（同一物理身份解包值必须相同）
    const cross = crossCheck(fwd.artifact, trn.artifact);
    if (!cross.matches) {
      ledger.release('sparse:forward');
      ledger.release('sparse:transpose');
      const error = new Error('两种固件格式解包后的物理值不一致');
      error.code = 'CROSS_MISMATCH';
      error.mismatches = cross.mismatches;
      throw error;
    }

    const artifacts = {
      codeScale: scale,
      forward: fwd.artifact,
      transpose: trn.artifact,
      overflow: [],
      deliverable: true,
    };
    const snapshotAtPeak = ledger.snapshot();

    // 阶段 D：移交固件暂存区，工作区释放
    const staged = {
      artifacts,
      forwardVersion: this.forwardStore.stage(artifacts.forward, `gen${this.generation}`),
      transposeVersion: this.transposeStore.stage(artifacts.transpose, `gen${this.generation}`),
      ledger: snapshotAtPeak,
    };
    ledger.release('sparse:forward');
    ledger.release('sparse:transpose');
    return staged;
  }

  /**
   * 端侧确认新版本。pins: { forward:[组号...], transpose:[组号...] }
   * 被钉块保留旧版完成本次观测，其余块激活新版。
   */
  confirm(staged, pins = {}) {
    if (pins.forward) this.forwardStore.pinForObservation(pins.forward);
    if (pins.transpose) this.transposeStore.pinForObservation(pins.transpose);
    const decisions = {
      forward: this.forwardStore.confirm(staged.forwardVersion),
      transpose: this.transposeStore.confirm(staged.transposeVersion),
    };
    return this.buildHandover(staged, decisions);
  }

  /**
   * 交割包：权重掩码、两个方向的码、应保留的动量归属、逐块版本去向。
   */
  buildHandover(staged, decisions) {
    const momentumHandover = this.model.identityOrder.map((id) => ({
      identity: id,
      coords: this.model.identities.get(id).coords,
      selected: this.selection.has(id),
      hardOff: this.model.hardLocks.off.has(id),
      momentum: this.momentum.get(id),
      note: this.model.hardLocks.off.has(id)
        ? 'off 强制清零且冻结'
        : (this.selection.has(id) ? '选中，随权重交割' : '合法候选未选中，动量延续'),
    }));
    return {
      generation: this.generation,
      mask: selectionToMask(this.model, this.selection),
      codeScale: staged.artifacts.codeScale,
      forward: staged.artifacts.forward,
      transpose: staged.artifacts.transpose,
      momentum: momentumHandover,
      decisions,
      workspace: this.ledger.snapshot(),
    };
  }

  /** 交付前换一组输入检查两个方向的可计算结果。 */
  verifyWithInputs(artifacts, inputs) {
    return runBothDirections(artifacts, this.model, inputs);
  }

  /** 请求级分数视图（便于训练侧排查边界时引用）。 */
  requestScores(requestIndex) {
    const request = this.scene.requests?.[requestIndex] ?? {};
    return effectiveScores(this.model, request);
  }
}
