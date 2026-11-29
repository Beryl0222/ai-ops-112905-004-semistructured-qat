import assert from 'node:assert/strict';
import { test } from 'node:test';
import { readScene } from '../src/read-scene.mjs';
import { TrainingSession } from '../src/session.mjs';
import {
  forwardMatmul, inputAdjoint,
  denseForwardReference, denseAdjointReference, runBothDirections,
} from '../src/kernel.mjs';
import { WorkspaceLedger, denseScalars, sparseScalars } from '../src/workspace.mjs';
import { unpack } from '../src/quantize.mjs';
import { f32 } from '../src/float32.mjs';

const sceneUrl = new URL('../data/scene.json', import.meta.url);
const variantUrl = new URL('../data/variant.json', import.meta.url);

async function session(url) {
  return new TrainingSession(await readScene(url));
}

test('端到端：scene 请求0 交割包含掩码、双向码与动量归属', async () => {
  const s = await session(sceneUrl);
  const result = s.applyRequest(0);
  assert.equal(result.feasible, true);
  const staged = s.prepareArtifacts();
  const handover = s.confirm(staged);

  assert.equal(handover.generation, 1);
  assert.deepEqual(handover.mask,
    [[0, 0], [0, 3], [1, 0], [1, 1], [2, 2], [3, 2], [3, 3]]);
  assert.equal(handover.codeScale, f32(0.25));
  // 每个方向 4 个组，每组恰好 2 个编码槽（真实槽 + pad 补齐）
  assert.equal(handover.forward.groups.length, 4);
  assert.equal(handover.transpose.groups.length, 4);
  for (const g of [...handover.forward.groups, ...handover.transpose.groups]) {
    assert.equal(g.slots.length, 2);
  }
  // 动量归属：off 身份清零并标记冻结；未选合法候选保留非零动量
  const offEntry = handover.momentum.find((m) => m.hardOff);
  assert.equal(offEntry.momentum, 0);
  assert.match(offEntry.note, /冻结/);
  const retained = handover.momentum.filter((m) => !m.selected && !m.hardOff);
  assert.ok(retained.some((m) => m.momentum !== 0));
});

test('被冻结的 off 禁止项拒绝写入更新，不积攒隐藏状态', async () => {
  const s = await session(sceneUrl);
  const offCoord = [2, 1];
  assert.throws(() => s.applyUpdate(offCoord, 0.9, 1), { code: 'FROZEN_OFF' });
  const id = s.model.coordIdentity.get('2,1');
  assert.equal(s.momentum.get(id), f32(1)); // 资料动量先在投影时清零
});

test('未选中的合法候选可更新并保留训练资料', async () => {
  const s = await session(sceneUrl);
  s.applyRequest(0);
  // (1,2) 未选中且非 off
  assert.equal(s.selection.has(s.model.coordIdentity.get('1,2')), false);
  const id = s.applyUpdate([1, 2], 0.4, 7);
  assert.equal(s.model.identities.get(id).value, f32(0.4));
  assert.equal(s.momentum.get(id), f32(7));
});

test('工作区峰值不超预算 28，且结束后工作区清零', async () => {
  const s = await session(sceneUrl);
  s.applyRequest(0);
  const staged = s.prepareArtifacts();
  assert.ok(staged.ledger.peak <= 28);
  // staged.ledger 是峰值瞬间快照；实时余额在会话记账器上，移交后应为 0
  assert.equal(s.ledger.current, 0);
  // 峰值构成：稠密 16 + forward 稀疏 7 = 23（流式，transpose 不与稠密同时持有）
  assert.equal(staged.ledger.peak, denseScalars(s.model) + sparseScalars(staged.artifacts.forward));
  // 快照取在双向交叉核对时刻：只剩两份稀疏载荷 7+7=14
  assert.equal(staged.ledger.current,
    sparseScalars(staged.artifacts.forward) + sparseScalars(staged.artifacts.transpose));
});

test('WorkspaceLedger 超预算直接抛错，重复持有被拒', () => {
  const ledger = new WorkspaceLedger(4);
  ledger.retain('a', 3, 'dense');
  assert.throws(() => ledger.retain('b', 2, 'sparse'), /超过预算/);
  assert.throws(() => ledger.retain('a', 1, 'dense'), /不能重复持有/);
  ledger.release('a');
  assert.equal(ledger.current, 0);
  assert.equal(ledger.peak, 3);
});

test('部分块钉旧版完成观测，其余块激活新版，之后可追上', async () => {
  const s = await session(sceneUrl);
  s.applyRequest(0);
  const first = s.prepareArtifacts();
  s.confirm(first); // v1 在用

  // 训练侧准备新一代（改一个候选权重产生不同码）
  s.applyUpdate([1, 0], 1.9, 2);
  const second = s.prepareArtifacts();
  const handover = s.confirm(second, { forward: [0] });

  const fwdDecision = handover.decisions.forward.find((d) => d.groupIndex === 0);
  assert.equal(fwdDecision.action, 'retained-old');
  assert.equal(fwdDecision.activeVersion, 1);
  assert.ok(handover.decisions.forward
    .filter((d) => d.groupIndex !== 0)
    .every((d) => d.action === 'activated-new'));

  const view = s.forwardStore.readView();
  const block0 = view.groups.find((g) => g.index === 0);
  assert.equal(block0.pinned, true);
  assert.equal(block0.version, 1);

  // 观测结束，钉块追上当前版本
  const caught = s.forwardStore.releasePins(second.artifacts.forward, 'gen1-catchup');
  assert.equal(caught[0].groupIndex, 0);
  assert.equal(s.forwardStore.readView().groups.find((g) => g.index === 0).pinned, false);
});

test('两个固件各自格式做乘和与输入伴随，并与稠密参考逐值一致', async () => {
  const s = await session(sceneUrl);
  s.applyRequest(0);
  const { artifacts } = s.prepareArtifacts();
  const { x, cotangent } = s.scene.inputs;

  const y = forwardMatmul(artifacts.forward, s.model, x);
  assert.deepEqual(y, denseForwardReference(artifacts.forward, s.model, x));
  const dx = inputAdjoint(artifacts.transpose, s.model, cotangent);
  assert.deepEqual(dx, denseAdjointReference(artifacts.transpose, s.model, cotangent));

  const check = runBothDirections(artifacts, s.model, { x, cotangent });
  assert.equal(check.forwardMatchesDense, true);
  assert.equal(check.adjointMatchesDense, true);
});

test('交付前换一组输入，两个方向仍可计算且与参考一致', async () => {
  const s = await session(variantUrl);
  s.applyRequest(0);
  const { artifacts } = s.prepareArtifacts();
  const alt = {
    x: [0.5, -2, 1.25, 3],
    cotangent: [2, -1, 0.5, 4],
  };
  const check = s.verifyWithInputs(artifacts, alt);
  assert.equal(check.forwardMatchesDense, true);
  assert.equal(check.adjointMatchesDense, true);
  assert.equal(check.y.length, 4);
  assert.equal(check.inputAdjoint.length, 4);
});

test('量化码具体值核对（scale .25，roundTiesToEven）', async () => {
  const s = await session(sceneUrl);
  s.applyRequest(0);
  const { artifacts } = s.prepareArtifacts();
  const fwdCells = new Map(unpack(artifacts.forward).map((c) => [c.identity, c.code]));
  // 1.1 -> 4, 1.9 -> 8, 1.7 -> 7, 0.7 -> 3, 1.7 -> 7, -1.1 -> -4
  assert.equal(fwdCells.get('0,0'), 4); // 共享身份 (0,0)/(3,3)
  assert.equal(fwdCells.get('0,3'), 8);
  assert.equal(fwdCells.get('1,0'), 7);
  assert.equal(fwdCells.get('1,1'), 3);
  assert.equal(fwdCells.get('2,2'), 7);
  assert.equal(fwdCells.get('3,2'), -4);
  // transpose 用同一份物理值，码相同
  const trnCells = new Map(unpack(artifacts.transpose).map((c) => [c.identity, c.code]));
  for (const [id, code] of fwdCells) assert.equal(trnCells.get(id), code);
});

test('位宽溢出时 prepareArtifacts 拒绝交割且带 overflow 明细', async () => {
  const s = await session(sceneUrl);
  s.applyRequest(0);
  // (0,3) 是选中身份，改成 5bit 装不下的值
  s.applyUpdate([0, 3], 5.0);
  assert.throws(() => s.prepareArtifacts(), (error) => {
    assert.equal(error.code, 'QUANT_OVERFLOW');
    assert.ok(error.overflow.some((o) => o.direction === 'transpose' && o.max === 15));
    return true;
  });
  // 拒绝后工作区不留载荷
  assert.equal(s.ledger.current, 0);
});

test('不可行请求不改变会话状态，可继续下一步训练', async () => {
  const s = await session(sceneUrl);
  const before = new Set(s.selection);
  const result = s.applyRequest(1);
  assert.equal(result.feasible, false);
  assert.deepEqual([...s.selection].sort(), [...before].sort());
  assert.equal(s.generation, 0);
});
