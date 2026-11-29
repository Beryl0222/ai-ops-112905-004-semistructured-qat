// 端到端驱动：读取交换资料 -> 依次求解改块请求 -> 量化交割 ->
// 双向算子核对 -> 端侧块版本管理与动量归属交接。
//
// 用法：
//   node src/train.mjs [资料路径 ...]
// 默认依次跑 data/scene.json 与 data/variant.json。

import { readScene } from './read-scene.mjs';
import { TrainingSession } from './session.mjs';
import { runBothDirections } from './kernel.mjs';
import { f32 } from './float32.mjs';

function fmt(value) {
  // float32 口径稳定输出
  return Number(f32(value).toPrecision(9));
}

function printViolations(result) {
  console.log(`  结论：不可行（reason=${result.reason}）`);
  for (const v of result.violations) {
    if (v.type === 'group-capacity') {
      console.log(`  - 容量边界卡住：${v.direction} 组 ${v.groupIndex} 已用 ${v.used}/${v.limit}`);
      for (const occ of v.occupants) {
        console.log(`      占用 [${occ.coord.join(',')}] 来源=${occ.source}`);
      }
      for (const hint of v.releaseHints) {
        console.log(`      释放建议：${hint.message ?? `${hint.coord?.join(',')} -> ${hint.releasableBy}`}`);
      }
    } else {
      console.log(`  - ${v.type}: ${JSON.stringify(v.coords ?? v)}`);
      if (v.source) console.log(`      来源=${v.source}`);
    }
  }
}

async function runFile(file) {
  console.log(`\n=== ${file} ===`);
  const scene = await readScene(file);
  const session = new TrainingSession(scene);

  scene.requests.forEach((request, index) => {
    console.log(`\n[请求 ${index}] mutable=${request.mutable.length} 槽` +
      `${request.lockOn ? `，lockOn=${request.lockOn.map((c) => `[${c.join(',')}]`).join(' ')}` : ''}`);
    const result = session.applyRequest(index);
    if (!result.feasible) {
      printViolations(result);
      return;
    }
    console.log(`  结论：可行，总分=${result.score}，选中 ${result.selected.size} 个物理身份`);
    console.log(`  掩码：${JSON.stringify(result.mask)}`);

    const staged = session.prepareArtifacts();
    console.log(`  工作区峰值标量=${staged.ledger.peak}（预算 ${scene.workspaceScalars}）`);

    // 交付前用资料给定输入检查两个方向
    const check = session.verifyWithInputs(staged.artifacts, scene.inputs);
    console.log(`  乘和 y=${check.y.map(fmt).join(', ')}（稠密参考一致=${check.forwardMatchesDense}）`);
    console.log(`  输入伴随 dx=${check.inputAdjoint.map(fmt).join(', ')}（稠密参考一致=${check.adjointMatchesDense}）`);

    // 模拟端侧：第一代先确认建立在用版本；之后的新组可把部分块钉在旧版完成本次观测
    const pins = index > 0 ? { forward: [0] } : {};
    const handover = session.confirm(staged, pins);
    for (const [direction, decisions] of Object.entries(handover.decisions)) {
      for (const d of decisions) {
        if (d.action !== 'activated-new') {
          console.log(`  端侧 ${direction} 块 ${d.groupIndex}: ${d.action}（保留 v${d.activeVersion}）`);
        }
      }
    }
    const retainedMomentum = handover.momentum
      .filter((m) => !m.selected && !m.hardOff && m.momentum !== 0)
      .map((m) => `${m.identity}=${fmt(m.momentum)}`);
    const cleared = handover.momentum.filter((m) => m.hardOff).map((m) => m.identity);
    console.log(`  动量延续（未选合法候选）：${retainedMomentum.length ? retainedMomentum.join(', ') : '无'}`);
    console.log(`  off 清零并冻结：${cleared.join(', ') || '无'}`);
  });

  // 交付前再换一组输入做一次双向可计算检查
  if (session.history.length) {
    const last = session.history[session.history.length - 1];
    const altInputs = {
      x: scene.inputs.x.map((v, i) => f32(v + (i - 1) * 0.5)),
      cotangent: scene.inputs.cotangent.map((v, i) => f32(v - i * 0.25)),
    };
    const staged = session.prepareArtifacts();
    const check = runBothDirections(staged.artifacts, session.model, altInputs);
    console.log(`\n[换输入复核] y=${check.y.map(fmt).join(', ')} dx=${check.inputAdjoint.map(fmt).join(', ')}` +
      `（双向稠密一致=${check.forwardMatchesDense && check.adjointMatchesDense}）`);
  }
}

const files = process.argv.slice(2);
const targets = files.length ? files : ['data/scene.json', 'data/variant.json'];
for (const file of targets) {
  await runFile(file);
}
