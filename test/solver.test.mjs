import assert from 'node:assert/strict';
import { test } from 'node:test';
import { readScene } from '../src/read-scene.mjs';
import {
  buildModel, maskToSelection, selectionToMask, selectionToDenseMask,
} from '../src/model.mjs';
import {
  attachScoreGrid, effectiveScores, project, solveRequest, validateInheritedMask,
} from '../src/solver.mjs';
import {
  codeRange, encodeCode, decodeCode, packDirection, buildArtifacts,
  unpack, crossCheck,
} from '../src/quantize.mjs';
import { f32, roundTiesToEven } from '../src/float32.mjs';

const sceneUrl = new URL('../data/scene.json', import.meta.url);
const variantUrl = new URL('../data/variant.json', import.meta.url);

async function load(url) {
  const scene = await readScene(url);
  return { scene, model: attachScoreGrid(buildModel(scene), scene) };
}

test('canonical 共享坐标合并为同一物理身份，分数为各坐标之和', async () => {
  const { model } = await load(sceneUrl);
  const shared = model.identities.get('0,0');
  assert.deepEqual(shared.coords.map((c) => c.join(',')).sort(), ['0,0', '3,3']);
  assert.equal(shared.score, 8 + 2); // 8（0,0）+ 2（3,3）
  assert.equal(shared.value, f32(1.1));
});

test('scene 请求0：联合投影最优总分 62 且掩码与手算一致', async () => {
  const { scene, model } = await load(sceneUrl);
  const result = solveRequest(model, scene, 0);
  assert.equal(result.feasible, true);
  assert.equal(result.score, 62);
  assert.deepEqual(result.mask,
    [[0, 0], [0, 3], [1, 0], [1, 1], [2, 2], [3, 2], [3, 3]]);
  // 双向每组都不超过 2 槽
  for (const direction of ['forward', 'transpose']) {
    for (const group of model.groups[direction]) {
      const used = group.slots.filter((s) => !s.pad && result.selected.has(s.identityId)).length;
      assert.ok(used <= 2, `${direction} 组 ${group.index} 用了 ${used} 槽`);
    }
  }
});

test('variant 请求0：打包表顺序变化后仍得最优 62 分与对应掩码', async () => {
  const scene = await readScene(variantUrl);
  const model = attachScoreGrid(buildModel(scene), scene);
  const result = solveRequest(model, scene, 0);
  assert.equal(result.feasible, true);
  assert.equal(result.score, 62);
  assert.deepEqual(result.mask,
    [[0, 0], [1, 0], [1, 1], [2, 1], [2, 2], [3, 2], [3, 3]]);
});

test('scene 请求1：无合法组合时给出容量边界与可释放锁定诊断', async () => {
  const { scene, model } = await load(sceneUrl);
  const result = solveRequest(model, scene, 1);
  assert.equal(result.feasible, false);
  assert.equal(result.reason, 'forced-capacity');
  const cap = result.violations.find((v) => v.type === 'group-capacity');
  assert.equal(cap.direction, 'forward');
  assert.equal(cap.groupIndex, 0);
  assert.equal(cap.used, 3);
  assert.equal(cap.limit, 2);
  const sources = cap.occupants.map((o) => o.source).sort();
  assert.deepEqual(sources, ['hard-on', 'request-lock-on', 'request-lock-on']);
  // 硬锁不在可释放建议里，请求 lockOn 给出释放路径
  assert.equal(cap.releaseHints.length, 2);
  assert.ok(cap.releaseHints.every((h) => String(h.releasableBy).includes('lockOn')));
});

test('variant 请求1 同样卡在 forward 组 0，且硬锁 on 不可释放', async () => {
  const scene = await readScene(variantUrl);
  const model = attachScoreGrid(buildModel(scene), scene);
  const result = solveRequest(model, scene, 1);
  assert.equal(result.feasible, false);
  const cap = result.violations.find((v) => v.type === 'group-capacity');
  assert.equal(cap.direction, 'forward');
  assert.equal(cap.groupIndex, 0);
  assert.ok(cap.occupants.some((o) => o.source === 'hard-on'));
});

test('未列入 mutable 的选择承诺不会在后台失效', async () => {
  const { scene, model } = await load(sceneUrl);
  const inherited = maskToSelection(model, scene.mask);
  // 只给一个不可达最优的极小 mutable 集合
  const mutable = new Set(['1,2']);
  const result = project(model, {
    inherited,
    mutable,
    scores: effectiveScores(model),
  });
  assert.equal(result.feasible, true);
  for (const id of inherited) {
    assert.ok(result.selected.has(id), `承诺身份 ${id} 丢失`);
  }
});

test('硬锁 off 恒不选，硬锁 on 恒选', async () => {
  const { scene, model } = await load(sceneUrl);
  const result = solveRequest(model, scene, 0);
  const offId = model.coordIdentity.get('2,1');
  const onId = model.coordIdentity.get('0,3');
  assert.equal(result.selected.has(offId), false);
  assert.equal(result.selected.has(onId), true);
});

test('同分以升序物理坐标序列字典序最小打破', async () => {
  // 构造 2x2 无共享、无锁、同分数场景：每组 2 槽（通过 4 槽组含 pad 控制容量）
  const scene = {
    shape: [2, 2],
    values: [[1, 1], [1, 1]],
    scores: [[5, 5], [5, 5]],
    momentum: [[0, 0], [0, 0]],
    forward: [[[0, 0], [0, 1], null, null], [[1, 0], [1, 1], null, null]],
    transpose: [[[0, 0], [1, 0], null, null], [[0, 1], [1, 1], null, null]],
    canonical: [],
    mask: [],
    locks: { on: [], off: [] },
    codes: { forwardBits: 8, transposeBits: 5, codeScale: 0.25 },
    workspaceScalars: 28,
    requests: [],
  };
  const model = attachScoreGrid(buildModel(scene), scene);
  const result = project(model, {
    inherited: new Set(),
    mutable: new Set(model.identityOrder),
    scores: effectiveScores(model),
  });
  // 每组容量 2 实际可全选；验证同分多解时确定性输出等于暴力枚举的字典序最优
  const brute = bruteForceBest(model, effectiveScores(model));
  assert.deepEqual([...result.selected].sort(), [...brute].sort());
});

test('初始掩码自身超容量时被 validateInheritedMask 拦截', () => {
  const scene = {
    shape: [2, 2],
    values: [[1, 1], [1, 1]],
    scores: [[1, 1], [1, 1]],
    momentum: [[0, 0], [0, 0]],
    forward: [[[0, 0], [0, 1], [1, 0], [1, 1]]],
    transpose: [[[0, 0], [1, 0], null, null], [[0, 1], [1, 1], null, null]],
    canonical: [],
    mask: [[0, 0], [0, 1], [1, 0]],
    locks: { on: [], off: [] },
    codes: { forwardBits: 8, transposeBits: 5, codeScale: 0.25 },
  };
  const model = attachScoreGrid(buildModel(scene), scene);
  const check = validateInheritedMask(model, maskToSelection(model, scene.mask));
  assert.equal(check.valid, false);
  assert.equal(check.violations[0].type, 'inherited-capacity');
});

// 穷举所有满足双向容量的选择，返回字典序最优的最优分解辨
function bruteForceBest(model, scores) {
  const ids = model.identityOrder;
  let best = null;
  const selected = new Set();
  const feasible = (set) => {
    for (const direction of ['forward', 'transpose']) {
      for (const group of model.groups[direction]) {
        const used = group.slots
          .filter((s) => !s.pad && set.has(s.identityId)).length;
        if (used > 2) return false;
      }
    }
    return true;
  };
  const scoreOf = (set) => [...set].reduce((sum, id) => sum + scores.get(id), 0);
  const rec = (i) => {
    if (i === ids.length) {
      if (!feasible(selected)) return;
      const score = scoreOf(selected);
      if (best === null || score > best.score ||
          (best !== null && score === best.score && lexLess(model, selected, best.set))) {
        best = { score, set: new Set(selected) };
      }
      return;
    }
    rec(i + 1);
    selected.add(ids[i]);
    rec(i + 1);
    selected.delete(ids[i]);
  };
  rec(0);
  return best.set;
}
function lex(model, set) {
  const cols = model.shape[1];
  const flat = [];
  for (const id of set) for (const [r, c] of model.identities.get(id).coords) flat.push(r * cols + c);
  return flat.sort((a, b) => a - b);
}
// 升序坐标序列的字典序比较：a < b（短序列在前缀位置时更小）
function lexLess(model, setA, setB) {
  const a = lex(model, setA);
  const b = lex(model, setB);
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i += 1) {
    if (a[i] !== b[i]) return a[i] < b[i];
  }
  return a.length < b.length;
}

test('量化：等距取偶，正负半整数都取偶数码', () => {
  assert.equal(roundTiesToEven(0.5), 0);
  assert.equal(roundTiesToEven(1.5), 2);
  assert.equal(roundTiesToEven(2.5), 2);
  assert.equal(roundTiesToEven(-0.5), 0);
  assert.equal(roundTiesToEven(-1.5), -2);
  assert.equal(encodeCode(1.125, 0.25), 4); // 4.5 -> 4（取偶）
  assert.equal(encodeCode(-1.125, 0.25), -4); // -4.5 -> -4（取偶）
  assert.equal(encodeCode(1.375, 0.25), 6); // 5.5 -> 6（取偶）
  assert.equal(encodeCode(0.25, 0.25), 1); // 普通最近舍入
});

test('码位宽边界与溢出拒绝交割', async () => {
  const { model } = await load(sceneUrl);
  assert.deepEqual(codeRange(5), { min: -16, max: 15 });
  assert.deepEqual(codeRange(8), { min: -128, max: 127 });
  // 把某身份值改到 5bit 装不下（codeScale .25 -> 15 对应 3.75）
  const id = model.coordIdentity.get('0,0');
  model.identities.get(id).value = f32(4.0); // 码 16 > 15
  const selected = maskToSelection(model, (await readScene(sceneUrl)).mask);
  const trn = packDirection(model, selected, 'transpose', 5, 0.25);
  assert.ok(trn.overflow.some((o) => o.identity === id));
  const artifacts = buildArtifacts(model, selected, {
    forwardBits: 8, transposeBits: 5, codeScale: 0.25,
  });
  assert.equal(artifacts.deliverable, false);
});

test('两种固件格式解包后同一物理身份物理值一致', async () => {
  const { scene, model } = await load(sceneUrl);
  const result = solveRequest(model, scene, 0);
  const artifacts = buildArtifacts(model, result.selected, scene.codes);
  assert.equal(artifacts.deliverable, true);
  const report = crossCheck(artifacts.forward, artifacts.transpose);
  assert.equal(report.matches, true);
  // 同一身份两个方向的码（按各自槽）解出同一 float32 值
  for (const pair of report.pairs) {
    assert.equal(decodeCode(pair.forwardCode, 0.25), decodeCode(pair.transposeCode, 0.25));
  }
});

test('补齐槽与真实零值身份不同：pad 无坐标，真实零值带坐标', () => {
  const scene = {
    shape: [2, 2],
    values: [[0, 0.5], [0.5, 0.5]],
    scores: [[9, 9], [9, 9]],
    momentum: [[0, 0], [0, 0]],
    // 组0 共 4 槽：真实零值 (0,0) 选中，(0,1) 不选，两个 pad 补齐
    forward: [[[0, 0], [0, 1], null, null], [[1, 0], [1, 1], null, null]],
    transpose: [[[0, 0], [1, 0], null, null], [[0, 1], [1, 1], null, null]],
    canonical: [],
    mask: [[0, 0]],
    locks: { on: [], off: [] },
    codes: { forwardBits: 8, transposeBits: 8, codeScale: 0.25 },
  };
  const model = attachScoreGrid(buildModel(scene), scene);
  const selected = maskToSelection(model, scene.mask);
  const { artifact } = packDirection(model, selected, 'forward', 8, 0.25);
  const group0 = artifact.groups[0];
  const realZero = group0.slots.find((s) => !s.pad && s.code === 0);
  const pad = group0.slots.find((s) => s.pad);
  assert.ok(realZero && pad);
  assert.deepEqual(realZero.coord, [0, 0]);
  assert.equal(realZero.value, f32(0));
  assert.equal(pad.coord, undefined);
  // 解包只产出真实槽（含真实零值），pad 不出现
  const cells = unpack(artifact);
  assert.equal(cells.filter((c) => c.code === 0).length, 1);
  assert.deepEqual(cells.find((c) => c.code === 0).coord, [0, 0]);
});

test('掩码往返转换保持一致', async () => {
  const { scene, model } = await load(sceneUrl);
  const selected = maskToSelection(model, scene.mask);
  assert.deepEqual(selectionToMask(model, selected), scene.mask);
  const dense = selectionToDenseMask(model, selected);
  assert.equal(dense[0][3], 1);
  assert.equal(dense[2][1], 0);
});

// 随机小模型对拍：求解器结果必须与穷举最优一致（含同分字典序规则）
test('随机 4x4 模型：投影结果与穷举最优逐例一致', () => {
  const N = 4;
  for (let seed = 1; seed <= 80; seed += 1) {
    let state = seed * 1103515245 + 12345;
    const rand = () => {
      state = (state * 1103515245 + 12345) & 0x7fffffff;
      return state / 0x7fffffff;
    };
    const coord = (i) => [Math.floor(i / N), i % N];
    const values = Array.from({ length: N }, (_, r) =>
      Array.from({ length: N }, (_, c) => f32(((r * N + c) % 7) - 3 + rand() * 0.1)));
    const scores = Array.from({ length: N }, () =>
      Array.from({ length: N }, () => Math.floor(rand() * 11) - 3));
    const momentum = values.map((row) => row.map(() => f32(0)));
    // 随机一对 canonical 共享（共享坐标需同值同动量，buildModel 会校验）
    const canonical = rand() > 0.5
      ? [[coord(0), coord(N * N - 1)]]
      : [];
    const sharedValue = f32(((Math.floor(rand() * 9)) - 4) + rand() * 0.1);
    if (canonical.length) {
      const [, [rr, cc]] = canonical[0];
      values[0][0] = sharedValue;
      values[rr][cc] = sharedValue;
      momentum[0][0] = f32(0);
      momentum[rr][cc] = f32(0);
    }
    // 每方向两个 4 槽组，覆盖全部 16 坐标
    const all = Array.from({ length: N * N }, (_, i) => coord(i));
    const forward = [all.slice(0, 4), all.slice(4, 8)]
      .concat([[null, null, null, null], [null, null, null, null]]);
    const transpose = [all.filter((_, i) => i % 2 === 0).slice(0, 4),
      all.filter((_, i) => i % 2 === 1).slice(0, 4)]
      .concat([[null, null, null, null], [null, null, null, null]]);
    const scene = {
      shape: [N, N],
      values,
      scores,
      momentum,
      forward,
      transpose,
      canonical,
      mask: [],
      locks: { on: [], off: [] },
      codes: { forwardBits: 8, transposeBits: 8, codeScale: 0.25 },
    };
    // 随机硬锁
    if (rand() > 0.6) scene.locks.on.push(coord(Math.floor(rand() * N * N)));
    if (rand() > 0.6) scene.locks.off.push(coord(Math.floor(rand() * N * N)));
    if (scene.locks.on[0] && scene.locks.off[0] &&
        scene.locks.on[0].join() === scene.locks.off[0].join()) {
      scene.locks.off = [];
    }
    const model = attachScoreGrid(buildModel(scene), scene);
    const ids = model.identityOrder;

    // 随机上一代选择与 mutable 范围
    const inherited = new Set();
    for (const id of ids) if (rand() > 0.5) inherited.add(id);
    const mutable = new Set(ids.filter(() => rand() > 0.4));
    const requestLockOn = new Set();
    if (rand() > 0.7) requestLockOn.add(ids[Math.floor(rand() * ids.length)]);

    const result = project(model, {
      inherited,
      mutable,
      requestLockOn,
      scores: effectiveScores(model),
    });

    // 穷举：固定不可改身份，枚举可改身份
    const free = ids.filter((id) => mutable.has(id));
    const fixed = new Set(ids.filter((id) => !mutable.has(id) && inherited.has(id)));
    let brute = null;
    const chosen = new Set(fixed);
    const feasible = (set) => {
      for (const direction of ['forward', 'transpose']) {
        for (const group of model.groups[direction]) {
          const used = group.slots
            .filter((s) => !s.pad && set.has(s.identityId)).length;
          if (used > 2) return false;
        }
      }
      for (const id of model.hardLocks.on) if (!set.has(id)) return false;
      for (const id of model.hardLocks.off) if (set.has(id)) return false;
      for (const id of requestLockOn) if (!set.has(id)) return false;
      return true;
    };
    const scoreMap = effectiveScores(model);
    const scoreOf = (set) => [...set].reduce((sum, id) => sum + scoreMap.get(id), 0);
    const rec = (i) => {
      if (i === free.length) {
        if (!feasible(chosen)) return;
        const score = scoreOf(chosen);
        if (brute === null || score > brute.score ||
            (brute !== null && score === brute.score && lexLess(model, chosen, brute.set))) {
          brute = { score, set: new Set(chosen) };
        }
        return;
      }
      rec(i + 1);
      chosen.add(free[i]);
      rec(i + 1);
      chosen.delete(free[i]);
    };
    rec(0);

    if (brute === null) {
      assert.equal(result.feasible, false, `seed=${seed} 求解器误报可行`);
    } else {
      assert.equal(result.feasible, true, `seed=${seed} 求解器误报不可行`);
      assert.equal(result.score, brute.score, `seed=${seed} 最优分不一致`);
      assert.deepEqual([...result.selected].sort(), [...brute.set].sort(),
        `seed=${seed} 选择或字典序打破不一致`);
    }
  }
});
