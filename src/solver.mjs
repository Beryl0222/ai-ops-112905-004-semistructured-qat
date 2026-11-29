// 双向组内稀疏投影求解器。
//
// 在同一份物理身份集合上同时满足：
//   1. forward / transpose 每组 4 槽至多选 2 个真实槽（补齐槽 null 不可选）；
//   2. 硬锁 on 必选、off 禁选；请求级 lockOn 必选；
//   3. 未列入 mutable 的身份沿用上一代掩码，承诺不得在后台失效；
//   4. 最大化所选身份的 weight.score 总和；同分以升序物理坐标序列字典序最小为先。
//
// 无合法组合时返回结构化诊断，指出是哪个组的容量边界或哪个锁定选择卡住，
// 以及哪些占用者可由训练器释放。

import { coordsToIdentities, maskToSelection, selectionToMask } from './model.mjs';

const SOURCE = {
  HARD_ON: 'hard-on',
  REQUEST_LOCK_ON: 'request-lock-on',
  INHERITED: 'inherited',
  HARD_OFF: 'hard-off',
};

/** 计算请求生效后的身份分数：坐标级覆盖后按物理身份求和。 */
export function effectiveScores(model, request = {}) {
  if (!model.scoreGrid) {
    throw new TypeError('模型缺少 scoreGrid，请先调用 attachScoreGrid');
  }
  const overrideByCoord = new Map();
  for (const [r, c, value] of request.scoreOverrides ?? []) {
    overrideByCoord.set(`${r},${c}`, Number(value));
  }
  const scores = new Map();
  for (const [id, identity] of model.identities) {
    // baseScore 为各坐标原始分数之和；覆盖项以差值修正
    let adjusted = identity.baseScore;
    for (const [r, c] of identity.coords) {
      const key = `${r},${c}`;
      if (overrideByCoord.has(key)) {
        adjusted += overrideByCoord.get(key) - Number(model.scoreGrid[r][c]);
      }
    }
    scores.set(id, adjusted);
  }
  return scores;
}

/**
 * 校验上一代掩码本身是否满足双向容量与硬锁。
 * 返回 { valid, violations }。
 */
export function validateInheritedMask(model, inherited) {
  const violations = [];
  for (const direction of ['forward', 'transpose']) {
    model.groups[direction].forEach((group, groupIndex) => {
      const used = group.slots
        .filter((slot) => !slot.pad && inherited.has(slot.identityId))
        .map((slot) => ({ coord: slot.coord, identity: slot.identityId }));
      if (used.length > 2) {
        violations.push({
          type: 'inherited-capacity',
          direction,
          groupIndex,
          used: used.length,
          slots: used,
        });
      }
    });
  }
  for (const id of model.hardLocks.on) {
    if (!inherited.has(id)) {
      violations.push({
        type: 'inherited-missing-hard-on',
        identity: id,
        coords: model.identities.get(id).coords,
      });
    }
  }
  for (const id of model.hardLocks.off) {
    if (inherited.has(id)) {
      violations.push({
        type: 'inherited-violates-hard-off',
        identity: id,
        coords: model.identities.get(id).coords,
      });
    }
  }
  return { valid: violations.length === 0, violations };
}

function flatCoordSequence(model, selected) {
  const cols = model.shape[1];
  const flat = [];
  for (const id of selected) {
    for (const [r, c] of model.identities.get(id).coords) flat.push(r * cols + c);
  }
  return flat.sort((a, b) => a - b);
}

/** 升序物理坐标序列字典序比较：a < b 返回 -1。 */
function compareCoordSequences(model, selectedA, selectedB) {
  const a = flatCoordSequence(model, selectedA);
  const b = flatCoordSequence(model, selectedB);
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i += 1) {
    if (a[i] !== b[i]) return a[i] - b[i];
  }
  return a.length - b.length;
}

/**
 * 联合投影主入口。
 *
 * @param model buildModel 的产物（需带 scoreGrid，见 attachScoreGrid）
 * @param options.inherited  Set<identityId> 上一代选择
 * @param options.mutable    Set<identityId> 本代可改身份
 * @param options.requestLockOn Set<identityId> 请求级必选
 * @param options.scores     Map<identityId, number> 生效分数
 */
export function project(model, options = {}) {
  const inherited = options.inherited ?? new Set();
  const mutable = options.mutable ?? new Set(model.identityOrder);
  const requestLockOn = options.requestLockOn ?? new Set();
  const scores = options.scores ?? new Map(
    model.identityOrder.map((id) => [id, model.identities.get(id).baseScore]),
  );

  const forcedOn = new Set();
  const forcedOff = new Set();
  const onSource = new Map();

  for (const id of model.hardLocks.on) {
    forcedOn.add(id);
    onSource.set(id, SOURCE.HARD_ON);
  }
  for (const id of model.hardLocks.off) forcedOff.add(id);

  // 沿用上一代：未列入 mutable 的身份状态冻结
  for (const id of model.identityOrder) {
    if (mutable.has(id)) continue;
    if (inherited.has(id)) {
      if (forcedOff.has(id)) {
        return infeasible('frozen-commitment', [{
          type: 'frozen-on-conflicts-hard-off',
          identity: id,
          coords: model.identities.get(id).coords,
        }]);
      }
      if (!forcedOn.has(id)) {
        forcedOn.add(id);
        onSource.set(id, SOURCE.INHERITED);
      }
    } else {
      if (requestLockOn.has(id) || model.hardLocks.on.has(id)) {
        // 必选身份不在可改集合内但上一代未选：承诺无法建立
        return infeasible('frozen-commitment', [{
          type: 'required-identity-not-mutable',
          identity: id,
          coords: model.identities.get(id).coords,
          source: model.hardLocks.on.has(id) ? SOURCE.HARD_ON : SOURCE.REQUEST_LOCK_ON,
        }]);
      }
      forcedOff.add(id);
    }
  }

  for (const id of requestLockOn) {
    if (forcedOff.has(id)) {
      return infeasible('lock-conflict', [{
        type: 'request-on-conflicts-off',
        identity: id,
        coords: model.identities.get(id).coords,
        source: model.hardLocks.off.has(id) ? SOURCE.HARD_OFF : SOURCE.INHERITED,
      }]);
    }
    if (!forcedOn.has(id)) {
      forcedOn.add(id);
      onSource.set(id, SOURCE.REQUEST_LOCK_ON);
    }
  }

  // 强制选择在两个方向上的槽位占用与 2 槽容量边界
  const capacity = { forward: [], transpose: [] };
  const violations = [];
  for (const direction of ['forward', 'transpose']) {
    capacity[direction] = model.groups[direction].map((group, groupIndex) => {
      const occupants = [];
      for (const slot of group.slots) {
        if (!slot.pad && forcedOn.has(slot.identityId)) {
          occupants.push({
            coord: slot.coord,
            identity: slot.identityId,
            source: onSource.get(slot.identityId),
          });
        }
      }
      if (occupants.length > 2) {
        const releasable = occupants
          .filter((item) => item.source !== SOURCE.HARD_ON)
          .map((item) => ({
            coord: item.coord,
            identity: item.identity,
            source: item.source,
            releasableBy: item.source === SOURCE.REQUEST_LOCK_ON
              ? '释放请求 lockOn'
              : '把该槽加入 mutable 并允许改选',
          }));
        violations.push({
          type: 'group-capacity',
          direction,
          groupIndex,
          used: occupants.length,
          limit: 2,
          occupants,
          releaseHints: releasable.length
            ? releasable
            : [{ message: '占用者全部为硬锁 on，只能修改资料级 locks 才能释放' }],
        });
      }
      return 2 - occupants.length;
    });
  }
  if (violations.length) return infeasible('forced-capacity', violations);

  // 自由身份：既非强制选也非强制不选
  const free = model.identityOrder.filter(
    (id) => !forcedOn.has(id) && !forcedOff.has(id),
  );

  let best = null;
  const current = new Set(forcedOn);

  // 乐观上界（剩余正分求和），仅在严格小于当前最优时剪枝；
  // 等分时仍需继续搜索，因为字典序更小的解可能在后面。
  const positiveTail = new Array(free.length + 1).fill(0);
  for (let i = free.length - 1; i >= 0; i -= 1) {
    const s = scores.get(free[i]);
    positiveTail[i] = positiveTail[i + 1] + (s > 0 ? s : 0);
  }
  const baseScore = [...forcedOn].reduce((sum, id) => sum + scores.get(id), 0);

  // 同一身份可能在同一组里占多个槽，先按组聚合需求再判容量，避免重复读数
  const laneDemand = (id) => {
    const demand = new Map();
    for (const lane of model.identities.get(id).lanes) {
      const key = `${lane.direction}:${lane.groupIndex}`;
      demand.set(key, (demand.get(key) ?? 0) + 1);
    }
    return demand;
  };
  const canTake = (id) => {
    for (const [key, need] of laneDemand(id)) {
      const [direction, groupIndex] = key.split(':');
      if (capacity[direction][Number(groupIndex)] < need) return false;
    }
    return true;
  };
  const take = (id, delta) => {
    for (const lane of model.identities.get(id).lanes) {
      capacity[lane.direction][lane.groupIndex] += delta;
    }
  };

  const consider = (selected, score) => {
    if (best === null || score > best.score ||
        (score === best.score && compareCoordSequences(model, selected, best.selected) < 0)) {
      best = { score, selected: new Set(selected) };
    }
  };

  const dfs = (index, score) => {
    if (score + positiveTail[index] < (best?.score ?? -Infinity)) return;
    if (index === free.length) {
      consider(current, score);
      return;
    }
    const id = free[index];
    // 先不选，再选：分支顺序不影响最优性，字典序比较保证确定性
    dfs(index + 1, score);
    if (canTake(id)) {
      take(id, -1);
      current.add(id);
      dfs(index + 1, score + scores.get(id));
      current.delete(id);
      take(id, +1);
    }
  };
  dfs(0, baseScore);

  if (best === null) {
    return infeasible('no-completion', [{
      type: 'capacity-exhausted',
      message: '强制约束本身可满足，但不存在任何自由身份补全方案',
    }]);
  }

  return {
    feasible: true,
    selected: best.selected,
    score: best.score,
    mask: selectionToMask(model, best.selected),
    forcedOn,
    forcedOff,
    scores,
  };
}

function infeasible(reason, violations) {
  return {
    feasible: false,
    reason,
    violations,
    releaseHints: violations.flatMap((v) => v.releaseHints ?? []),
  };
}

/** 把 scene 的原始分数网格挂到模型上，供覆盖分计算使用。 */
export function attachScoreGrid(model, scene) {
  model.scoreGrid = scene.scores.map((row) => row.map(Number));
  return model;
}

/** 按交换资料中的一次 request 求解；request 为空数组时表示全量重投影。 */
export function solveRequest(model, scene, requestIndex) {
  const inherited = maskToSelection(model, scene.mask);
  const inheritedCheck = validateInheritedMask(model, inherited);
  if (!inheritedCheck.valid) {
    return infeasible('inherited-mask', inheritedCheck.violations);
  }
  const request = scene.requests?.[requestIndex];
  if (!request) {
    const scores = effectiveScores(model);
    return project(model, {
      inherited,
      mutable: new Set(model.identityOrder),
      scores,
    });
  }
  const mutable = coordsToIdentities(model, request.mutable ?? []);
  const requestLockOn = coordsToIdentities(model, request.lockOn ?? []);
  const scores = effectiveScores(model, request);
  return project(model, { inherited, mutable, requestLockOn, scores });
}
