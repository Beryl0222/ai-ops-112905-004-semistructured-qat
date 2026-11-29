// 交换资料归一化：
// 把 [行,列] 坐标、canonical 共享、forward/transpose 两组指令分组、
// 锁定与请求整理成统一的物理身份模型，供投影求解器与量化模块共用。

const keyOf = (coord) => `${coord[0]},${coord[1]}`;

class UnionFind {
  constructor() {
    this.parent = new Map();
  }
  add(key) {
    if (!this.parent.has(key)) this.parent.set(key, key);
  }
  find(key) {
    let root = key;
    while (this.parent.get(root) !== root) root = this.parent.get(root);
    let cursor = key;
    while (this.parent.get(cursor) !== cursor) {
      const next = this.parent.get(cursor);
      this.parent.set(cursor, root);
      cursor = next;
    }
    return root;
  }
  union(a, b) {
    const ra = this.find(a);
    const rb = this.find(b);
    if (ra !== rb) {
      // 确定性合并：字典序较小的键做根
      if (ra < rb) this.parent.set(rb, ra);
      else this.parent.set(ra, rb);
    }
  }
}

function assertShape(shape) {
  if (!Array.isArray(shape) || shape.length !== 2 ||
      !Number.isInteger(shape[0]) || !Number.isInteger(shape[1])) {
    throw new TypeError('shape 应为 [行数,列数]');
  }
}

/**
 * 构建物理身份模型。
 *
 * 返回结构：
 *  identities: Map<identityId, {
 *    id, coords(升序), score, value(float32), momentum(float32),
 *    lanes: [{direction, groupIndex, slotIndex, coord}]
 *  }>
 *  identityOrder: identityId 的确定性顺序（按最小坐标字典序）
 *  groups: { forward: [{slots:[{identityId|null, coord|null, pad}]}],
 *            transpose: 同结构 }
 *  coordIdentity: Map<坐标键, identityId>
 *  hardLocks: { on: Set<identityId>, off: Set<identityId> }
 */
export function buildModel(scene) {
  assertShape(scene.shape);
  const [rows, cols] = scene.shape;
  const inBounds = ([r, c]) =>
    r >= 0 && r < rows && c >= 0 && c < cols;

  const uf = new UnionFind();
  for (let r = 0; r < rows; r += 1) {
    for (let c = 0; c < cols; c += 1) uf.add(keyOf([r, c]));
  }
  for (const group of scene.canonical ?? []) {
    if (group.length < 2) continue;
    for (const coord of group) {
      if (!inBounds(coord)) throw new RangeError(`canonical 坐标越界：${keyOf(coord)}`);
    }
    const first = keyOf(group[0]);
    for (let i = 1; i < group.length; i += 1) uf.union(first, keyOf(group[i]));
  }

  // 坐标 -> 物理身份
  const coordIdentity = new Map();
  const identityMembers = new Map();
  for (let r = 0; r < rows; r += 1) {
    for (let c = 0; c < cols; c += 1) {
      const key = keyOf([r, c]);
      const root = uf.find(key);
      coordIdentity.set(key, root);
      if (!identityMembers.has(root)) identityMembers.set(root, []);
      identityMembers.get(root).push([r, c]);
    }
  }

  // 身份顺序：按成员中最小坐标的字典序，保证求解确定性
  const identityOrder = [...identityMembers.keys()].sort((a, b) => {
    const ca = identityMembers.get(a)[0];
    const cb = identityMembers.get(b)[0];
    return ca[0] - cb[0] || ca[1] - cb[1];
  });

  const identities = new Map();
  for (const id of identityOrder) {
    const coords = identityMembers.get(id)
      .map(([r, c]) => [r, c])
      .sort((a, b) => a[0] - b[0] || a[1] - b[1]);

    // 计分是各实际坐标分数相加；请求可按坐标覆盖分数
    let score = 0;
    let value = null;
    let momentum = null;
    for (const [r, c] of coords) {
      score += Number(scene.scores[r][c]);
      const v = Math.fround(scene.values[r][c]);
      const m = Math.fround(scene.momentum[r][c]);
      if (value === null) {
        value = v;
        momentum = m;
      } else if (Math.fround(value) !== v || Math.fround(momentum) !== m) {
        throw new TypeError(
          `canonical 共享的坐标 ${keyOf(coords[0])} 与 ${keyOf([r, c])} 的值或动量不一致`
        );
      }
    }
    identities.set(id, {
      id,
      coords,
      score,
      baseScore: score,
      value,
      momentum,
      lanes: [],
    });
  }

  // 两个方向的 4 槽分组；null 槽为补齐位置，不能选
  const groups = { forward: [], transpose: [] };
  for (const direction of ['forward', 'transpose']) {
    const table = scene[direction];
    if (!Array.isArray(table)) {
      throw new TypeError(`资料缺少 ${direction} 分组表`);
    }
    table.forEach((rawGroup, groupIndex) => {
      if (!Array.isArray(rawGroup) || rawGroup.length !== 4) {
        throw new TypeError(`${direction}[${groupIndex}] 必须是 4 个槽`);
      }
      const slots = rawGroup.map((cell, slotIndex) => {
        if (cell === null) return { identityId: null, coord: null, pad: true };
        if (!inBounds(cell)) {
          throw new RangeError(`${direction}[${groupIndex}][${slotIndex}] 坐标越界`);
        }
        return {
          identityId: coordIdentity.get(keyOf(cell)),
          coord: [cell[0], cell[1]],
          pad: false,
        };
      });
      groups[direction].push({ index: groupIndex, slots });
    });
  }

  // 登记每个身份在两个方向上占用的槽（同一身份可在一个组里出现多次）
  for (const direction of ['forward', 'transpose']) {
    groups[direction].forEach((group, groupIndex) => {
      group.slots.forEach((slot, slotIndex) => {
        if (slot.pad) return;
        identities.get(slot.identityId).lanes.push({
          direction,
          groupIndex,
          slotIndex,
          coord: slot.coord,
        });
      });
    });
  }

  // 硬性锁定（资料级，训练器无权释放）
  const hardLocks = { on: new Set(), off: new Set() };
  for (const coord of scene.locks?.on ?? []) {
    hardLocks.on.add(coordIdentity.get(keyOf(coord)));
  }
  for (const coord of scene.locks?.off ?? []) {
    hardLocks.off.add(coordIdentity.get(keyOf(coord)));
  }
  for (const id of hardLocks.on) {
    if (hardLocks.off.has(id)) {
      throw new TypeError(`物理身份 ${id} 同时被锁定为 on 与 off`);
    }
  }

  return {
    shape: [rows, cols],
    identities,
    identityOrder,
    groups,
    coordIdentity,
    hardLocks,
    keyOf,
  };
}

/** 把坐标数组转成身份 id 集合，重复坐标自动去重。 */
export function coordsToIdentities(model, coords) {
  const out = new Set();
  for (const coord of coords) out.add(model.coordIdentity.get(keyOf(coord)));
  return out;
}

/**
 * 代际掩码（交换格式为选中坐标列表 [[r,c],...]）转成身份选择集合。
 * 共享身份各坐标必须同选同不选。
 */
export function maskToSelection(model, mask) {
  if (!Array.isArray(mask)) throw new TypeError('掩码应为坐标列表');
  const selected = new Set();
  const stated = new Map();
  for (const entry of mask) {
    if (!Array.isArray(entry) || entry.length !== 2) {
      throw new TypeError('掩码条目应为 [行,列]');
    }
    const [r, c] = entry;
    const id = model.coordIdentity.get(keyOf([r, c]));
    if (id === undefined) throw new RangeError(`掩码坐标 [${r},${c}] 越界`);
    if (stated.has(id) && stated.get(id) !== 1) {
      throw new TypeError(`共享物理身份 ${id} 的掩码在不同坐标处不一致`);
    }
    stated.set(id, 1);
    selected.add(id);
  }
  // 未列出的身份状态为 0；若共享身份只有部分坐标被列出，同样判为不一致
  for (const [id, identity] of model.identities) {
    if (!selected.has(id)) continue;
    for (const coord of identity.coords) {
      if (!mask.some(([r, c]) => r === coord[0] && c === coord[1])) {
        throw new TypeError(`共享物理身份 ${id} 只有部分坐标出现在掩码中`);
      }
    }
  }
  return selected;
}

/** 身份选择集合还原为交换格式的选中坐标列表（按物理坐标升序）。 */
export function selectionToMask(model, selected) {
  const cols = model.shape[1];
  const coords = [];
  for (const id of selected) {
    for (const coord of model.identities.get(id).coords) coords.push(coord);
  }
  return coords
    .map(([r, c]) => [r, c])
    .sort((a, b) => (a[0] * cols + a[1]) - (b[0] * cols + b[1]));
}

/** 身份选择集合展开为二维 0/1 网格（仅用于展示与核对）。 */
export function selectionToDenseMask(model, selected) {
  const [rows, cols] = model.shape;
  const grid = Array.from({ length: rows }, () => Array(cols).fill(0));
  for (const id of selected) {
    for (const [r, c] of model.identities.get(id).coords) grid[r][c] = 1;
  }
  return grid;
}
