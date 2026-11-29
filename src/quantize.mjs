// 量化与双向固件打包。
//
// 共同 codeScale，码为舍入到最近、等距取偶的有符号整码；
// forwardBits / transposeBits 给出各自有符号码的位宽，超出范围的真实参数不可交割。
// 打包顺序严格按资料中分组表的物理槽顺序，未用编码槽用空位（pad）填齐两个编码槽。
// 补齐槽与真实零值身份不同：真实零值带 coord/identity，pad 两者皆无。

import { f32, roundTiesToEven } from './float32.mjs';

export function codeRange(bits) {
  if (!Number.isInteger(bits) || bits < 2 || bits > 32) {
    throw new RangeError(`不支持的码位宽：${bits}`);
  }
  const min = -(2 ** (bits - 1));
  const max = 2 ** (bits - 1) - 1;
  return { min, max };
}

/** float32 物理值 -> 有符号整码（roundTiesToEven）。 */
export function encodeCode(value, codeScale) {
  const scaled = f32(f32(value) / f32(codeScale));
  return roundTiesToEven(scaled);
}

/** 有符号整码 -> float32 物理值。 */
export function decodeCode(code, codeScale) {
  return f32(f32(code) * f32(codeScale));
}

/**
 * 打包一个方向。
 *
 * @returns { artifact, overflow[] }
 * artifact.groups[i].slots 为长度 2 的编码槽，元素：
 *   { pad:true } 或 { pad:false, identity, coord, code, value }
 */
export function packDirection(model, selected, direction, bits, codeScale) {
  const { min, max } = codeRange(bits);
  const artifact = {
    direction,
    bits,
    codeScale: f32(codeScale),
    groups: [],
  };
  const overflow = [];

  for (const group of model.groups[direction]) {
    const entries = [];
    for (const slot of group.slots) {
      if (slot.pad || !selected.has(slot.identityId)) continue;
      const identity = model.identities.get(slot.identityId);
      const code = encodeCode(identity.value, codeScale);
      if (code < min || code > max) {
        overflow.push({
          direction,
          groupIndex: group.index,
          coord: slot.coord,
          identity: slot.identityId,
          value: identity.value,
          code,
          min,
          max,
        });
      }
      entries.push({
        pad: false,
        identity: slot.identityId,
        coord: slot.coord,
        code,
        value: decodeCode(code, codeScale),
      });
    }
    if (entries.length > 2) {
      throw new Error(`${direction} 组 ${group.index} 选中 ${entries.length} 槽，超过 2 槽容量`);
    }
    while (entries.length < 2) entries.push({ pad: true });
    artifact.groups.push({ index: group.index, slots: entries });
  }
  return { artifact, overflow };
}

/**
 * 生成一整代双向制品。
 * 任一位宽方向出现溢出即拒绝交割，返回 { deliverable:false, overflow }。
 */
export function buildArtifacts(model, selected, codes) {
  const scale = f32(codes.codeScale);
  const result = {
    codeScale: scale,
    forward: null,
    transpose: null,
    overflow: [],
    deliverable: false,
  };
  const fwd = packDirection(model, selected, 'forward', codes.forwardBits, scale);
  const trn = packDirection(model, selected, 'transpose', codes.transposeBits, scale);
  result.forward = fwd.artifact;
  result.transpose = trn.artifact;
  result.overflow = [...fwd.overflow, ...trn.overflow];
  result.deliverable = result.overflow.length === 0;
  return result;
}

/**
 * 解包一个方向，返回按 [行,列] 平铺的稀疏矩阵视图（不构造全长稠密副本）。
 * 仅记录非补齐槽；调用方可按 coord 取值。
 */
export function unpack(artifact) {
  const cells = [];
  for (const group of artifact.groups) {
    for (const slot of group.slots) {
      if (slot.pad) continue;
      cells.push({
        coord: slot.coord,
        identity: slot.identity,
        code: slot.code,
        value: f32(slot.value),
      });
    }
  }
  return cells;
}

/**
 * 交叉核对：两种固件格式解包后，同一物理身份必须对应相同物理值；
 * 同时返回每个身份的码对，便于交割清单核对。
 */
export function crossCheck(forwardArtifact, transposeArtifact) {
  const byIdentity = new Map();
  const report = { matches: true, mismatches: [], pairs: [] };
  for (const cell of unpack(forwardArtifact)) {
    byIdentity.set(cell.identity, {
      coord: cell.coord,
      forwardCode: cell.code,
      forwardValue: cell.value,
    });
  }
  for (const cell of unpack(transposeArtifact)) {
    const fwd = byIdentity.get(cell.identity);
    if (!fwd) {
      report.matches = false;
      report.mismatches.push({ identity: cell.identity, reason: 'transpose 有而 forward 无' });
      continue;
    }
    const pair = {
      identity: cell.identity,
      coord: cell.coord,
      forwardCode: fwd.forwardCode,
      transposeCode: cell.code,
      sharedValue: cell.value,
    };
    report.pairs.push(pair);
    if (f32(fwd.forwardValue) !== f32(cell.value)) {
      report.matches = false;
      report.mismatches.push({ ...pair, reason: '解包物理值不一致' });
    }
  }
  return report;
}
