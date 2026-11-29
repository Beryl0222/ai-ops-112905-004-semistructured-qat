// 端侧算子：两种固件各自按自己的打包格式读取同一组权重。
//
// forward 固件做乘和 y = W x（按 forward 分组表的物理槽读取）；
// transpose 固件做输入伴随 dx = Wᵀ cotangent（按 transpose 分组表读取）。
// 两条路径都直接遍历打包槽做 float32 乘加，不把任一方向展开成全长稠密矩阵；
// 稠密参考仅供训练侧离线核对使用。

import { f32, fma32, zeros32 } from './float32.mjs';

function checkVector(model, vector, name) {
  const width = model.shape[1];
  if (!Array.isArray(vector) || vector.length !== width) {
    throw new RangeError(`${name} 长度应为 ${width}`);
  }
  return vector.map((v) => f32(v));
}

/** 乘和：消费 forward 制品，输出长度 = 行数。 */
export function forwardMatmul(forwardArtifact, model, x) {
  const input = checkVector(model, x, '输入 x');
  const [rows] = model.shape;
  const y = zeros32(rows);
  for (const group of forwardArtifact.groups) {
    for (const slot of group.slots) {
      if (slot.pad) continue;
      const [r, c] = slot.coord;
      y[r] = fma32(y[r], slot.value, input[c]);
    }
  }
  return y;
}

/** 输入伴随：消费 transpose 制品，dx = Wᵀ cotangent，输出长度 = 列数。 */
export function inputAdjoint(transposeArtifact, model, cotangent) {
  const cot = checkVector(model, cotangent, 'cotangent');
  const [, cols] = model.shape;
  const dx = zeros32(cols);
  for (const group of transposeArtifact.groups) {
    for (const slot of group.slots) {
      if (slot.pad) continue;
      const [r, c] = slot.coord;
      dx[c] = fma32(dx[c], slot.value, cot[r]);
    }
  }
  return dx;
}

/** 稠密参考：从打包槽流式重建一份稠密矩阵（仅供核对，不与另一方向同时持有）。 */
function denseFromArtifact(artifact, rows, cols) {
  const matrix = Array.from({ length: rows }, () => zeros32(cols));
  for (const group of artifact.groups) {
    for (const slot of group.slots) {
      if (slot.pad) continue;
      const [r, c] = slot.coord;
      matrix[r][c] = f32(slot.value);
    }
  }
  return matrix;
}

export function denseForwardReference(forwardArtifact, model, x) {
  const input = checkVector(model, x, '输入 x');
  const [rows, cols] = model.shape;
  const dense = denseFromArtifact(forwardArtifact, rows, cols);
  const y = zeros32(rows);
  for (let r = 0; r < rows; r += 1) {
    let acc = f32(0);
    for (let c = 0; c < cols; c += 1) acc = fma32(acc, dense[r][c], input[c]);
    y[r] = acc;
  }
  return y;
}

export function denseAdjointReference(transposeArtifact, model, cotangent) {
  const cot = checkVector(model, cotangent, 'cotangent');
  const [rows, cols] = model.shape;
  const dense = denseFromArtifact(transposeArtifact, rows, cols);
  const dx = zeros32(cols);
  for (let c = 0; c < cols; c += 1) {
    let acc = f32(0);
    for (let r = 0; r < rows; r += 1) acc = fma32(acc, dense[r][c], cot[r]);
    dx[c] = acc;
  }
  return dx;
}

/**
 * 用同一组输入跑两个方向并与稠密参考核对。
 * 返回两条路径的结果与一致性结论；整个过程不构造第二份全长矩阵。
 */
export function runBothDirections(artifacts, model, inputs) {
  const ySparse = forwardMatmul(artifacts.forward, model, inputs.x);
  const yDense = denseForwardReference(artifacts.forward, model, inputs.x);
  const dxSparse = inputAdjoint(artifacts.transpose, model, inputs.cotangent);
  const dxDense = denseAdjointReference(artifacts.transpose, model, inputs.cotangent);
  const same = (a, b) => a.every((v, i) => f32(v) === f32(b[i]));
  return {
    y: ySparse,
    inputAdjoint: dxSparse,
    forwardMatchesDense: same(ySparse, yDense),
    adjointMatchesDense: same(dxSparse, dxDense),
  };
}
