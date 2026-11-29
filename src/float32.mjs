// float32 数值口径：交换资料中的 values 是 float32 输入，
// 训练器与两份固件之间的所有实数值运算都按 IEEE-754 binary32 口径进行。

const f32 = Math.fround;

export { f32 };

/**
 * 舍入到最近、等距取偶（roundTiesToEven），结果为整数。
 * 入参先收敛到 float32，再做整数舍入，避免双精度尾数制造伪半整数。
 */
export function roundTiesToEven(value) {
  const x = f32(value);
  if (!Number.isFinite(x)) {
    throw new RangeError('只能对有限数值做整数舍入');
  }
  const floor = Math.floor(x);
  const diff = f32(x - floor);
  if (diff < 0.5) return floor;
  if (diff > 0.5) return floor + 1;
  // 恰在两个整数正中：取偶数
  return floor % 2 === 0 ? floor : floor + 1;
}

/** 标量 float32 乘加：a + b*c，每一步都按 binary32 收敛。 */
export function fma32(a, b, c) {
  return f32(f32(a) + f32(f32(b) * f32(c)));
}

/** 两个等长 float32 序列逐项相加（用于交叉核对两条解包路径）。 */
export function add32(left, right) {
  if (left.length !== right.length) {
    throw new RangeError('两个序列长度不一致，无法逐项相加');
  }
  return left.map((value, index) => f32(value + right[index]));
}

export function zeros32(length) {
  return Array.from({ length }, () => f32(0));
}
