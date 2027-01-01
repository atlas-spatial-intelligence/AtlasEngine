// Ignore isolated returns when framing a scan. All vertices still render and export.
export function viewBounds(positions: ArrayLike<number>, axis: number, tail = 0.01) {
  const sample = []
  const step = 3 * Math.max(1, Math.ceil(positions.length / (8192 * 3)))
  for (let i = axis; i < positions.length; i += step) sample.push(positions[i])
  sample.sort((a, b) => a - b)
  const trim = Math.floor(sample.length * tail)
  return [sample[trim], sample[sample.length - trim - 1]]
}
