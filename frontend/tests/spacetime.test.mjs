import { test } from 'node:test';
import assert from 'node:assert/strict';
import { parseSpacetime, evaluatePrimitive, sortActivePrimitives } from '../src/viewer/spacetimeData.ts';

function fixture() {
  const buffer = new ArrayBuffer(32 + 112), view = new DataView(buffer);
  new Uint8Array(buffer, 0, 8).set(new TextEncoder().encode('V4DGS001'));
  [1, 1, 1, 28].forEach((v, i) => view.setUint32(8+4*i, v, true));
  view.setFloat32(24, 12, true); view.setFloat32(28, 2, true);
  const row = new Float32Array(buffer, 32);
  row.set([1, 2, 3, 2, -1, .5]); row[9] = 1;
  row.set([.1, .2, .3], 10); row.set([.4, .5, .6], 13);
  row[25] = .8; row[26] = 1; row[27] = .5;
  return buffer;
}

test('native binary preserves arbitrary-time position and temporal opacity', () => {
  const data = parseSpacetime(fixture());
  assert.equal(data.count, 1);
  assert.equal(data.fps, 12);
  const evaluated = evaluatePrimitive(data.rows, 0, 1.125);
  assert.deepEqual(evaluated.position, [1.25, 1.875, 3.0625]);
  assert.ok(Math.abs(evaluated.opacity - .8*Math.exp(-.5*(.125/.5)**2)) < 1e-7);
});

test('SH1 uses the same camera-direction convention as the trainer', () => {
  const data = parseSpacetime(fixture()); data.rows[16] = 1;
  const value = evaluatePrimitive(data.rows, 0, 1, [1, 3, 3]);
  assert.ok(Math.abs(value.color[0] - (.4+.4886025119)) < 1e-7);
});

test('rejects truncated, trailing, non-finite and invalid covariance data', () => {
  assert.throws(() => parseSpacetime(fixture().slice(0, -4)), /size/);
  assert.throws(() => parseSpacetime(new ArrayBuffer(12)), /Truncated/);
  for (const [index, value] of [[10, 0], [27, -1], [9, 0], [25, 2], [0, NaN]]) {
    const buffer = fixture(); new Float32Array(buffer, 32)[index] = value;
    assert.throws(() => parseSpacetime(buffer));
  }
});

test('temporal culling preserves active depth order and reactivates later splats', () => {
  const row=parseSpacetime(fixture()).rows, rows=new Float32Array(28*3);
  for(let i=0;i<3;i++) rows.set(row,i*28);
  rows[2]=2; rows[28+2]=4; rows[56+26]=8;
  const order=new Uint32Array(3), depths=new Float32Array(3);
  assert.equal(sortActivePrimitives(rows,1,[0,0,-1],order,depths),2);
  assert.deepEqual(Array.from(order.subarray(0,2)),[1,0]);
  assert.equal(sortActivePrimitives(rows,8,[0,0,-1],order,depths),1);
  assert.equal(order[0],2);
});
