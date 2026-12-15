import {test} from 'node:test';
import assert from 'node:assert/strict';
import {alignmentProblem} from '../src/capture/multiAlignment.ts';
const cameras=[{id:'front',label:'Front',state:'ready',duration_seconds:5},{id:'side',label:'Side',state:'ready',duration_seconds:6}];
test('synchronized range uses each source marker rather than assuming identical starts',()=>{
  assert.equal(alignmentProblem(cameras,{front:1,side:2},0,4),null);
  assert.match(alignmentProblem(cameras,{front:1,side:3},0,4),/Side/);
});
test('alignment rejects missing, invalid and unfinished camera inputs',()=>{
  for(const marks of [{},{front:0},{front:NaN,side:0},{front:-1,side:0}])assert.ok(alignmentProblem(cameras,marks,0,1));
  assert.ok(alignmentProblem([{...cameras[0],state:'uploading'}],{front:0},0,1));
  assert.ok(alignmentProblem(cameras,{front:0,side:0},Infinity,1));
  assert.ok(alignmentProblem(cameras,{front:0,side:0},0,21));
});
