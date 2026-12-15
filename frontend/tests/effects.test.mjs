import { test } from 'node:test';
import assert from 'node:assert/strict';
import { normalizeRecipe, DEFAULT_RECIPE, sortEffectPrimitives, dustKeep, sampleTime, sampleWeight } from '../src/viewer/effects.ts';
import { sortActivePrimitives } from '../src/viewer/spacetimeData.ts';
import { fileProblem, rangeProblem, recordingMime, cameraProblem } from '../src/capture/media.ts';

function rows(n=100) {
  const result=new Float32Array(n*28);
  for(let i=0;i<n;i++) {const b=i*28; result[b]=i*.01; result[b+2]=i*.03;
    result[b+5]=i%2 ? 1 : -1; result[b+25]=.8; result[b+26]=1; result[b+27]=.7;}
  return result;
}
test('recipes validate version, effect and bounded finite strength',()=>{
  for(const bad of [null,{},[],{version:2,effect:'fine'}, {version:1,effect:'bogus'}]) assert.deepEqual(normalizeRecipe(bad),DEFAULT_RECIPE);
  assert.equal(normalizeRecipe({version:1,effect:'fine',strength:100}).strength,1);
  assert.equal(normalizeRecipe({version:1,effect:'fine',strength:NaN}).strength,.65);
});
test('fine retains the exact active depth order; input model stays immutable',()=>{
  const r=rows(), copy=r.slice(), a=new Uint32Array(300), b=new Uint32Array(300), d=new Float32Array(300);
  const n=sortActivePrimitives(r,1,[0,0,-1],a,d);
  assert.equal(sortEffectPrimitives(r,1,[0,0,-1],{version:1,effect:'fine',strength:.65},b,d),n);
  assert.deepEqual(a,b); assert.deepEqual(r,copy);
});
test('echo sorts layers together using each delayed position and rejects history before zero',()=>{
  const r=rows(2), order=new Uint32Array(6), depths=new Float32Array(6), recipe={version:1,effect:'echo',strength:1};
  assert.equal(sortEffectPrimitives(r,0,[0,0,-1],recipe,order,depths),2);
  const n=sortEffectPrimitives(r,1,[0,0,-1],recipe,order,depths);
  assert.equal(n,6);
  for(let i=1;i<n;i++) assert.ok(depths[order[i-1]]<=depths[order[i]]);
  assert.notDeepEqual(Array.from(order),[0,1,2,3,4,5]);
  assert.equal(sampleWeight(0,1),1); assert.equal(sampleTime(1,2,1),.19999999999999996);
});
test('dust membership is deterministic, bounded, stable across time',()=>{
  const indices=Array.from({length:10000},(_,i)=>i);
  const keep=indices.filter(i=>dustKeep(i,.8));
  assert.ok(keep.length>3200 && keep.length<4000);
  assert.deepEqual(keep,indices.filter(i=>dustKeep(i,.8)));
  assert.ok(indices.every(i=>dustKeep(i,0)));
});
test('upload and trim guards reject empty, oversize, unsupported and non-finite input',()=>{
  assert.equal(fileProblem({name:'clip.MP4',size:10}),null);
  for(const file of [{name:'x.mp4',size:0},{name:'x.mp4',size:2**31},{name:'x.txt',size:1}]) assert.ok(fileProblem(file));
  assert.equal(rangeProblem(1,3,10),null);
  for(const args of [[-1,3,10],[NaN,3,10],[0,Infinity,null],[0,21,30],[9,3,10],[0,.1,null]]) assert.ok(rangeProblem(...args));
});
test('recorder MIME fallback and camera failures stay actionable',()=>{
  assert.equal(recordingMime(t=>t==='video/mp4'),'video/mp4');
  assert.equal(recordingMime(()=>false),undefined);
  assert.match(cameraProblem(new DOMException('denied','NotAllowedError')),/permission/);
  assert.match(cameraProblem(new DOMException('busy','NotReadableError')),/busy/);
});
