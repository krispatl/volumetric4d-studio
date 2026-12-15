// CPU-only benchmark on an actual export; this is not an end-to-end FPS claim.
import { readFileSync } from 'node:fs';
import { performance } from 'node:perf_hooks';
import { parseSpacetime, sortActivePrimitives } from '../src/viewer/spacetimeData.ts';

if (!process.argv[2]) throw new Error('Usage: node tests/benchmark-spacetime-sort.mjs scene.4dgs');
const file=readFileSync(process.argv[2]);
const { rows, count, duration }=parseSpacetime(file.buffer.slice(file.byteOffset,file.byteOffset+file.byteLength));
const order=new Uint32Array(count), depths=new Float32Array(count), view=[.2,.1,-.97];
const times=Array.from({length:120},(_,i)=>duration*i/120);
const results={};
function baseline(t) {
  for(let i=0;i<count;i++) {
    const b=i*28, dt=t-rows[b+26];
    depths[i]=view[0]*(rows[b]+rows[b+3]*dt)+view[1]*(rows[b+1]+rows[b+4]*dt)+view[2]*(rows[b+2]+rows[b+5]*dt);
  }
  order.sort((a,b)=>depths[a]-depths[b]);
  return count;
}
for(const [name, fn] of [['all_splats',baseline],['active_splats',t=>sortActivePrimitives(rows,t,view,order,depths)]]) {
  for(let i=0;i<count;i++) order[i]=i;
  times.slice(0,12).forEach(fn);
  const measurements=[], active=[];
  for(const t of times) {
    const start=performance.now(); active.push(fn(t)); measurements.push(performance.now()-start);
  }
  measurements.sort((a,b)=>a-b);
  results[name]={median_ms:measurements[60],p95_ms:measurements[114],mean_drawn:active.reduce((a,b)=>a+b)/active.length};
}
console.log(JSON.stringify({point_count:count,samples:times.length,results},null,2));
