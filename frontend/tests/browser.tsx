import React from 'react';
import {createRoot} from 'react-dom/client';
import {MemoryRouter} from 'react-router-dom';
import {SpacetimePlayer} from '../src/viewer/spacetimePlayer';
import {SpacetimePlayer as ClassicReference} from './classicReference';
import {Capture} from '../src/pages/Capture';

const results=document.querySelector('#results')!;
const say=(text:string)=>{results.textContent+='\n'+text;};
const check=(ok:unknown,text:string)=>{if(!ok) throw new Error(text); say('PASS '+text);};
function pixels(player: SpacetimePlayer | ClassicReference) {
  player.debugRenderFrame(); const gl=player.glContextForTest;
  const bytes=new Uint8Array(gl.drawingBufferWidth*gl.drawingBufferHeight*4);
  gl.readPixels(0,0,gl.drawingBufferWidth,gl.drawingBufferHeight,gl.RGBA,gl.UNSIGNED_BYTE,bytes);
  check(gl.getError()===gl.NO_ERROR,'WebGL draw has no errors'); return bytes;
}
const equal=(a:Uint8Array,b:Uint8Array)=>a.length===b.length && a.every((v,i)=>v===b[i]);
document.querySelector<HTMLButtonElement>('#render')!.onclick=async()=>{
  results.textContent='Rendering original and new shaders…';
  const host=document.querySelector('#renderers')!;
  const left=document.createElement('div'),right=document.createElement('div');
  for(const el of [left,right]) {el.style.cssText='width:500px;height:400px;position:relative';host.append(el);}
  const old=new ClassicReference(left,()=>{}), next=new SpacetimePlayer(right,()=>{});
  try {
    const base='http://127.0.0.1:8000/sessions/69487c891c9a/export/';
    const manifest=await (await fetch(base+'manifest.json')).json(), binary=await (await fetch(base+'scene.4dgs')).arrayBuffer();
    old.loadBinary(manifest,binary); next.loadBinary(manifest,binary);
    old.pause();next.pause(); old.setTime(.8);next.setTime(.8);
    const classic=pixels(old), fresh=pixels(next);
    check(classic.some(v=>v>0),'Reference image contains rendered splats');
    check(equal(classic,fresh),'Classic is pixel-identical to the pre-milestone renderer');
    for(const effect of ['fine','dust','echo'] as const) {
      next.setEffect({version:1,effect,strength:.8});
      const begin=performance.now(), changed=pixels(next);
      check(!equal(classic,changed),effect+' changes the rendered image ('+(performance.now()-begin).toFixed(1)+' ms including readback)');
      next.setEffect({version:1,effect,strength:0});
      check(equal(classic,pixels(next)),effect+' strength zero restores exact Classic pixels');
    }
    next.setEffect({version:1,effect:'echo',strength:.7});
    const png=await next.export4kPng(), image=await createImageBitmap(png);
    check(image.width===3840 && image.height===2160,'Echo PNG is rendered at 3840 × 2160'); image.close();
    next.setEffect({version:1,effect:'classic',strength:.65});
    check(equal(classic,pixels(next)),'Classic survives effects and 4K export without changing model or camera');
    say('RENDERER REGRESSION COMPLETE');
  } catch(e) {say('FAIL '+String(e));}
  finally {old.dispose();next.dispose();left.remove();right.remove();}
};

function waitFor(test:()=>unknown,limit=5000):Promise<void> {
  return new Promise((resolve,reject)=>{const start=performance.now();const timer=setInterval(()=>{
    if(test()) {clearInterval(timer);resolve();} else if(performance.now()-start>limit) {clearInterval(timer);reject(new Error('UI transition timeout'));}
  },30);});
}
document.querySelector<HTMLButtonElement>('#capture')!.onclick=async()=>{
  results.textContent='Synthetic camera test…';
  const host=document.querySelector('#capture-root')!, root=createRoot(host);
  const media=navigator.mediaDevices;
  const originalGet=media.getUserMedia.bind(media), originalDevices=media.enumerateDevices.bind(media);
  const canvas=document.createElement('canvas');canvas.width=640;canvas.height=360;
  const context=canvas.getContext('2d')!;
  const timer=setInterval(()=>{context.fillStyle='#182735';context.fillRect(0,0,640,360);context.fillStyle='#efa98d';
    context.fillRect(250+Math.sin(performance.now()/300)*80,80,60,200);},30);
  const streams:MediaStream[]=[];
  media.getUserMedia=async()=>{const s=canvas.captureStream(30);streams.push(s);return s;};
  media.enumerateDevices=async()=>[];
  const button=(text:string)=>Array.from(host.querySelectorAll('button')).find(b=>b.textContent?.includes(text));
  try {
    root.render(<MemoryRouter><Capture/></MemoryRouter>);
    await waitFor(()=>button('Enable camera'));button('Enable camera')!.click();
    await waitFor(()=>button('Record take'));button('Record take')!.click();
    await waitFor(()=>host.textContent?.includes('REC 1'),4000);button('Stop & review')!.click();
    await waitFor(()=>button('Reconstruct selected range'),5000);
    const video=host.querySelector<HTMLVideoElement>('[aria-label="Review video"]')!;
    await waitFor(()=>video.readyState>=2);
    check(video.videoWidth===640 && video.videoHeight===360,'Real MediaRecorder take is decodable in review');
    check(button('Reconstruct selected range')!.disabled,'Fidelity requires explicit subject selection');
    const picker=host.querySelector<HTMLCanvasElement>('[aria-label="Choose performer on first frame"]')!;
    await waitFor(()=>picker.clientWidth>0);
    const bounds=picker.getBoundingClientRect();
    picker.dispatchEvent(new MouseEvent('click',{bubbles:true,clientX:bounds.left+bounds.width*.5,clientY:bounds.top+bounds.height*.5}));
    await waitFor(()=>!button('Reconstruct selected range')!.disabled);
    check(host.textContent?.includes('Performer selected'),'Decoded frame selection enables explicit reconstruction');
    picker.dispatchEvent(new KeyboardEvent('keydown',{key:'ArrowRight',bubbles:true}));
    await waitFor(()=>button('Reconstruct selected range')!.disabled);
    picker.dispatchEvent(new KeyboardEvent('keydown',{key:'Enter',bubbles:true}));
    await waitFor(()=>!button('Reconstruct selected range')!.disabled);
    check(host.textContent?.includes('Performer selected'),'Keyboard cursor changes require explicit reconfirmation');
    check(streams.every(s=>s.getTracks().every(t=>t.readyState==='ended')),'Camera tracks released after stop');
    check(!host.textContent?.includes('Uploading'),'Recording never auto-uploads');
    button('Discard take')!.click();await waitFor(()=>button('Enable camera'));
    check(!host.querySelector('[aria-label="Review video"]'),'Discard returns to a clean capture state');
    media.getUserMedia=async()=>{throw new DOMException('test denial','NotAllowedError');};
    button('Enable camera')!.click();await waitFor(()=>host.querySelector('[role="alert"]'));
    check(host.textContent?.includes('permission was denied'),'Permission denial gives an actionable recovery message');
    let resolveCamera:(s:MediaStream)=>void=()=>{};
    media.getUserMedia=()=>new Promise(resolve=>{resolveCamera=resolve;});
    button('Enable camera')!.click();await waitFor(()=>button('Cancel camera request'));
    button('Cancel camera request')!.click();
    const late=canvas.captureStream(30);streams.push(late);resolveCamera(late);
    await waitFor(()=>late.getTracks().every(t=>t.readyState==='ended'));
    check(!!button('Enable camera'),'Late permission result cannot reopen a cancelled camera');
    media.getUserMedia=async()=>{const s=canvas.captureStream(30);streams.push(s);return s;};
    button('Enable camera')!.click();await waitFor(()=>button('Record take'));
    button('Record take')!.click();
    await waitFor(()=>button('Reconstruct selected range'),24000);
    check(streams.every(s=>s.getTracks().every(t=>t.readyState==='ended')),'20-second automatic stop releases the camera and enters review');
    check(Number(host.querySelector<HTMLInputElement>('[aria-label="Duration seconds"]')!.value)<=20,'Auto-stopped take respects the processing cap');
    button('Discard take')!.click();await waitFor(()=>button('Enable camera'));
    button('Enable camera')!.click();await waitFor(()=>button('Record take'));
    button('Record take')!.click();await waitFor(()=>button('Stop & review'));
    root.unmount();
    check(streams.every(s=>s.getTracks().every(t=>t.readyState==='ended')),'Navigating away mid-recording releases all camera tracks');
    say('CAPTURE REGRESSION COMPLETE');
  }catch(e){say('FAIL '+String(e));}
  finally{root.unmount();clearInterval(timer);streams.forEach(s=>s.getTracks().forEach(t=>t.stop()));media.getUserMedia=originalGet;media.enumerateDevices=originalDevices;}
};
