import {test} from 'node:test';
import assert from 'node:assert/strict';
import {fetchUnityPackage} from '../src/api/unityExport.ts';

test('Unity export returns real ZIP blobs and propagates cancellation',async t=>{
  const controller=new AbortController();
  t.mock.method(globalThis,'fetch',async (url,options)=>{
    assert.equal(url,'/capture.zip');assert.equal(options.signal,controller.signal);
    return new Response(new Uint8Array([80,75,3,4]),{headers:{'Content-Type':'application/zip'}});
  });
  assert.equal((await fetchUnityPackage('/capture.zip',controller.signal)).size,4);
});

test('Unity export reports API and non-JSON errors instead of fake download',async t=>{
  const mock=t.mock.method(globalThis,'fetch',async()=>new Response('{"detail":"Capture is processing"}',{status:409}));
  await assert.rejects(fetchUnityPackage('/x',new AbortController().signal),/Capture is processing/);
  mock.mock.mockImplementation(async()=>new Response('<html>Not found</html>',{status:404}));
  await assert.rejects(fetchUnityPackage('/x',new AbortController().signal),/HTTP 404/);
  mock.mock.mockImplementation(async()=>new Response('{}',{headers:{'Content-Type':'application/json'}}));
  await assert.rejects(fetchUnityPackage('/x',new AbortController().signal),/did not return a Unity ZIP/);
});
