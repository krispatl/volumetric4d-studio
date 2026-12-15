/** Validate export responses before offering a downloadable ZIP. */
export async function fetchUnityPackage(url:string,signal:AbortSignal):Promise<Blob>{
  const response=await fetch(url,{signal});
  if(!response.ok){
    let detail=`Unity export failed (HTTP ${response.status})`;
    try{const body:unknown=await response.json();if(body&&typeof body==='object'&&'detail' in body&&typeof body.detail==='string')detail=body.detail;}catch{/* non-JSON server errors */}
    throw new Error(detail);
  }
  if(!response.headers.get('content-type')?.startsWith('application/zip'))throw new Error('Server did not return a Unity ZIP');
  return response.blob();
}
