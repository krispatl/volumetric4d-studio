import { API_BASE } from '../api/client';

export interface Angle {
  id: string; state: 'uploading'|'ready'; label?: string; filename?: string;
  width?: number; height?: number; duration_seconds?: number; fps?: number;
}
export interface MultiTake {
  id: string; name: string; revision: number; cameras: Angle[];
  settings: {start_seconds?: number; duration_seconds?: number; sync_marks?: Record<string,number>; calibration?: unknown;
    calibration_audit?: {passed:boolean;method:string;cameras:Record<string,{rms_px:number;held_out_p95_px:number;stereo_held_out_p95_px?:number}>}};
  joint_reconstruction_available: boolean;
}
const uploadTokens=new WeakMap<File,string>();
function uploadToken(file:File){
  let token=uploadTokens.get(file);
  if(!token){token=crypto.randomUUID().replaceAll('-','').slice(0,12);uploadTokens.set(file,token);}
  return token;
}
async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response=await fetch(`${API_BASE}/multicam${path}`,init);
  const result=await response.json();
  if(!response.ok)throw new Error(typeof result.detail==='string'?result.detail:`Request failed (${response.status})`);
  return result as T;
}
export const multicam={
  list:()=>request<MultiTake[]>('/takes'),
  get:(id:string)=>request<MultiTake>(`/takes/${id}`),
  create:(name:string)=>request<MultiTake>('/takes',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({name})}),
  upload:(id:string,file:File,label:string,signal?:AbortSignal)=>request<MultiTake>(
    `/takes/${id}/upload?filename=${encodeURIComponent(file.name)}&label=${encodeURIComponent(label)}&upload_id=${uploadToken(file)}`,
    {method:'POST',body:file,headers:{'Content-Type':'application/octet-stream'},signal}),
  save:(take:MultiTake,marks:Record<string,number>,start:number,duration:number,calibration:unknown)=>request<MultiTake>(`/takes/${take.id}/alignment`,{
    method:'PUT',headers:{'Content-Type':'application/json'},body:JSON.stringify({revision:take.revision,sync_marks:marks,
      start_seconds:start,duration_seconds:duration,calibration:calibration??null})}),
  video:(take:string,camera:string)=>`${API_BASE}/multicam/takes/${take}/cameras/${camera}/video`,
  manifest:(id:string)=>`${API_BASE}/multicam/takes/${id}/manifest`,
  board:()=>`${API_BASE}/multicam/calibration/board.png`,
  calibrate:(take:MultiTake,square:number)=>request<MultiTake>(`/takes/${take.id}/calibrate`,{
    method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({revision:take.revision,square_mm:square})}),
  applyCalibration:(take:MultiTake,source:string,mapping:Record<string,string>,unchanged:boolean)=>request<MultiTake>(`/takes/${take.id}/apply-calibration`,{
    method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({revision:take.revision,source_take:source,camera_map:mapping,setup_unchanged:unchanged})}),
  reconstruct:(take:MultiTake,subjects:Record<string,{x:number;y:number}>,confirmed:boolean,budget:number)=>request<{session_id:string;status:string;reused:boolean}>(`/takes/${take.id}/reconstruct`,{
    method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({revision:take.revision,subjects,setup_and_sync_confirmed:confirmed,point_budget:budget})}),
};
