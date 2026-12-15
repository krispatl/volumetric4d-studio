import type {Angle} from './multicam';

export function alignmentProblem(cameras:Angle[],marks:Record<string,number>,start:number,duration:number):string|null {
  if(!Number.isFinite(start)||start<0||!Number.isFinite(duration)||duration<.5||duration>20)return 'Choose 0.5–20 seconds after the sync marker.';
  if(!cameras.length)return 'Add at least one camera.';
  for(const c of cameras){
    const mark=marks[c.id];
    if(c.state!=='ready')return 'Wait for every camera upload to finish.';
    if(!Number.isFinite(mark)||mark<0)return `Set the same clap/flash marker for ${c.label}.`;
    if(mark+start+duration>(c.duration_seconds??0)+.001)return `The selected range runs past the end of ${c.label}.`;
  }
  return null;
}
