export interface SubjectPoint { x: number; y: number }

/** The picker canvas has no letterboxing: coordinates map to the decoded frame. */
export function subjectAt(clientX: number, clientY: number, rect: {left:number;top:number;width:number;height:number}): SubjectPoint | null {
  if (![clientX,clientY,rect.left,rect.top,rect.width,rect.height].every(Number.isFinite) || rect.width<=0 || rect.height<=0) return null;
  const x=(clientX-rect.left)/rect.width, y=(clientY-rect.top)/rect.height;
  return x<0 || x>1 || y<0 || y>1 ? null : {x,y};
}
