export const MAX_CLIP_SECONDS = 20;
export const MAX_VIDEO_BYTES = 1024 ** 3;

export function fileProblem(file: {name: string; size: number}) {
  if (!file.size) return "This video is empty.";
  if (file.size > MAX_VIDEO_BYTES) return "Choose a video smaller than 1 GB.";
  if (!/\.(mp4|webm|mov|mkv|avi|m4v)$/i.test(file.name)) return "Choose MP4, WebM, MOV, MKV, AVI or M4V video.";
  return null;
}
export function rangeProblem(start: number, duration: number, sourceDuration: number | null) {
  if (!Number.isFinite(start) || start < 0 || !Number.isFinite(duration) || duration < .5 || duration > MAX_CLIP_SECONDS)
    return "Select 0.5–20 seconds, with a start time of zero or later.";
  if (sourceDuration !== null && start + duration > sourceDuration + .05) return "The selected range extends beyond the video.";
  return null;
}
export function recordingMime(isSupported: (type: string) => boolean) {
  return ["video/webm;codecs=vp9", "video/webm;codecs=vp8", "video/webm", "video/mp4"].find(isSupported);
}
export function cameraProblem(error: unknown) {
  const name = error instanceof Error ? error.name : "";
  if (name === "NotAllowedError") return "Camera permission was denied. Allow camera access in your browser, or choose a video.";
  if (name === "NotFoundError") return "No camera was found. Connect one or choose a video.";
  if (name === "NotReadableError") return "The camera is busy or unavailable. Close other camera apps and try again.";
  return `Could not open the camera: ${String(error)}`;
}
