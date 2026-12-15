import { GaussianPlayer } from "./viewer/gaussianPlayer";
import { generateSyntheticV2 } from "./viewer/syntheticV2";

// Real fps measurement harness for GaussianPlayer's real per-frame depth
// sort + real anisotropic-covariance shader, against synthetic v2 test
// data (the real backend export isn't ready yet in this parallel
// integration phase). Not part of the production app — opened directly
// at /perf-test.html.
//
// Frames are driven synchronously (GaussianPlayer.debugRenderFrame(),
// not the internal requestAnimationFrame loop) because this harness runs
// in an automated browser context where the tab's compositor surface is
// not actually displayed, and browsers fully throttle rAF for a
// non-composited page — measuring "fps" off that throttle would measure
// the sandbox, not the real per-frame cost. Driving frames synchronously
// and forcing real GPU completion with gl.finish() before stopping the
// clock measures actual wall-clock cost (JS + real GPU execution) per
// frame instead, which is the number that matters for "does this hold
// interactive framerate".
//
// The synthetic clip itself rotates+breathes every frame (see
// syntheticV2.ts), so every point's view-space depth keeps changing
// frame to frame -- a real, continuous depth-sort stress test.

const logEl = document.getElementById("log")!;
const stage = document.getElementById("stage")!;

function log(line: string) {
  console.log(line);
  logEl.textContent += "\n" + line;
}

function runOne(pointCount: number, forceFullSort: boolean, warmupFrames: number, measureFrames: number) {
  stage.innerHTML = "";
  const container = document.createElement("div");
  container.style.width = "100%";
  container.style.height = "100%";
  stage.appendChild(container);

  const data = generateSyntheticV2(pointCount, 24, 24);
  const player = new GaussianPlayer(container);
  player.load(data);
  player.setDebugForceFullSort(forceFullSort);
  const gl = player.glContextForTest;

  for (let i = 0; i < warmupFrames; i++) {
    player.setFrame(i % data.frame_count);
    player.debugRenderFrame();
  }
  gl.finish();

  const t0 = performance.now();
  for (let i = 0; i < measureFrames; i++) {
    player.setFrame(i % data.frame_count);
    player.debugRenderFrame();
  }
  gl.finish(); // force real GPU completion into the timing window
  const elapsedMs = performance.now() - t0;

  const fps = (measureFrames / elapsedMs) * 1000;
  const info = player.sortDebugInfo;
  player.dispose();

  return { pointCount, forceFullSort, fps, elapsedMs, measureFrames, sortIntervalFrames: info.sortIntervalFrames };
}

function main() {
  log(`navigator: ${navigator.userAgent}`);
  log(`devicePixelRatio: ${window.devicePixelRatio}`);
  log("");

  const configs: { pointCount: number; forceFullSort: boolean }[] = [
    { pointCount: 4000, forceFullSort: false },
    { pointCount: 4000, forceFullSort: true },
    { pointCount: 10000, forceFullSort: false },
    { pointCount: 10000, forceFullSort: true },
  ];

  const results: ReturnType<typeof runOne>[] = [];
  for (const cfg of configs) {
    log(`running N=${cfg.pointCount} forceFullSort=${cfg.forceFullSort} ...`);
    const r = runOne(cfg.pointCount, cfg.forceFullSort, 30, 240);
    results.push(r);
    log(
      `  -> fps=${r.fps.toFixed(1)}  (${r.measureFrames} frames in ${r.elapsedMs.toFixed(0)}ms)` +
        `  finalSortIntervalFrames=${r.sortIntervalFrames}` +
        (cfg.forceFullSort ? "  [forced full sort every frame]" : "  [adaptive throttle]")
    );
  }

  log("");
  log("=== SUMMARY ===");
  for (const r of results) {
    log(
      `N=${r.pointCount}  ${r.forceFullSort ? "full-sort/frame" : "adaptive       "}  fps=${r.fps.toFixed(1)}  finalInterval=${r.sortIntervalFrames}`
    );
  }
  log("DONE");
}

try {
  main();
} catch (e) {
  log("ERROR: " + ((e as Error)?.stack || String(e)));
}
