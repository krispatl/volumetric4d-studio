import { useEffect, useRef, useState } from "react";
import { Link, useParams } from "react-router-dom";
import {
  api,
  fetchExportProbe,
  fetchFramesBinary,
  isV3Manifest,
  type FramesExport,
  type FramesManifestV3,
} from "../api/client";
import { GaussianPlayer } from "../viewer/gaussianPlayer";
import { SpacetimePlayer } from "../viewer/spacetimePlayer";
import { TrainingDiagnostics } from "../viewer/TrainingDiagnostics";
import {SelectionDiagnostics} from "../components/SelectionDiagnostics";
import {fetchUnityPackage} from "../api/unityExport";
import { isSpacetimeManifest, type SpacetimeManifest } from "../viewer/spacetimeData";
import { DEFAULT_RECIPE, EFFECTS, normalizeRecipe, type EffectRecipe, type EffectName } from "../viewer/effects";

export function Viewer() {
  const { id } = useParams<{ id: string }>();
  return <SessionViewer key={id} id={id} />;
}

function SessionViewer({ id }: { id: string | undefined }) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const playerRef = useRef<GaussianPlayer | SpacetimePlayer | null>(null);
  const [recipe, setRecipe] = useState<EffectRecipe>(() => {
    try { return normalizeRecipe(JSON.parse(localStorage.getItem(`v4d.look.${id}`) ?? "null")); }
    catch { return { ...DEFAULT_RECIPE }; }
  });
  const recipeRef = useRef(recipe);
  const [saveNotice, setSaveNotice] = useState("");
  const changeLook = (next: EffectRecipe) => {
    next=normalizeRecipe(next); recipeRef.current=next; setRecipe(next);
    const player=playerRef.current;
    if (player instanceof SpacetimePlayer) player.setEffect(next);
    try { localStorage.setItem(`v4d.look.${id}`,JSON.stringify(next)); setSaveNotice("Look saved on this browser"); }
    catch { setSaveNotice("Look works for this visit; browser storage is unavailable"); }
  };
  // Display-only exposure. Kept in React state so the slider is controlled, and
  // pushed into the player as a shader uniform -- it never touches the export.
  const [exposure, setExposure] = useState(1);
  // Mirrored in a ref so the player-construction effect below can seed a newly
  // created player with the current value WITHOUT taking `exposure` as a
  // dependency -- doing that would tear down and rebuild the player (and
  // re-fetch the whole multi-hundred-megabyte frames.bin) on every slider move.
  const exposureRef = useRef(exposure);
  useEffect(() => {
    exposureRef.current = exposure;
  }, [exposure]);
  const [probe, setProbe] = useState<FramesExport | FramesManifestV3 | SpacetimeManifest | null>(null);
  const [binary, setBinary] = useState<ArrayBuffer | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [frame, setFrame] = useState(0);
  const [playing, setPlaying] = useState(true);
  const [exportingImage, setExportingImage] = useState(false);
  const [imageError, setImageError] = useState<string | null>(null);
  const [imageExport, setImageExport] = useState<string | null>(null);
  const [unityBusy,setUnityBusy]=useState(false);
  const [unityError,setUnityError]=useState<string|null>(null);
  const [unityExport,setUnityExport]=useState<string|null>(null);
  const [unityProfile,setUnityProfile]=useState("pico-active-64k");
  const unityRequest=useRef<AbortController|null>(null);
  useEffect(()=>()=>unityRequest.current?.abort(),[]);
  useEffect(()=>()=>{if(unityExport)URL.revokeObjectURL(unityExport);},[unityExport]);
  const prepareUnity=async()=>{
    if(!id)return;
    unityRequest.current?.abort();
    const controller=new AbortController();unityRequest.current=controller;
    setUnityBusy(true);setUnityError(null);setUnityExport(null);
    try{
      const blob=await fetchUnityPackage(api.unityExportUrl(id,unityProfile),controller.signal);
      if(!controller.signal.aborted)setUnityExport(URL.createObjectURL(blob));
    }catch(e){if(!controller.signal.aborted)setUnityError(String(e));}
    finally{if(!controller.signal.aborted)setUnityBusy(false);}
  };
  useEffect(() => () => { if (imageExport) URL.revokeObjectURL(imageExport); }, [imageExport]);
  const export4k = async () => {
    const player=playerRef.current;
    if (!(player instanceof SpacetimePlayer)) return;
    setExportingImage(true); setImageError(null);
    try {
      const blob=await player.export4kPng();
      setImageExport(URL.createObjectURL(blob));
    } catch (e) { setImageError(String(e)); }
    finally { setExportingImage(false); }
  };
  // Tracks whether playback was running when the user grabbed the scrub
  // slider, so releasing it can resume playback instead of always leaving
  // the viewer paused. A ref (not state) because it must be read/written
  // synchronously across rapid-fire onChange events during a single drag,
  // with no re-render dependency; null = not currently mid-scrub.
  const wasPlayingBeforeScrubRef = useRef<boolean | null>(null);

  useEffect(() => {
    if (!id) return;
    let cancelled = false;
    fetchExportProbe(id)
      .then(async (nextProbe) => {
        if (cancelled) return;
        setProbe(nextProbe);
        if (isV3Manifest(nextProbe) || isSpacetimeManifest(nextProbe)) {
          const data = await fetchFramesBinary(id, isSpacetimeManifest(nextProbe));
          if (!cancelled) setBinary(data);
        }
      })
      .catch((e) => { if (!cancelled) setError(String(e.message ?? e)); });
    return () => { cancelled = true; };
  }, [id]);

  // Only a "volumetric4d.frames.v3-bin" manifest points at a frames.bin
  // the current player understands (self-describing binary blob carrying
  // real oriented-covariance splats). Any other/missing format --
  // including every v1/v2 JSON-only capture already in the Library, which
  // predates this binary-export upgrade and has no frames.bin at all --
  // is stale; detect that here rather than letting GaussianPlayer crash on
  // missing data.
  const native = probe !== null && isSpacetimeManifest(probe);
  const isStale = probe !== null && !isV3Manifest(probe) && !native;
  const manifest = probe && (isV3Manifest(probe) || isSpacetimeManifest(probe)) ? probe : null;

  // Manifest is tiny JSON and arrives first; the raw frame data (frames.bin)
  // is fetched separately as an ArrayBuffer only once we know the manifest
  // is actually the v3-bin format -- no point fetching a multi-hundred-MB
  // blob for a session we're about to show the stale message for.
  useEffect(() => {
    if (!containerRef.current || !manifest || !binary) return;
    let player: GaussianPlayer | SpacetimePlayer | undefined;
    try {
      if (isSpacetimeManifest(manifest)) {
        const next = new SpacetimePlayer(containerRef.current, setFrame);
        player = next; next.loadBinary(manifest, binary); next.setEffect(recipeRef.current);
      } else {
        const next = new GaussianPlayer(containerRef.current, setFrame);
        player = next; next.loadBinary(manifest, binary);
      }
    } catch (e) {
      player?.dispose();
      // Renderer construction is an external-system operation whose failure must reach the UI.
      // eslint-disable-next-line react/set-state-in-effect
      setError(String(e));
      return;
    }
    player.setExposure(exposureRef.current);
    player.play();
    playerRef.current = player;
    if (import.meta.env.DEV) {
      // Dev-only handle onto the live player, alongside the diagnostic API
      // GaussianPlayer already exposes (debugRenderFrame / glContextForTest /
      // sortDebugInfo). A browser tab that is not compositing -- an automated
      // or backgrounded one -- has requestAnimationFrame fully throttled, so
      // the internal render loop never ticks and the framebuffer cannot be
      // inspected. This makes it possible to drive one real frame
      // synchronously and read the result back.
      (window as unknown as { __v4dPlayer?: GaussianPlayer | SpacetimePlayer }).__v4dPlayer = player;
    }
    return () => {
      player.dispose(); playerRef.current = null;
      delete (window as unknown as { __v4dPlayer?: GaussianPlayer | SpacetimePlayer }).__v4dPlayer;
    };
  }, [manifest, binary]);

  const ready = manifest !== null && binary !== null;

  const togglePlay = () => {
    const player = playerRef.current;
    if (!player) return;
    if (player.isPlaying) {
      player.pause();
      setPlaying(false);
    } else {
      player.play();
      setPlaying(true);
    }
  };

  const scrub = (value: number) => {
    // Only capture + pause on the FIRST change of a drag/keystroke run --
    // wasPlayingBeforeScrubRef staying non-null across the rapid-fire
    // onChange events of one continuous drag is what lets endScrub() below
    // know whether to resume playback once the user lets go.
    if (wasPlayingBeforeScrubRef.current === null) {
      wasPlayingBeforeScrubRef.current = playerRef.current?.isPlaying ?? false;
      playerRef.current?.pause();
      setPlaying(false);
    }
    playerRef.current?.setFrame(value);
    setFrame(value);
  };

  // Fires on mouse/touch release or key-up on the range input -- i.e. when
  // the user is actually done scrubbing, not on every intermediate value
  // change. Resumes playback if (and only if) it was running before this
  // scrub gesture started, so scrubbing while playing doesn't silently
  // leave the viewer paused with no explanation.
  const endScrub = () => {
    const wasPlaying = wasPlayingBeforeScrubRef.current;
    wasPlayingBeforeScrubRef.current = null;
    if (wasPlaying) {
      playerRef.current?.play();
      setPlaying(true);
    }
  };

  return (
    <div style={{ padding: "40px 48px", display: "flex", flexDirection: "column", height: "100vh" }}>
      <div style={{ display: "flex", flexWrap: "wrap", gap: 12, justifyContent: "space-between", alignItems: "baseline", marginBottom: 20 }}>
        <div>
          <h1 style={{ fontSize: 26, fontWeight: 700, margin: 0, letterSpacing: "-0.02em" }}>{native ? "Native 4DGS Viewer" : "4D Viewer"}</h1>
          <p className="text-secondary" style={{ marginTop: 6 }}>Drag to orbit · scroll to zoom · scrub to step through time</p>
        </div>
        <div style={{ display: "flex", flexWrap: "wrap", gap: 10 }}>
          <Link to="/" className="btn">
            Back to Library
          </Link>
          {id && manifest && (
            <a className="btn btn-primary" href={native ? api.exportNativeUrl(id) : api.exportBinUrl(id)} download={native ? "capture.4dgs" : "capture-4d.bin"}>
              {native ? "Export .4dgs" : "Export .bin"}
            </a>
          )}
          {id && isStale && (
            <a className="btn btn-primary" href={api.exportUrl(id)} download="capture-4d.json">
              Export .json
            </a>
          )}
          {id && native && <a className="btn" href={api.trainingReportUrl(id)} target="_blank" rel="noreferrer">Validation report</a>}
          {native && <button className="btn" disabled={!binary || exportingImage} onClick={export4k}>
            {exportingImage ? "Rendering 4K…" : "Render 4K PNG"}
          </button>}
        </div>
      </div>

      {error && (
        <div className="panel" style={{ padding: 24, color: "var(--danger)" }}>
          Export not ready: {error}
        </div>
      )}
      {imageError && <p role="alert" style={{color:"var(--danger)"}}>{imageError}</p>}
      {native && id && <TrainingDiagnostics key={id} id={id} />}
      {native && id && <SelectionDiagnostics id={id}/>}
      {native && <details className="panel" style={{padding:14,marginBottom:14}}>
        <summary>Unity / Pico 4 Ultra export</summary>
        <p className="text-secondary">Continuous-time Gaussian playback for Unity 6. Active-budget profiles retain the full master and cull invisible splats at playback; legacy profiles prune the entire clip. Original captures and Classic Splat stay unchanged. Active profiles are experimental until tested on the headset.</p>
        <p className="text-secondary">Finished Fidelity captures include spatial-coverage selection and a source-refitted model for each budget. Older captures use pruning only. The ZIP manifest records which method was used.</p>
        <label>Mobile budget <select aria-label="Unity export budget" disabled={unityBusy} value={unityProfile}
          onChange={e=>{setUnityProfile(e.target.value);setUnityExport(null);}}>
          <option value="pico-active-32k">Full master · 32K active budget</option>
          <option value="pico-active-64k">Full master · 64K active budget</option>
          <option value="pico-active-128k">Full master · 128K active budget</option>
          <option value="pico-quality">Legacy quality · 65,536 stored splats</option>
          <option value="pico-balanced">Balanced · up to 32,768 splats</option>
        </select></label>{" "}
        <button className="btn" disabled={!ready||unityBusy} onClick={prepareUnity}>{unityBusy?"Preparing Unity package…":"Prepare Unity package"}</button>
        {unityError&&<p role="alert">{unityError}</p>}
        {unityExport&&<p><a className="btn btn-primary" href={unityExport} download={`capture-${id}-${unityProfile}.zip`}>Download Unity / Pico ZIP</a></p>}
      </details>}
      {native && <div className="panel" style={{padding:14,marginBottom:14,display:"flex",gap:14,flexWrap:"wrap",alignItems:"center"}}>
        <label>Look <select aria-label="Look" value={recipe.effect} onChange={e=>changeLook({...recipe,effect:e.target.value as EffectName})} style={{marginLeft:8,padding:8,background:"var(--bg-2)",color:"var(--text-primary)",border:"1px solid var(--border)",borderRadius:6}}>
          {EFFECTS.map(e=><option key={e.id} value={e.id}>{e.name}</option>)}
        </select></label>
        {recipe.effect !== "classic" && <label>Strength <input aria-label="Effect strength" type="range" min={0} max={1} step={.01}
          value={recipe.strength} onChange={e=>changeLook({...recipe,strength:Number(e.target.value)})}/></label>}
        <button className="btn" onClick={()=>changeLook({...DEFAULT_RECIPE})}>Reset to Classic</button>
        <span className="text-secondary" style={{fontSize:12,flexBasis:"100%"}}>
          {EFFECTS.find(e=>e.id===recipe.effect)?.description} Looks affect the viewer and 4K PNG, never the .4dgs file. {saveNotice}
        </span>
      </div>}
      {!native && manifest && <p className="text-secondary">Classic Splat · additional looks require a native 4DGS capture.</p>}
      {imageExport && <div style={{marginBottom:12}}>
        <a className="btn btn-primary" href={imageExport} download={`capture-${id}-4k.png`}>Download 3840 × 2160 PNG</a>
        <details style={{marginTop:8}}><summary>Preview 4K render (transparent background)</summary>
          <img src={imageExport} alt="Rendered 4K Gaussian scene" style={{width:"100%",maxHeight:240,objectFit:"contain"}} />
        </details>
      </div>}

      {!error && isStale && (
        <div className="panel" style={{ padding: 24, color: "var(--danger)" }}>
          This capture predates the binary-export upgrade (real oriented Gaussians,
          streamed as frames.bin) and can't be rendered — re-run this capture to see it.
        </div>
      )}

      {!error && !isStale && (
        <div
          className="panel"
          style={{ flex: 1, position: "relative", overflow: "hidden", minHeight: 320 }}
        >
          <div ref={containerRef} style={{ position: "absolute", inset: 0 }} />
          {!ready && (
            <div style={{ position: "absolute", inset: 0, display: "flex", alignItems: "center", justifyContent: "center" }}>
              <span className="text-secondary pulse">Loading volumetric data…</span>
            </div>
          )}
        </div>
      )}

      {manifest && binary && (
        <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: 16, marginTop: 20 }}>
          <button className="btn btn-primary" onClick={togglePlay} style={{ width: 96, justifyContent: "center" }}>
            {playing ? "❙❙ Pause" : "▶ Play"}
          </button>
          <input
            type="range"
            aria-label="Timeline"
            min={0}
            step={native ? .01 : 1}
            max={manifest.frame_count - 1}
            value={frame}
            onChange={(e) => scrub(Number(e.target.value))}
            onMouseUp={endScrub}
            onTouchEnd={endScrub}
            onKeyUp={endScrub}
            style={{ flex: "1 1 180px", accentColor: "var(--accent-teal)" }}
          />
          <span className="mono text-secondary" style={{ width: 90, textAlign: "right" }}>
            {native ? `${(frame / manifest.fps).toFixed(2)} s` : `${frame + 1} / ${manifest.frame_count}`}
          </span>
          <div
            style={{ display: "flex", alignItems: "center", gap: 8, paddingLeft: 8, borderLeft: "1px solid var(--border)" }}
            title="Display gain only — the reconstruction and the exported file are unchanged. Useful because dimly lit source footage reconstructs to a genuinely dark avatar."
          >
            <span className="text-secondary" style={{ fontSize: 13 }}>Exposure</span>
            <input
              type="range"
              aria-label="Exposure"
              min={0.5}
              max={5}
              step={0.1}
              value={exposure}
              onChange={(e) => {
                const value = Number(e.target.value);
                setExposure(value);
                playerRef.current?.setExposure(value);
              }}
              style={{ width: 120, accentColor: "var(--accent-violet, var(--accent-teal))" }}
            />
            <span className="mono text-secondary" style={{ width: 42, textAlign: "right" }}>
              {exposure.toFixed(1)}×
            </span>
          </div>
        </div>
      )}
    </div>
  );
}
