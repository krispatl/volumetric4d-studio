import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, patch
import pytest

from app.pipeline import orchestrator


@pytest.mark.parametrize("mode", ["native4d", "native4d_ultra", "native4d_adaptive"])
def test_native_pipeline_exports_one_model_not_frame_sequence(tmp_path, mode):
    pre = {"frame_paths": [], "poses": [], "masks": [], "matting_degraded": None}
    def train(paths, masks, poses, output, fps, progress, config):
        assert output == tmp_path / "test" / "export"
        assert fps == 12
        assert config.render_size == (768 if mode == "native4d" else 2048)
        assert config.adaptive == (mode == "native4d_adaptive")
        progress(.5, "Native motion optimization")
        return {"geometry_learned": True}
    async def run():
        with patch.object(orchestrator, "SESSIONS_ROOT", tmp_path), \
             patch.object(orchestrator.stage_preprocess, "run", AsyncMock(return_value=pre)), \
             patch("app.workers.spacetime_train.train_native_4d", side_effect=train) as trainer, \
             patch.object(orchestrator.stage_export, "run", AsyncMock()) as export, \
             patch.object(orchestrator, "_update", AsyncMock()) as update, \
             patch.object(orchestrator.hub, "broadcast", AsyncMock()):
            await orchestrator._run_pipeline("test", Path("video.mp4"), mode)
            trainer.assert_called_once()
            export.assert_not_called()
            assert update.call_args.kwargs["status"] == "complete"
            assert update.call_args.kwargs["export_path"].endswith("scene.4dgs")
    asyncio.run(run())


def test_native_pipeline_rejects_degraded_matte():
    async def run():
        pre = {"matting_degraded": "RVM failed"}
        with patch.object(orchestrator.stage_preprocess, "run", AsyncMock(return_value=pre)), \
             patch.object(orchestrator, "_persist_matting_degraded", AsyncMock()), \
             patch.object(orchestrator, "_update", AsyncMock()) as update, \
             patch.object(orchestrator.hub, "broadcast", AsyncMock()):
            await orchestrator._run_pipeline("test", Path("video.mp4"), "native4d")
            assert update.call_args.kwargs["status"] == "error"
            assert "requires working foreground matting" in update.call_args.kwargs["error_message"]
    asyncio.run(run())


def test_pipeline_jobs_do_not_overlap():
    async def run():
        active = 0
        maximum = 0
        async def fake(*args):
            nonlocal active, maximum
            active += 1
            maximum = max(maximum, active)
            await asyncio.sleep(.01)
            active -= 1
        with patch.object(orchestrator, "PIPELINE_LOCK", asyncio.Lock()), \
             patch.object(orchestrator, "_run_pipeline", side_effect=fake):
            await asyncio.gather(*(orchestrator.run_pipeline(str(i), Path("video.mp4")) for i in range(3)))
        assert maximum == 1
    asyncio.run(run())


def test_fidelity_pipeline_routes_selection_and_source_rate(tmp_path):
    point={"x":.4,"y":.5}
    def selected(video, work, start, duration, selection, fidelity, progress):
        assert work==tmp_path/"test" and selection==point and fidelity
        assert start==1 and duration==2
        progress(.4,"Selected person ready")
        return {"frame_paths":[],"poses":[],"masks":[],"fps":23.98}
    def train(paths,masks,poses,output,fps,config,progress):
        assert fps==23.98 and config.fidelity and config.iterations==16000
        assert output==tmp_path/"test"/"export"
        return {}
    async def run():
        with patch.object(orchestrator,"SESSIONS_ROOT",tmp_path), \
             patch("app.pipeline.fidelity_preprocess.run_selected",side_effect=selected) as preprocessing, \
             patch("app.workers.spacetime_train.train_native_4d",side_effect=train) as trainer, \
             patch("app.workers.fidelity_delivery.finish_capture",return_value={}) as finisher, \
             patch.object(orchestrator.stage_preprocess,"run",AsyncMock()) as legacy, \
             patch.object(orchestrator,"_update",AsyncMock()) as update, \
             patch.object(orchestrator.hub,"broadcast",AsyncMock()):
            await orchestrator._run_pipeline("test",Path("source.mp4"),"native4d_fidelity",1,2,point)
            preprocessing.assert_called_once();trainer.assert_called_once();legacy.assert_not_called()
            finisher.assert_called_once()
            assert update.call_args.kwargs["status"]=="complete"
    asyncio.run(run())


def test_fidelity_memory_failure_preserves_quality_and_explains_retry(tmp_path):
    import torch
    async def run():
        with patch.object(orchestrator,"SESSIONS_ROOT",tmp_path), \
             patch("app.pipeline.fidelity_preprocess.run_selected",return_value={"frame_paths":[],"masks":[],"poses":[],"fps":30}), \
             patch("app.workers.spacetime_train.train_native_4d",side_effect=torch.OutOfMemoryError("test")), \
             patch.object(orchestrator,"_update",AsyncMock()) as update, \
             patch.object(orchestrator.hub,"broadcast",AsyncMock()):
            await orchestrator._run_pipeline("test",Path("source.mp4"),"native4d_fidelity",0,2,{"x":.5,"y":.5})
            result=update.call_args.kwargs
            assert result["status"]=="error"
            assert "checkpoint are retained" in result["error_message"]
            assert "not reduced automatically" in result["error_message"]
    asyncio.run(run())
