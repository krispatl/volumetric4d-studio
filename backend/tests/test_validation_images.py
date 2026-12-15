import asyncio
from unittest.mock import patch

import pytest
from fastapi import HTTPException
from app import main


def test_validation_images_are_bounded_and_missing_is_explicit(tmp_path):
    async def check():
        with patch.object(main, "SESSIONS_ROOT", tmp_path):
            for sid, frame, background in [("..", 4, "white"), ("a"*12, -1, "white"),
                    ("a"*12, 600, "white"), ("a"*12, 4, "../raw.mp4")]:
                with pytest.raises(HTTPException) as error:
                    await main.get_validation_image(sid, frame, background)
                assert error.value.status_code == 422
            with pytest.raises(HTTPException) as error:
                await main.get_validation_image("a"*12, 4, "white")
            assert error.value.status_code == 404
            path = tmp_path / ("a"*12) / "export" / "validation_white_0004.png"
            path.parent.mkdir(parents=True)
            path.touch()
            response = await main.get_validation_image("a"*12, 4, "white")
            assert response.path == path and response.media_type == "image/png"
    asyncio.run(check())


def test_selected_diagnostics_cannot_expose_frames_or_checkpoint(tmp_path):
    async def check():
        with patch.object(main,"SESSIONS_ROOT",tmp_path):
            for sid,asset in [("..","report.json"),("a"*12,"../raw.mp4"),
                              ("a"*12,"observations.json"),("a"*12,"fidelity_checkpoint.pt")]:
                with pytest.raises(HTTPException) as error:
                    await main.selection_diagnostics(sid,asset)
                assert error.value.status_code==422
            with pytest.raises(HTTPException) as error:
                await main.selection_diagnostics("a"*12,"report.json")
            assert error.value.status_code==404
            path=tmp_path/("a"*12)/"selected"/"preview_0599.jpg"
            path.parent.mkdir(parents=True);path.touch()
            result=await main.selection_diagnostics("a"*12,path.name)
            assert result.path==path and result.media_type=="image/jpeg"
    asyncio.run(check())
