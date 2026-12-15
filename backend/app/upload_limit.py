"""Apply the upload ceiling before Starlette spools multipart bodies to disk."""
from fastapi import HTTPException
from starlette.responses import JSONResponse
from app.media import MAX_UPLOAD_BYTES


class UploadLimitMiddleware:
    def __init__(self, app):
        self.app=app

    async def __call__(self, scope, receive, send):
        path=scope.get("path", "")
        alignment=path.startswith("/multicam/takes/") and ((scope.get("method")=="PUT" and path.endswith("/alignment")) or (scope.get("method")=="POST" and path.rsplit('/',1)[-1] in {'calibrate','apply-calibration','reconstruct'}))
        upload=scope.get("method")=="POST" and path.endswith("/upload")
        if scope["type"] != "http" or not (upload or alignment):
            return await self.app(scope,receive,send)
        limit=65536 if alignment else MAX_UPLOAD_BYTES+65536  # Multipart boundaries and small metadata.
        limit_message="Calibration/alignment metadata exceeds 64 KB" if alignment else "Video exceeds the 1 GB upload limit"
        headers=dict(scope.get("headers", []))
        try:
            if int(headers.get(b"content-length", b"0")) > limit:
                return await JSONResponse({"detail":limit_message},status_code=413)(scope,receive,send)
        except ValueError:
            return await JSONResponse({"detail":"Invalid Content-Length"},status_code=400)(scope,receive,send)
        received=0
        async def bounded_receive():
            nonlocal received
            message=await receive()
            received+=len(message.get("body",b""))
            if received>limit:
                raise HTTPException(413,limit_message)
            return message
        await self.app(scope,bounded_receive,send)
