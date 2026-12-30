"""Bound incoming request bodies before JSON/multipart parsing."""
from starlette.responses import JSONResponse

MAX_AUDIO_BYTES = 10 * 1024 * 1024
MAX_BODY_BYTES = 15 * 1024 * 1024  # supports legacy base64 audio request


class RequestLimits:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        async def secured_send(message):
            if message["type"] == "http.response.start":
                message = dict(message)
                message["headers"] = [*message.get("headers", []),
                    (b"x-content-type-options", b"nosniff"),
                    (b"x-frame-options", b"DENY"),
                    (b"referrer-policy", b"no-referrer"),
                    (b"cache-control", b"no-store")]
            await send(message)

        limit = (32 * 1024 if scope["path"] == "/api/text/query"
                 else MAX_BODY_BYTES)
        if scope["method"] not in {"POST", "PUT", "PATCH"}:
            return await self.app(scope, receive, secured_send)

        async def too_large():
            await JSONResponse({"detail": "Request body too large"},
                               status_code=413)(scope, receive, secured_send)

        headers = dict(scope["headers"])
        try:
            if int(headers.get(b"content-length", b"0")) > limit:
                await too_large()
                return
        except ValueError:
            await JSONResponse({"detail": "Invalid Content-Length"},
                               status_code=400)(scope, receive, secured_send)
            return

        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk = message.get("body", b"")
            if len(body) + len(chunk) > limit:
                await too_large()
                return
            body.extend(chunk)
            if not message.get("more_body", False):
                break

        delivered = False
        async def replay():
            nonlocal delivered
            if delivered:
                return await receive()
            delivered = True
            return {"type": "http.request", "body": bytes(body), "more_body": False}

        await self.app(scope, replay, secured_send)

