from contextlib import asynccontextmanager
import threading
from typing import Annotated

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException

from .config import MAX_BYTES, Settings
from .registry import Registry
from .schemas import (
    Classifier,
    CropResult,
    Detector,
    Error,
    GlossaryEntry,
    Health,
    Models,
    PageResult,
)
from .services import APIError, crop_result, page_result


def error_response(status, code, message):
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message}})


class BodyLimit:
    """Bound multipart bytes before parsing, even without Content-Length."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST":
            return await self.app(scope, receive, send)
        body = bytearray()
        while True:
            event = await receive()
            if event["type"] != "http.request":
                return
            chunk = event.get("body", b"")
            if len(body) + len(chunk) > MAX_BYTES + 64 * 1024:
                response = error_response(413, "image_too_large", "Upload exceeds size limit.")
                return await response(scope, receive, send)
            body.extend(chunk)
            if not event.get("more_body"):
                break

        sent = False

        async def replay():
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": bytes(body), "more_body": False}
            return await receive()

        await self.app(scope, replay, send)


def create_app(settings: Settings | None = None, loaders=None) -> FastAPI:
    settings = settings or Settings()
    registry = Registry(settings, loaders)
    gate = threading.Lock()

    @asynccontextmanager
    async def lifespan(app):
        await run_in_threadpool(registry.load)
        yield

    app = FastAPI(title="Hieroglyph Recognition Demo", version="1.0", lifespan=lifespan)
    app.state.registry = registry
    app.add_middleware(BodyLimit)
    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origins.split(","),
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type"],
        )

    @app.exception_handler(APIError)
    async def api_error(request: Request, exc: APIError):
        return error_response(exc.status, exc.code, exc.message)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        return error_response(
            422, "invalid_request", "Check required fields, model IDs and threshold."
        )

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException):
        if exc.status_code == 400:
            return error_response(422, "invalid_request", "Malformed multipart request.")
        return error_response(exc.status_code, "invalid_request", "Request could not be processed.")

    @app.get("/health", response_model=Health, responses={503: {"model": Health}})
    async def health():
        result = registry.health()
        return JSONResponse(
            status_code=200 if result.crop_ready else 503, content=result.model_dump()
        )

    @app.get("/models", response_model=Models)
    async def models():
        return registry.models()

    async def predict(image, fn, *args):
        try:
            if not gate.acquire(blocking=False):
                raise APIError(429, "busy", "A prediction is already running.")
            try:
                data = await image.read(MAX_BYTES + 1)
                return await run_in_threadpool(fn, data, *args, registry)
            except APIError:
                raise
            except Exception:
                raise APIError(500, "inference_failed", "Prediction failed.")
            finally:
                gate.release()
        finally:
            await image.close()

    errors = {code: {"model": Error} for code in (400, 413, 415, 422, 429, 503, 500)}

    @app.post("/predict/crop", response_model=CropResult, responses=errors)
    async def crop(image: Annotated[UploadFile, File()], classifier: Annotated[Classifier, Form()]):
        return await predict(image, crop_result, classifier)

    @app.post("/predict/page", response_model=PageResult, responses=errors)
    async def page(
        image: Annotated[UploadFile, File()],
        detector: Annotated[Detector, Form()],
        classifier: Annotated[Classifier, Form()],
        conf_threshold: Annotated[float | None, Form(ge=0.001, le=1, allow_inf_nan=False)] = None,
    ):
        return await predict(image, page_result, detector, classifier, conf_threshold)

    @app.get(
        "/glossary/{code}",
        response_model=GlossaryEntry,
        responses={404: {"model": Error}, 503: {"model": Error}},
    )
    async def glossary(code: str):
        if code not in registry.labels:
            raise APIError(404, "unknown_code", "Unknown Gardiner code.")
        if not registry.glossary:
            raise APIError(503, "glossary_unavailable", "Glossary source is unavailable.")
        return registry.glossary[code]

    return app


app = create_app()
