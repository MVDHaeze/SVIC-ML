import io
from contextlib import asynccontextmanager
from typing import List
import torch
import secrets
from fastapi import (
    FastAPI,
    File,
    HTTPException,
    Request,
    UploadFile,
    Depends,
    Header,
    Security,
)
from fastapi.security import APIKeyHeader
from fastapi.responses import JSONResponse
from PIL import Image, UnidentifiedImageError
from svic.data import val_transform
from svic.models.resnet import load_model
from svic.utils.helpers import get_device
from svic.constants import *

Image.MAX_IMAGE_PIXELS = MAX_PIXELS
state = {}


def _load_api_key() -> str:
    path = os.environ.get("API_KEY_FILE")
    key = Path(path).read_text().strip() if path else os.environ.get("API_KEY", "")
    if len(key) < 32:
        raise RuntimeError("API key missing or too short (min 32 chars)")
    return key


API_KEY = _load_api_key()
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_api_key(key: str | None = Security(api_key_header)):
    if not key or not secrets.compare_digest(key, API_KEY):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["device"] = get_device()
    state["model"] = load_model(state["device"])
    yield
    state.clear()


app = FastAPI(title="Seefood", lifespan=lifespan)


@app.middleware("http")
async def limit_request_size(request: Request, call_next):
    """Fast rejection based on the Content-Length header."""
    length = request.headers.get("content-length")
    if length and length.isdigit() and int(length) > MAX_REQUEST_BYTES:
        return JSONResponse(
            status_code=413,
            content={
                "detail": f"Request too large (max {MAX_REQUEST_BYTES // (1024 * 1024)} MB)"
            },
        )
    return await call_next(request)


def read_limited(file: UploadFile) -> bytes:
    """Read an upload in chunks and abort as soon as it exceeds the limit."""
    chunks, size = [], 0
    while chunk := file.file.read(64 * 1024):
        size += len(chunk)
        if size > MAX_FILE_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"'{file.filename}' exceeds the {MAX_FILE_MB:g} MB limit",
            )
        chunks.append(chunk)
    if size == 0:
        raise HTTPException(status_code=400, detail=f"'{file.filename}' is empty")
    return b"".join(chunks)


def classify(file: UploadFile) -> dict:
    data = read_limited(file)
    name = file.filename

    try:
        img = Image.open(io.BytesIO(data))
        if img.format not in ALLOWED_FORMATS:
            raise HTTPException(
                status_code=415,
                detail=f"'{name}': unsupported format {img.format}. "
                f"Allowed: {', '.join(sorted(ALLOWED_FORMATS))}",
            )
        if img.width * img.height > MAX_PIXELS:
            raise HTTPException(
                status_code=413,
                detail=f"'{name}': image too large ({img.width}x{img.height} px)",
            )
        img = img.convert("RGB")
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise HTTPException(status_code=400, detail=f"'{name}' is not a valid image")

    x = val_transform(img).unsqueeze(0).to(state["device"])
    with torch.inference_mode():
        prob_other = torch.sigmoid(state["model"](x)).item()

    is_other = prob_other > 0.5
    return {
        "filename": name,
        "label": "other" if is_other else "hot dog",
        "confidence": round(prob_other if is_other else 1 - prob_other, 4),
        "prob_hot_dog": round(1 - prob_other, 4),
    }


@app.get("/")
def root():
    return {"status": "ok"}


@app.get("/health", include_in_schema=False)
def health():
    return {"status": "ok", "device": str(state["device"])}


@app.post("/predict", dependencies=[Depends(require_api_key)])
def predict(file: UploadFile = File(...)):
    return classify(file)


@app.post("/predict/batch", dependencies=[Depends(require_api_key)])
def predict_batch(files: List[UploadFile] = File(...)):
    if len(files) > MAX_FILES:
        raise HTTPException(status_code=413, detail=f"Too many files (max {MAX_FILES})")
    return [classify(f) for f in files]
