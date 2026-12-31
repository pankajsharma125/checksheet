"""Independent Odoo Vision Checksheet REST service for Ubuntu."""

from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path
from time import monotonic
import uuid

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from inference import BusyError, InputError, MAX_IMAGE_BYTES, VisionEngine


BASE = Path(__file__).resolve().parent
engine = VisionEngine(BASE)
log = logging.getLogger('odoo_vision')


def load_api_key():
    """Prefer the process environment, then read this service's private .env file."""
    supplied = os.environ.get('VISION_API_KEY', '').strip()
    if supplied:
        return supplied
    path = BASE / '.env'
    try:
        lines = path.read_text(encoding='utf-8').splitlines()
    except OSError:
        return ''
    for line in lines:
        if line.startswith('VISION_API_KEY='):
            return line.partition('=')[2].strip().strip('"\'')
    return ''


@asynccontextmanager
async def lifespan(application):
    key = load_api_key()
    if key:
        os.environ['VISION_API_KEY'] = key
    yield


app = FastAPI(title='Odoo Vision Checksheet API', version='1.0', lifespan=lifespan)


class ChecksheetResponse(BaseModel):
    checkpoint_line_id: str
    value: str | float


@app.get('/health')
def health():
    return {'status': 'running'}


@app.post('/api/v3/odoo-checksheet', response_model=ChecksheetResponse)
def checksheet(
    checkpoint_line_id: str = Form(...),
    checkpoint_type: str = Form(...),
    ML_model: str = Form(...),
    image: UploadFile = File(...),
):
    try:
        parsed = uuid.UUID(checkpoint_line_id)
    except (ValueError, AttributeError) as exc:
        raise HTTPException(status_code=400, detail='checkpoint_line_id must be a UUID') from exc
    if len(checkpoint_line_id) != 36 or str(parsed) != checkpoint_line_id.lower():
        raise HTTPException(status_code=400, detail='checkpoint_line_id must be a hyphenated UUID')
    if checkpoint_type not in ('status_type', 'measurement_type'):
        raise HTTPException(status_code=400, detail='checkpoint_type must be status_type or measurement_type')
    raw = image.file.read(MAX_IMAGE_BYTES + 1)
    started = monotonic()
    try:
        value = engine.infer(ML_model, checkpoint_type, raw)
    except InputError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except BusyError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except Exception as exc:
        log.exception('Inference failed for model %s', ML_model)
        raise HTTPException(status_code=500, detail='Model inference failed; check server logs') from exc
    finally:
        log.warning('Inference request model=%s type=%s elapsed=%.3fs',
                    ML_model, checkpoint_type, monotonic() - started)
    return {'checkpoint_line_id': checkpoint_line_id, 'value': value}
