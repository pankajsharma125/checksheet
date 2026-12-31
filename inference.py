"""Standalone YOLO/OCR inference for the Odoo checksheet API."""

from collections import Counter
from io import BytesIO
import json
import math
from pathlib import Path
import re
import threading

from PIL import Image, UnidentifiedImageError


MAX_IMAGE_BYTES = 15_000_000
MAX_PIXELS = 25_000_000


class InputError(ValueError):
    """The request or selected model configuration is invalid."""


class BusyError(Exception):
    """The single inference worker is processing another image."""


def _default_yolo_factory(path):
    from ultralytics import YOLO
    return YOLO(str(path))


def _default_ocr_factory():
    from rapidocr import RapidOCR
    return RapidOCR()


def validate_image(raw):
    if not isinstance(raw, bytes) or not 1 <= len(raw) <= MAX_IMAGE_BYTES:
        raise InputError('image must be a JPG/PNG file of at most 15 MB')
    try:
        with Image.open(BytesIO(raw)) as source:
            if source.format not in ('JPEG', 'PNG'):
                raise InputError('image must be JPG or PNG')
            width, height = source.size
            if width < 16 or height < 16 or width * height > MAX_PIXELS:
                raise InputError('image must be at least 16×16 and at most 25 megapixels')
            source.verify()
        with Image.open(BytesIO(raw)) as source:
            return source.convert('RGB')
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise InputError('image could not be decoded') from exc


def _normalized(text):
    return ' '.join(str(text).split())


class VisionEngine:
    def __init__(self, base_dir, yolo_factory=None, ocr_factory=None):
        self.base_dir = Path(base_dir).resolve()
        self.yolo_factory = yolo_factory or _default_yolo_factory
        self.ocr_factory = ocr_factory or _default_ocr_factory
        self._loaded_yolo = {}
        self._ocr = None
        self._lock = threading.Lock()

    def model_names(self):
        path = self.base_dir / 'models.json'
        try:
            rows = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError) as exc:
            raise InputError('models.json is missing or invalid') from exc
        if not isinstance(rows, dict):
            raise InputError('models.json must contain model-name mappings')
        return rows

    def _weights_path(self, record):
        relative = record.get('weights')
        if not isinstance(relative, str):
            raise InputError('YOLO mapping needs a weights path')
        path = (self.base_dir / relative).resolve()
        model_dir = (self.base_dir / 'models').resolve()
        if not path.is_relative_to(model_dir) or path.suffix.lower() != '.pt':
            raise InputError('YOLO weights must be a .pt file under models/')
        if not path.is_file():
            raise InputError(f'YOLO weights file is missing: {relative}')
        return path

    def _yolo(self, path):
        modified = path.stat().st_mtime_ns
        cached = self._loaded_yolo.get(path)
        if cached is None or cached[0] != modified:
            self._loaded_yolo[path] = (modified, self.yolo_factory(path))
        return self._loaded_yolo[path][1]

    def infer(self, model_name, checkpoint_type, raw):
        if checkpoint_type not in ('status_type', 'measurement_type'):
            raise InputError('checkpoint_type must be status_type or measurement_type')
        if not isinstance(model_name, str) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_.-]{1,63}', model_name):
            raise InputError('ML_model must be a configured model name')
        image = validate_image(raw)
        if not self._lock.acquire(blocking=False):
            raise BusyError('Inference is busy; retry shortly')
        try:
            record = self.model_names().get(model_name)
            if not isinstance(record, dict):
                raise InputError('ML_model is not configured in models.json')
            kind = record.get('kind')
            if kind == 'yolo':
                return self._infer_yolo(record, checkpoint_type, image)
            if kind == 'ocr':
                return self._infer_ocr(record, checkpoint_type, raw)
            raise InputError('Model kind must be yolo or ocr')
        finally:
            self._lock.release()

    def _infer_yolo(self, record, checkpoint_type, image):
        path = self._weights_path(record)
        model = self._yolo(path)
        confidence = float(record.get('confidence', 0.25))
        image_size = int(record.get('image_size', 640))
        if not math.isfinite(confidence) or not 0.01 <= confidence <= 1 or not 128 <= image_size <= 2048:
            raise InputError('YOLO confidence or image_size is invalid')
        device = record.get('device', 'auto')
        if device == 'auto':
            import torch
            device = '0' if torch.cuda.is_available() else 'cpu'
        if device not in ('cpu', '0'):
            raise InputError('YOLO device must be auto, cpu or 0')
        names = model.names
        name_by_id = ({int(index): name for index, name in names.items()}
                      if isinstance(names, dict) else dict(enumerate(names)))
        class_names = list(name_by_id.values())
        if checkpoint_type == 'status_type':
            rules = record.get('class_rules')
            if not isinstance(rules, dict) or set(rules) != set(class_names):
                raise InputError('Configure OK/NG rules for every class in the YOLO model')
            for name, rule in rules.items():
                if not isinstance(rule, dict) or rule.get('decision') not in ('OK', 'NG'):
                    raise InputError(f'Invalid OK/NG decision for {name}')
                if rule['decision'] == 'OK':
                    minimum, maximum = rule.get('min', 0), rule.get('max', 100000)
                    if any(isinstance(value, bool) or not isinstance(value, int) for value in (minimum, maximum)):
                        raise InputError(f'Min/Max for {name} must be integers')
                    if not 0 <= minimum <= maximum <= 100000:
                        raise InputError(f'Invalid Min/Max for {name}')
        else:
            measurement_class = record.get('measurement_class')
            if measurement_class is not None and measurement_class not in class_names:
                raise InputError('measurement_class is not in the YOLO model')
        predictions = model.predict(source=image, conf=confidence, imgsz=image_size,
                                    device=device, verbose=False)
        result = predictions[0]
        class_ids = [] if result.boxes is None else [int(item) for item in result.boxes.cls]
        try:
            counts = Counter(name_by_id[index] for index in class_ids)
        except KeyError as exc:
            raise InputError('YOLO result has an unknown class ID') from exc
        if checkpoint_type == 'measurement_type':
            measurement_class = record.get('measurement_class')
            return float(counts[measurement_class] if measurement_class else len(class_ids))
        rejected = not class_ids
        for name, rule in rules.items():
            count = counts[name]
            if rule['decision'] == 'NG':
                rejected |= count > 0
            else:
                minimum, maximum = rule.get('min', 0), rule.get('max', 100000)
                rejected |= not minimum <= count <= maximum
        return 'NG' if rejected else 'OK'

    def _infer_ocr(self, record, checkpoint_type, raw):
        if self._ocr is None:
            self._ocr = self.ocr_factory()
        result = self._ocr(raw)
        text = _normalized(' '.join(result.txts or ()))
        if checkpoint_type == 'status_type':
            expected = _normalized(record.get('expected_text', ''))
            if not expected:
                raise InputError('OCR status model needs expected_text')
            return 'OK' if text == expected else 'NG'
        numbers = re.findall(r'[-+]?\d+(?:\.\d+)?', text)
        if len(numbers) != 1:
            raise InputError('OCR measurement must contain exactly one number')
        value = float(numbers[0])
        if not math.isfinite(value):
            raise InputError('OCR measurement is not finite')
        return value
