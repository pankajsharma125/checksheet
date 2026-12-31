"""Send one Odoo-compatible multipart request to a running service."""

import os
from pathlib import Path
import sys
import uuid

import requests


if len(sys.argv) != 4:
    raise SystemExit('Usage: python test_request.py IMAGE.jpg MODEL_NAME status_type|measurement_type')

image_path = Path(sys.argv[1])
model_name = sys.argv[2]
checkpoint_type = sys.argv[3]
base_url = os.environ.get('VISION_URL', 'http://127.0.0.1:8009').rstrip('/')
with image_path.open('rb') as photo:
    response = requests.post(
        base_url + '/api/v3/odoo-checksheet',
        data={'checkpoint_line_id': str(uuid.uuid4()), 'checkpoint_type': checkpoint_type,
              'ML_model': model_name},
        files={'image': (image_path.name, photo, 'image/jpeg' if image_path.suffix.lower() in ('.jpg', '.jpeg') else 'image/png')},
        timeout=30,
    )
print('HTTP', response.status_code)
print(response.text)
response.raise_for_status()
