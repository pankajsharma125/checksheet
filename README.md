# Standalone Odoo Vision Checksheet API

This folder is an independent Ubuntu backend. It does not import or need Vision 3.0, its database, UI, or Windows files. You upload your own trained `best.pt` files into `models/`, map each Odoo `ML_model` name in `models.json`, and run this service. Inference happens on the Ubuntu host.

## 1. Install on Ubuntu

Use Ubuntu with Python 3.11 or newer. In MobaXterm, connect as root, run `mkdir -p /opt/odoo-vision-api`, then upload the **contents** of this folder through MobaXterm's SFTP pane into `/opt/odoo-vision-api` (not into a nested folder). From the Ubuntu shell:

```bash
cd /opt/odoo-vision-api
sudo apt update
sudo apt install -y python3 python3-venv python3-pip libgl1 libglib2.0-0
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# If using an NVIDIA GPU, install the matching CUDA PyTorch wheel here.
python -m pip install -r requirements.txt
```

For NVIDIA GPU inference, install a matching CUDA-enabled PyTorch wheel **before** `requirements.txt`, using the command from the [official PyTorch Linux selector](https://pytorch.org/get-started/locally/). Then verify `python -c 'import torch; print(torch.cuda.is_available())'`. Without CUDA, YOLO uses CPU. OCR uses RapidOCR with ONNX Runtime CPU in this small service.

## 2. Upload and map models

Upload your weights over SSH/SCP or your cloud platform's file manager, for example to `models/best.pt`. Model files are never accepted from the public API.

Check the exact class names stored in your weights:

```bash
python -c "from ultralytics import YOLO; print(YOLO('models/best.pt').names)"
```

Edit `models.json` using `models.example.json` as a guide. Replace the example class names with the **exact** classes from your weights. You can add as many named mappings as needed; the Odoo `ML_model` field selects one mapping by exact name. `models.json` starts as `{}` so no made-up class rules are active. The API reads the mapping on each request, and reloads a changed `.pt` file when its modification time changes.

Mapping types:

- **YOLO + `status_type`:** configure `class_rules` for **every** trained class. An NG class detected at least once makes the value `"NG"`. Each OK class must meet its `min` and `max` count. Zero detections also gives `"NG"`.
- **YOLO + `measurement_type`:** returns the count of `measurement_class` as a float. If omitted, returns the total number of detections as a float. This is an object count, not a physical length or dimension.
- **OCR + `status_type`:** set `expected_text`. OCR text must match after whitespace normalization for `"OK"`; otherwise it is `"NG"`.
- **OCR + `measurement_type`:** returns a float only when OCR finds exactly one number. No number or multiple numbers produce HTTP 400, so Odoo does not receive a guessed measurement.

The bundled RapidOCR models handle the OCR modes. Custom OCR weights and physical dimension calibration are not part of this small backend.

## 3. Start the API

The service reads `VISION_API_KEY` from its `.env` file automatically when the file exists. It is retained as a server-side constant, but the Odoo endpoint does **not** request or validate a key: Odoo sends only the four fields below. If you keep `.env`, keep it private. Start the API with:

```bash
uvicorn app:app --host 0.0.0.0 --port 8009 --workers 1
```

Port **8009** is the service port. With the server firewall allowing it, the direct test URL is `http://SERVER_IP:8009/api/v3/odoo-checksheet`. `0.0.0.0` makes Uvicorn listen on the server's network interfaces. Because the four-field Odoo contract has no caller credential, this endpoint is unauthenticated: restrict access to Odoo's source IP at the firewall or reverse proxy before public production use. Use HTTPS for image privacy. Keep one Uvicorn worker for the single shared inference lock and model cache. The optional `odoo-vision-api.service.example` is a systemd template already set to port 8009; update its path and service user before enabling it. The service does not start automatically merely by copying this folder.

On the current MobaXterm server shown in the screenshots, the files are under `/root/vision_odoo_checksheet` instead of `/opt/odoo-vision-api`. Run commands from that actual folder. Do not use the `/opt/...` systemd template unchanged on that layout.

`GET /health` checks whether the process is running. FastAPI also exposes `/docs` and `/openapi.json` for the API schema. Health does not prove that uploaded weights or OCR inference are ready.

### Keep it running with systemd

After placing this folder at `/opt/odoo-vision-api`, installing its `.venv`, creating `.env`, and creating a Linux service user named `vision`, run as root:

```bash
chown -R vision:vision /opt/odoo-vision-api
chmod 600 /opt/odoo-vision-api/.env
cp /opt/odoo-vision-api/odoo-vision-api.service.example /etc/systemd/system/odoo-vision-api.service
systemctl daemon-reload
systemctl enable --now odoo-vision-api
systemctl status --no-pager odoo-vision-api
curl http://127.0.0.1:8009/health
```

Before running these commands, check `ss -ltnp '( sport = :8009 )'` to ensure another service is not already listening on port 8009. The `vision` service user can be created with `useradd --system --home /opt/odoo-vision-api --shell /usr/sbin/nologin vision` when it does not exist. Check your cloud firewall and Ubuntu firewall separately if the local health check works but the remote address cannot connect.

## 4. Odoo request and response

`POST /api/v3/odoo-checksheet` with `multipart/form-data` and a 30-second client timeout. The request contains only these four fields; no API-key header is needed.

| Field | Type | Required value |
| --- | --- | --- |
| `checkpoint_line_id` | String | Hyphenated UUID, echoed unchanged. |
| `checkpoint_type` | String | `status_type` or `measurement_type`. |
| `ML_model` | String | Name configured in `models.json`. |
| `image` | File | JPG or PNG; up to 15 MB and 25 megapixels. |

HTTP 200 responses have exactly these two keys:

```json
{"checkpoint_line_id":"a3f9c2e1-4b8d-4e7f-9c12-123456789abc","value":"OK"}
```

```json
{"checkpoint_line_id":"a3f9c2e1-4b8d-4e7f-9c12-123456789abc","value":12.45}
```

Error responses use FastAPI's `detail` key: 400 for invalid input/configuration or ambiguous OCR measurement, 429 when inference is busy, and 500 for a model runtime failure. Odoo should process the value only on HTTP 200. Large uploads can be rejected. The first request for each model may take longer because the weights and OCR engine are loaded then; warm up each mapping before Odoo begins its 30-second timeout workflow.

If Odoo reports `Read timed out (read timeout=30)`, check the Ubuntu console for `Inference request model=... type=... elapsed=...s`. A warm model taking more than 30 seconds needs profiling on that host; check CPU/GPU availability, server load, image size, and model size. Invalid YOLO class rules are checked before prediction, so they return HTTP 400 without spending time on detection. A test `checkpoint_line_id` must be a real hyphenated UUID such as `a3f9c2e1-4b8d-4e7f-9c12-123456789abc`; `st1222` returns HTTP 400 before inference.

## 5. Test from the Ubuntu machine

In a second terminal, activate the environment, load `.env`, and run:

```bash
source .venv/bin/activate
python test_request.py sample.jpg part_status status_type
python test_request.py sample.jpg size_reading measurement_type
```

To test via the public domain, set `VISION_URL=https://YOUR_DOMAIN` first. The API uses the same contract for local and remote callers. A valid model response within 30 seconds depends on the actual weights, image size, CPU/GPU, and server load; test this on your Ubuntu host. HTTPS protects images in transit.

## Files

- `app.py`: FastAPI request, UUID validation, optional `.env` loading, and exact two-field response.
- `inference.py`: image checks, model mapping, YOLO/OCR inference, and decision logic.
- `models.json`: your active Odoo model-name mappings.
- `models.example.json`: editable examples; class names are illustrative only.
- `models/`: upload `.pt` files here.
- `test_request.py`: sends a real multipart request to your running service.
