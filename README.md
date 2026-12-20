# Digi Studio — Local AI backend (EE471 Mini Project 4)

Flask serves the mobile app from a Windows computer on the same Wi-Fi network.
SmolLM2-360M-Instruct generates chat replies and painting prompts locally. Stable
Diffusion Turbo generates 512 × 512 PNG images on the computer, using CUDA when available.
The model weights are downloaded from Hugging Face on first use. The GTX 1660 Ti uses float32 inference with sequential CPU offloading to prevent half-precision NaNs and fit available VRAM.

## Run

Install Python 3.12, then in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python app.py
```

Use the computer's Wi-Fi IPv4 address (for example `http://192.168.1.100:5009`)
in the Flutter app settings. Allow TCP 5009 on the private Windows network.

## API

| Method | Endpoint | Body | Response |
| --- | --- | --- | --- |
| GET | /health | | Model IDs and status |
| POST | /api/chat | JSON `message`, optional `history` | `reply`, `model` |
| POST | /api/generate-image | JSON `prompt` | Base64 PNG in `image`, dimensions, engine |

Example chat request:
```json
{"message":"Create a painting prompt of a starry seaside village","history":[]}
```

The app decodes the PNG directly into bytes before uploading it to the cloud backend.
Models load once on demand; a lock serializes inference to fit the laptop's GPU memory.
