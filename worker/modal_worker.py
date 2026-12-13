from __future__ import annotations

import modal

app = modal.App("san-storyland-render-worker-v9")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "libcairo2-dev", "pkg-config", "gcc", "espeak-ng", "libsndfile1")
    .pip_install(
        "pydantic>=2.7.0",
        "fastapi>=0.111.0",
        "uvicorn>=0.30.0",
        "httpx>=0.27.0",
        "numpy>=1.26.0",
        "pillow>=10.3.0",
        "pycairo>=1.26.0",
        "boto3>=1.34.0",
        "huggingface-hub>=0.23.0",
        "scipy>=1.13.0",
        "kokoro>=0.9.2",
        "soundfile>=0.12.1",
    )
    .add_local_dir("schemas", remote_path="/root/schemas")
    .add_local_dir("security", remote_path="/root/security")
    .add_local_dir("core", remote_path="/root/core")
    .add_local_dir("engines", remote_path="/root/engines")
    .add_local_dir("integrations", remote_path="/root/integrations")
    .add_local_dir("worker", remote_path="/root/worker")
)


@app.function(
    image=image,
    cpu=2.0,
    memory=4096,
    timeout=1800,
    secrets=[modal.Secret.from_name("san-storyland-secrets")],
)
@modal.asgi_app()
def fastapi_app():
    import sys
    if "/root" not in sys.path:
        sys.path.insert(0, "/root")
    from worker.app import app as storyland_fastapi
    return storyland_fastapi
