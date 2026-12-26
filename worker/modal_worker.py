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
    memory=2048,
    timeout=900,
    max_containers=4,
    secrets=[modal.Secret.from_name("san-storyland-secrets")],
)
def render_scene_remote(scene_payload: dict) -> dict:
    """
    Parallel scene-level remote worker (Section 9).
    Supports reusing pre-synthesized Gate B/F master audio & Viterbi visemes from private
    Backblaze B2 (skipping redundant 12x Kokoro-82M cold loads), or synthesizing on demand,
    caches illustrated 1920x1080 assets via SHA-256 CAS, renders native 1080p60 MP4 with
    double-buffered FFmpeg `-tune animation`, and uploads privately to Backblaze B2.
    """
    import shutil
    import sys
    import tempfile
    import time as _time
    from pathlib import Path

    if "/root" not in sys.path:
        sys.path.insert(0, "/root")

    t0 = _time.monotonic()
    from engines.audio.mastering import AudioMasteringEngine
    from engines.lipsync.aligner import UrduHindiLipSyncEngine
    from engines.rendering.renderer import Native60FPSVectorRenderer
    from engines.voice.studio import UrduHindiVoiceStudio
    from integrations.storage.private_storage import PrivateStorageClient
    from schemas.production import CharacterAppearance, LanguageCode, SceneSpec, VisemeFrame
    from security.financial_firewall.firewall import ZeroCostFinancialFirewall

    fw = ZeroCostFinancialFirewall()
    renderer = Native60FPSVectorRenderer(firewall=fw)
    storage = PrivateStorageClient(fw)

    job_id = scene_payload["job_id"]
    lang = LanguageCode(scene_payload["language"])
    width = int(scene_payload.get("width", 1920))
    height = int(scene_payload.get("height", 1080))
    fps = int(scene_payload.get("fps", 60))
    scene = SceneSpec(**scene_payload["scene"])
    chars_by_id = {
        k: CharacterAppearance(**v) for k, v in scene_payload["characters_by_id"].items()
    }

    work_dir = Path(tempfile.mkdtemp(prefix=f"sc_{job_id}_{scene.scene_id}_"))
    try:
        voice_meta = list(scene_payload.get("voice_meta") or [])
        master_wav = work_dir / f"{scene.scene_id}_master.wav"
        precomputed_audio_b2_key = scene_payload.get("master_audio_b2_key")
        precomputed_visemes = scene_payload.get("visemes")

        if precomputed_audio_b2_key and precomputed_visemes is not None:
            storage.download_private_file(str(precomputed_audio_b2_key), master_wav)
            visemes = [VisemeFrame(**vf) for vf in precomputed_visemes]
        else:
            voice_studio = UrduHindiVoiceStudio(strict_neural_only=True)
            lipsync = UrduHindiLipSyncEngine()
            audio_master = AudioMasteringEngine()
            line_wavs = []
            visemes = []
            cursor_sec = 0.4

            for ln in scene.dialogue:
                wav_path = work_dir / f"{ln.line_id}.wav"
                v_profile = (
                    "narrator"
                    if ln.is_narration
                    else (chars_by_id[ln.speaker_id].voice_profile_id if ln.speaker_id in chars_by_id else "narrator")
                )
                meta = voice_studio.synthesize_line(ln, v_profile, lang, wav_path)
                voice_meta.append(meta)
                dur = float(meta["duration_sec"])
                ln.duration_sec = dur
                line_wavs.append((wav_path, ln.pause_after_sec))
                if not ln.is_narration:
                    ph_ipa = str(meta.get("phonemes_ipa") or "") or None
                    try:
                        visemes.extend(
                            lipsync.align_audio_to_visemes(
                                wav_path,
                                ln.text_roman,
                                ln.speaker_id,
                                fps=fps,
                                start_offset_sec=cursor_sec,
                                kokoro_phonemes=ph_ipa,
                            )
                        )
                    except TypeError:
                        visemes.extend(
                            lipsync.align_audio_to_visemes(
                                wav_path, ln.text_roman, ln.speaker_id, fps=fps, start_offset_sec=cursor_sec
                            )
                        )
                cursor_sec += dur + ln.pause_after_sec

            scene.shot_duration_sec = round(max(3.0, cursor_sec + 0.4), 2)
            audio_master.mix_and_master_scene(
                line_wavs, scene.shot_duration_sec, scene.music_mood, master_wav, sfx_cues=scene.sound_effects
            )

        out_mp4 = work_dir / f"{scene.scene_id}.mp4"
        stats = renderer.render_scene(
            scene=scene,
            characters_by_id=chars_by_id,
            viseme_timeline=visemes,
            master_audio_wav=master_wav,
            out_mp4=out_mp4,
            width=width,
            height=height,
            fps=fps,
            job_id=job_id,
            allow_internal_placeholder=False,
        )

        b2_key = f"jobs/{job_id}/scenes/{scene.scene_id}.mp4"
        storage.upload_private_file(out_mp4, b2_key, "video/mp4", job_id=job_id)
        wall_sec = round(_time.monotonic() - t0, 3)
        # Modal published pricing: $0.0000131/vCPU-sec * 2 + $0.00000222/GiB-sec * 2 = $0.00003064/sec
        est_usd = round(wall_sec * 0.00003064, 6)
        return {
            "scene_id": scene.scene_id,
            "b2_key": b2_key,
            "duration_sec": scene.shot_duration_sec,
            "wall_clock_sec": wall_sec,
            "estimated_modal_usd": est_usd,
            "reused_precomputed_audio": bool(precomputed_audio_b2_key),
            "voice_meta": voice_meta,
            "render_stats": stats,
        }
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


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
