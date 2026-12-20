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
    timeout=900,
    max_containers=4,
    secrets=[modal.Secret.from_name("san-storyland-secrets")],
)
def render_scene_remote(scene_payload: dict) -> dict:
    """
    Parallel scene-level remote worker (Section 9).
    Synthesizes Kokoro-82M neural Urdu/Hindi audio, aligns visemes, mixes Foley +
    music bed (-14 LUFS), caches illustrated 1920x1080 background, renders native
    1080p60 MP4, and uploads the intermediate scene MP4 privately to Backblaze B2.
    """
    import shutil
    import sys
    import tempfile
    from pathlib import Path

    if "/root" not in sys.path:
        sys.path.insert(0, "/root")

    from engines.audio.mastering import AudioMasteringEngine
    from engines.lipsync.aligner import UrduHindiLipSyncEngine
    from engines.rendering.renderer import Native60FPSVectorRenderer
    from engines.voice.studio import UrduHindiVoiceStudio
    from integrations.storage.private_storage import PrivateStorageClient
    from schemas.production import CharacterAppearance, LanguageCode, SceneSpec
    from security.financial_firewall.firewall import ZeroCostFinancialFirewall

    fw = ZeroCostFinancialFirewall()
    voice_studio = UrduHindiVoiceStudio(strict_neural_only=True)
    lipsync = UrduHindiLipSyncEngine()
    audio_master = AudioMasteringEngine()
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
        line_wavs = []
        visemes = []
        voice_meta = []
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
        master_wav = work_dir / f"{scene.scene_id}_master.wav"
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
        return {
            "scene_id": scene.scene_id,
            "b2_key": b2_key,
            "duration_sec": scene.shot_duration_sec,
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
