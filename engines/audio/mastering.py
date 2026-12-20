from __future__ import annotations

import math
import subprocess
import wave
from pathlib import Path

import numpy as np


class AudioMasteringEngine:
    """
    Multi-track 48 kHz stereo audio production & mastering studio (Section 8 & 16).
    Combines dialogue/narration, original South Asian flute/tanpura background bed,
    procedural Foley SFX (crackling chulha fire, tea pouring, winter breeze, footsteps,
    morning birds), automatic dialogue ducking, and EBU R128 -14.0 LUFS / -2.0 dBTP
    PCM mastering with brickwall limiting so post-AAC 192k True Peak stays <= -1.0 dBTP.
    """

    SAMPLE_RATE = 48000

    def synthesize_original_bed(
        self, out_wav: Path, duration_sec: float, mood: str = "warm_village_flute", sfx_cues: list[str] | None = None
    ) -> Path:
        n = int(self.SAMPLE_RATE * duration_sec)
        t = np.linspace(0.0, duration_sec, n, endpoint=False)
        rng = np.random.default_rng(42)

        # 1. Soft Tanpura-inspired drone (C3 + G3)
        drone = 0.032 * np.sin(2 * math.pi * 130.81 * t) + 0.022 * np.sin(2 * math.pi * 196.0 * t)

        # 2. Emotional Raag-inspired bansuri flute melody
        notes = [261.63, 293.66, 329.63, 392.00, 440.00, 392.00, 329.63, 293.66]
        if "suspense" in mood:
            notes = [220.0, 233.08, 261.63, 233.08, 196.0, 220.0]
        elif "comedy" in mood or "playful" in mood:
            notes = [329.63, 392.00, 440.00, 523.25, 440.00, 392.00]
        step_sec = 1.4
        melody = np.zeros(n, dtype=np.float32)
        for i in range(int(math.ceil(duration_sec / step_sec))):
            s0 = int(i * step_sec * self.SAMPLE_RATE)
            s1 = min(n, int((i + 1) * step_sec * self.SAMPLE_RATE))
            seg_t = t[s0:s1] - (i * step_sec)
            freq = notes[i % len(notes)]
            env = np.sin(math.pi * np.clip(seg_t / step_sec, 0.0, 1.0)) ** 1.4
            melody[s0:s1] = 0.042 * env * np.sin(2 * math.pi * freq * seg_t)

        # 3. Synthesized Foley Ambience (chulha simmer, tea pour, village breeze, woodworking craft)
        foley = np.zeros(n, dtype=np.float32)
        cues = sfx_cues or ["village_ambience"]
        if any(c in ("simmer", "tea_pour", "chai_pour_stream", "patila_stir_simmer") for c in cues):
            noise = rng.normal(0.0, 1.0, n).astype(np.float32)
            # Soft warm kettle simmer envelope
            foley += 0.014 * noise * (0.6 + 0.4 * np.sin(2 * math.pi * 2.5 * t))
        if any(c in ("randa_wood_shave", "aari_saw_stroke", "chalk_mark_scrape") for c in cues):
            noise = rng.normal(0.0, 1.0, n).astype(np.float32)
            stroke_env = np.clip(np.sin(2 * math.pi * 1.6 * t), 0.0, 1.0) ** 1.5
            foley += 0.016 * noise * stroke_env
        if any(c in ("wood_measure_tap", "wood_joint_lock", "kulhad_ceramic_set", "brass_latch_clink") for c in cues):
            for tap_i in range(max(1, int(duration_sec // 3.0))):
                s0 = int((tap_i * 3.0 + 0.6) * self.SAMPLE_RATE)
                s1 = min(n, s0 + int(0.06 * self.SAMPLE_RATE))
                if s1 > s0:
                    tt = np.linspace(0.0, (s1 - s0) / self.SAMPLE_RATE, s1 - s0)
                    wood_tap = np.exp(-45.0 * tt) * np.sin(2 * math.pi * 420.0 * tt)
                    foley[s0:s1] += 0.028 * wood_tap
        if "village_ambience" in cues:
            # Gentle morning bird chirps every ~4.5s
            for b in range(int(duration_sec // 4.5)):
                s0 = int((b * 4.5 + 1.0) * self.SAMPLE_RATE)
                s1 = min(n, s0 + int(0.18 * self.SAMPLE_RATE))
                if s1 > s0:
                    bt = np.linspace(0.0, (s1 - s0) / self.SAMPLE_RATE, s1 - s0)
                    chirp = np.sin(2 * math.pi * (2400 + 900 * bt) * bt) * np.sin(math.pi * bt / max(bt[-1], 1e-3))
                    foley[s0:s1] += 0.020 * chirp

        mix = np.clip(drone + melody + foley, -0.8, 0.8)
        pcm = (mix * 32767.0).astype(np.int16)
        stereo = np.column_stack([pcm, pcm]).ravel()
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(out_wav), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(self.SAMPLE_RATE)
            wf.writeframes(stereo.tobytes())
        return out_wav

    def mix_and_master_scene(
        self,
        dialogue_wavs: list[tuple[Path, float]],
        total_duration_sec: float,
        music_mood: str,
        out_master_wav: Path,
        sfx_cues: list[str] | None = None,
    ) -> Path:
        n_total = max(1, int(round(total_duration_sec * self.SAMPLE_RATE)))
        voice_track = np.zeros((n_total, 2), dtype=np.float32)
        cursor = int(0.4 * self.SAMPLE_RATE)

        for wav_path, pause_sec in dialogue_wavs:
            with wave.open(str(wav_path), "rb") as wf:
                ch = wf.getnchannels()
                raw = wf.readframes(wf.getnframes())
                arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                if ch == 1:
                    arr = np.column_stack([arr, arr])
                else:
                    arr = arr.reshape(-1, ch)[:, :2]
            end = min(n_total, cursor + len(arr))
            if end > cursor:
                voice_track[cursor:end] += arr[: end - cursor]
            cursor = end + int(pause_sec * self.SAMPLE_RATE)

        bed_wav = out_master_wav.with_suffix(".bed.wav")
        self.synthesize_original_bed(bed_wav, total_duration_sec, music_mood, sfx_cues=sfx_cues)
        with wave.open(str(bed_wav), "rb") as wf:
            bed = (
                np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
                .astype(np.float32)
                .reshape(-1, 2)
                / 32768.0
            )
        bed = bed[:n_total] if len(bed) >= n_total else np.pad(bed, ((0, n_total - len(bed)), (0, 0)))

        speech_env = np.abs(voice_track).mean(axis=1)
        duck = np.where(speech_env > 0.015, 0.22, 0.65)[:, None]
        raw_mix = np.clip(voice_track * 0.92 + bed * duck, -0.98, 0.98)

        pre_master = out_master_wav.with_suffix(".pre.wav")
        with wave.open(str(pre_master), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(self.SAMPLE_RATE)
            wf.writeframes((raw_mix * 32767.0).astype(np.int16).tobytes())

        subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(pre_master),
                "-af", "loudnorm=I=-14.0:TP=-2.0:LRA=11,alimiter=limit=0.79:attack=5:release=50:level=disabled",
                "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le",
                str(out_master_wav),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        bed_wav.unlink(missing_ok=True)
        pre_master.unlink(missing_ok=True)
        return out_master_wav
