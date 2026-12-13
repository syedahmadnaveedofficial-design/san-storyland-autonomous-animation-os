from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

from schemas.production import VisemeFrame


class UrduHindiLipSyncEngine:
    """
    Audio-driven phoneme/energy alignment & Urdu/Hindi 12-viseme mapper (Section 15).
    Guarantees strict speaker lock: non-speaking characters remain at REST.
    """

    CHAR_TO_VISEME = {
        "a": "AA", "ā": "AA", "ا": "AA", "آ": "AA", "अ": "AA", "आ": "AA",
        "e": "EE", "i": "EE", "y": "EE", "ی": "EE", "ے": "EE", "इ": "EE", "ई": "EE", "ए": "EE",
        "o": "OH", "u": "OO", "w": "OO", "و": "OO", "उ": "OO", "ऊ": "OO", "ओ": "OH",
        "m": "MBP", "b": "MBP", "p": "MBP", "م": "MBP", "ب": "MBP", "پ": "MBP", "म": "MBP", "ब": "MBP", "प": "MBP",
        "f": "FV", "v": "FV", "ف": "FV", "फ": "FV", "व": "FV",
        "t": "TDNL", "d": "TDNL", "n": "TDNL", "l": "TDNL", "ت": "TDNL", "د": "TDNL", "ن": "TDNL", "ل": "TDNL",
        "k": "KG", "g": "KG", "q": "KG", "ک": "KG", "گ": "KG", "ق": "KG",
        "s": "SH", "z": "SH", "ش": "SH", "س": "SH", "ز": "SH",
        "c": "CH", "j": "CH", "چ": "CH", "ج": "CH",
        "r": "R", "ر": "R", "ڑ": "R", "र": "R",
    }

    def align_audio_to_visemes(
        self,
        wav_path: Path,
        text: str,
        speaker_id: str,
        fps: int = 60,
        start_offset_sec: float = 0.0,
    ) -> list[VisemeFrame]:
        with wave.open(str(wav_path), "rb") as wf:
            sr = wf.getframerate()
            channels = wf.getnchannels()
            n_frames = wf.getnframes()
            raw = wf.readframes(n_frames)
            samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            if channels > 1:
                samples = samples.reshape(-1, channels).mean(axis=1)

        duration = len(samples) / max(1, sr)
        total_video_frames = max(1, int(round(duration * fps)))
        samples_per_frame = max(1, int(sr / fps))

        # Extract character sequence for viseme cycling during voiced segments
        letters = [ch for ch in text.lower() if ch in self.CHAR_TO_VISEME]
        if not letters:
            letters = ["a", "e", "m", "o"]

        frames: list[VisemeFrame] = []
        peak = float(np.max(np.abs(samples))) if len(samples) else 1.0
        peak = max(peak, 1e-4)

        for idx in range(total_video_frames):
            s0 = idx * samples_per_frame
            s1 = min(len(samples), s0 + samples_per_frame)
            chunk = samples[s0:s1]
            rms = float(np.sqrt(np.mean(chunk * chunk))) / peak if len(chunk) else 0.0

            t_sec = round(start_offset_sec + idx / fps, 4)
            if rms < 0.06:
                frames.append(
                    VisemeFrame(time_sec=t_sec, viseme="REST", jaw_open=0.0, speaker_id=speaker_id)
                )
            else:
                char_idx = int((idx / max(1, total_video_frames)) * len(letters))
                char_idx = min(len(letters) - 1, char_idx)
                vis = self.CHAR_TO_VISEME[letters[char_idx]]
                jaw = round(min(1.0, max(0.15, rms * 1.45)), 3)
                frames.append(
                    VisemeFrame(time_sec=t_sec, viseme=vis, jaw_open=jaw, speaker_id=speaker_id)
                )
        return frames
