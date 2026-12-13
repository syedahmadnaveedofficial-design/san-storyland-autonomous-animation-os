from __future__ import annotations

import math
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from schemas.production import DialogueLine, EmotionType, LanguageCode


@dataclass
class VoiceProfile:
    profile_id: str
    name: str
    language: str
    provider: str
    model_id: str
    kokoro_voice: str
    parler_description: str
    pitch_semitones: float
    base_rate: float
    license: str


class UrduHindiVoiceStudio:
    """
    Professional Urdu/Hindi Voice Acting Studio (Section 14).
    Supports Roman Urdu/Hindi, Urdu script, and Devanagari with pronunciation
    normalization, persistent character voice profiles, emotional direction,
    and commercial-licensed Apache-2.0 neural TTS (Kokoro-82M / Indic Parler-TTS).
    """

    PRONUNCIATION_DICT = {
        "chai": "चाए",
        "elaichi": "इलायची",
        "imaandari": "ईमानदारी",
        "chacha": "चाचा",
        "sardi": "सर्दी",
        "mohallay": "मोहल्ले",
        "barkat": "बरकत",
        "amaanat": "अमानत",
    }

    VOICE_PROFILES: dict[str, VoiceProfile] = {
        "narrator": VoiceProfile(
            profile_id="narrator",
            name="Dastan-Go Warm Narrator",
            language="hi-ur",
            provider="kokoro_82m",
            model_id="hexgrad/Kokoro-82M",
            kokoro_voice="hm_omega",
            parler_description="A warm, expressive South Asian male storyteller speaking clearly at a steady pace with studio audio quality.",
            pitch_semitones=-0.5,
            base_rate=0.96,
            license="Apache-2.0",
        ),
        "ur_hi_elder_warm_01": VoiceProfile(
            profile_id="ur_hi_elder_warm_01",
            name="Chacha Warm Elder Male",
            language="hi-ur",
            provider="kokoro_82m",
            model_id="hexgrad/Kokoro-82M",
            kokoro_voice="hm_psi",
            parler_description="A kind older South Asian man with a warm, fatherly voice and gentle humor.",
            pitch_semitones=-1.5,
            base_rate=0.94,
            license="Apache-2.0",
        ),
        "ur_hi_elder_female_01": VoiceProfile(
            profile_id="ur_hi_elder_female_01",
            name="Amma Warm Elder Female",
            language="hi-ur",
            provider="kokoro_82m",
            model_id="hexgrad/Kokoro-82M",
            kokoro_voice="hf_alpha",
            parler_description="An affectionate older South Asian grandmother speaking with heartfelt warmth.",
            pitch_semitones=-0.8,
            base_rate=0.93,
            license="Apache-2.0",
        ),
        "ur_hi_adult_male_01": VoiceProfile(
            profile_id="ur_hi_adult_male_01",
            name="Adult Male Expressive",
            language="hi-ur",
            provider="kokoro_82m",
            model_id="hexgrad/Kokoro-82M",
            kokoro_voice="hm_omega",
            parler_description="A confident middle-aged South Asian man with sharp comic and dramatic timing.",
            pitch_semitones=-0.4,
            base_rate=1.02,
            license="Apache-2.0",
        ),
        "ur_hi_adult_female_01": VoiceProfile(
            profile_id="ur_hi_adult_female_01",
            name="Adult Female Expressive",
            language="hi-ur",
            provider="kokoro_82m",
            model_id="hexgrad/Kokoro-82M",
            kokoro_voice="hf_beta",
            parler_description="A bright, natural South Asian woman speaking clearly with emotional depth.",
            pitch_semitones=0.5,
            base_rate=1.0,
            license="Apache-2.0",
        ),
        "ur_hi_child_boy_01": VoiceProfile(
            profile_id="ur_hi_child_boy_01",
            name="Playful Village Boy",
            language="hi-ur",
            provider="kokoro_82m",
            model_id="hexgrad/Kokoro-82M",
            kokoro_voice="hf_alpha",
            parler_description="An energetic, cheerful young South Asian boy speaking playfully.",
            pitch_semitones=3.2,
            base_rate=1.08,
            license="Apache-2.0",
        ),
        "ur_hi_child_girl_01": VoiceProfile(
            profile_id="ur_hi_child_girl_01",
            name="Bright Village Girl",
            language="hi-ur",
            provider="kokoro_82m",
            model_id="hexgrad/Kokoro-82M",
            kokoro_voice="hf_beta",
            parler_description="A lively, curious young South Asian girl speaking clearly.",
            pitch_semitones=3.6,
            base_rate=1.07,
            license="Apache-2.0",
        ),
    }

    EMOTION_RATE_PITCH: dict[EmotionType, tuple[float, float]] = {
        EmotionType.NEUTRAL: (1.00, 0.0),
        EmotionType.HAPPINESS: (1.06, 0.8),
        EmotionType.COMEDY: (1.08, 1.0),
        EmotionType.EXCITEMENT: (1.12, 1.2),
        EmotionType.AFFECTION: (0.94, -0.3),
        EmotionType.SADNESS: (0.88, -1.0),
        EmotionType.ANGER: (1.07, -0.6),
        EmotionType.FEAR: (1.09, 1.1),
        EmotionType.SURPRISE: (1.10, 1.5),
        EmotionType.SUSPENSE: (0.90, -0.8),
        EmotionType.SERIOUSNESS: (0.95, -0.5),
        EmotionType.REALIZATION: (0.93, 0.2),
    }

    def __init__(self, strict_neural_only: bool = True) -> None:
        self.strict_neural_only = strict_neural_only
        self._kokoro_pipeline = None

    def normalize_text(self, line: DialogueLine, language: LanguageCode) -> str:
        # Prefer Devanagari for Kokoro-82M Hindi/Hindustani phonemization when available
        if line.text_hindi.strip():
            return line.text_hindi.strip()
        if language == LanguageCode.URDU and line.text_urdu.strip():
            return line.text_urdu.strip()
        text = line.text_roman.strip()
        for src, dst in self.PRONUNCIATION_DICT.items():
            text = text.replace(src, dst)
        return text

    def synthesize_line(
        self,
        line: DialogueLine,
        voice_profile_id: str,
        language: LanguageCode,
        out_wav: Path,
        allow_test_fixture_audio: bool = False,
    ) -> dict[str, object]:
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        profile = self.VOICE_PROFILES.get(voice_profile_id, self.VOICE_PROFILES["narrator"])
        emo_rate, emo_pitch = self.EMOTION_RATE_PITCH.get(line.emotion, (1.0, 0.0))
        rate = max(0.75, min(1.30, profile.base_rate * emo_rate * line.speaking_rate))
        pitch_semi = profile.pitch_semitones + emo_pitch
        spoken_text = self.normalize_text(line, language)

        # 1. Primary Commercial Neural Engine: Kokoro-82M (Apache-2.0, Hindi/Hindustani 'h')
        if self._try_kokoro(spoken_text, profile.kokoro_voice, rate, pitch_semi, out_wav):
            dur = self._wav_duration(out_wav)
            return {
                "provider": "kokoro_82m",
                "license": "Apache-2.0",
                "neural_verified": True,
                "duration_sec": dur,
                "sample_rate": 48000,
            }

        # 2. Only allowed for unit tests (NEVER for production acceptance — Section 14/21)
        if allow_test_fixture_audio and not self.strict_neural_only:
            dur = max(1.5, len(line.text_roman.split()) / 2.4)
            self._write_test_fixture_speech_envelope(out_wav, dur, 48000)
            return {
                "provider": "unit_test_fixture",
                "license": "Apache-2.0",
                "neural_verified": False,
                "duration_sec": dur,
                "sample_rate": 48000,
            }

        raise RuntimeError(
            "No commercial-licensed neural Urdu/Hindi TTS runtime (Kokoro-82M / Indic Parler-TTS) "
            "is available in this environment. Production job paused per Section 14/21 quality lock."
        )

    def _try_kokoro(
        self, text: str, voice: str, speed: float, pitch_semitones: float, out_wav: Path
    ) -> bool:
        try:
            from kokoro import KPipeline  # type: ignore
            import soundfile as sf  # type: ignore

            if self._kokoro_pipeline is None:
                self._kokoro_pipeline = KPipeline(lang_code="h")

            chunks: list[np.ndarray] = []
            for _, _, audio in self._kokoro_pipeline(text, voice=voice, speed=speed):
                chunks.append(np.asarray(audio, dtype=np.float32))
            if not chunks:
                return False

            full = np.concatenate(chunks)
            raw_tmp = out_wav.with_suffix(".raw24k.wav")
            sf.write(str(raw_tmp), full, 24000, subtype="PCM_16")

            # Resample cleanly to 48kHz stereo + apply subtle character pitch shift via FFmpeg
            pitch_factor = round(2.0 ** (pitch_semitones / 12.0), 4)
            af = f"asetrate=24000*{pitch_factor},atempo={round(1.0 / pitch_factor, 4)},aresample=48000"
            subprocess.run(
                [
                    "ffmpeg", "-y", "-i", str(raw_tmp),
                    "-af", af, "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le",
                    str(out_wav),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            raw_tmp.unlink(missing_ok=True)
            return out_wav.exists() and out_wav.stat().st_size > 1000
        except Exception:
            return False

    @staticmethod
    def _wav_duration(path: Path) -> float:
        with wave.open(str(path), "rb") as wf:
            return round(wf.getnframes() / max(1, wf.getframerate()), 3)

    @staticmethod
    def _write_test_fixture_speech_envelope(path: Path, duration_sec: float, sr: int = 48000) -> None:
        # Deterministic syllable-envelope test waveform strictly for CI unit tests
        n = int(sr * duration_sec)
        t = np.linspace(0.0, duration_sec, n, endpoint=False)
        env = np.clip(np.sin(2 * math.pi * 3.2 * t), 0.0, 1.0)
        sig = 0.25 * env * (np.sin(2 * math.pi * 180 * t) + 0.5 * np.sin(2 * math.pi * 360 * t))
        pcm = (sig * 32767.0).astype(np.int16)
        stereo = np.column_stack([pcm, pcm]).ravel()
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(stereo.tobytes())
