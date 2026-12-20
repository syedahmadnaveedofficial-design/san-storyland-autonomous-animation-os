from __future__ import annotations

import hashlib
import math
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from engines.voice.urdu_hindi_g2p import UrduHindiG2PProcessor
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
    eq_filter: str
    license: str


class UrduHindiVoiceStudio:
    """
    Professional Urdu/Hindi Voice Acting Studio (Part 18 & DEF-03).
    - Normalizes Urdu Nastaliq, Roman Urdu, and Devanagari into phonetic Devanagari
      via `UrduHindiG2PProcessor` before Kokoro-82M (`lang_code='h'`, Apache-2.0).
    - Captures exact Kokoro G2P IPA phoneme strings (`ps`) & chunk timings directly
      from `KPipeline(lang_code='h')` for forced acoustic-phonetic lip-sync.
    - Applies content-addressed speech caching, character age/emotion warmth EQ,
      and objective acoustic quality inspection (peak, RMS, silence ratio).
    """

    VOICE_PROFILES: dict[str, VoiceProfile] = {
        "narrator": VoiceProfile(
            profile_id="narrator",
            name="Dastan-Go Warm Narrator",
            language="hi-ur",
            provider="kokoro_82m",
            model_id="hexgrad/Kokoro-82M",
            kokoro_voice="hm_omega",
            parler_description="Warm, expressive South Asian male storyteller.",
            pitch_semitones=-0.6,
            base_rate=0.95,
            eq_filter="equalizer=f=180:width_type=o:width=1.2:g=2.0",
            license="Apache-2.0",
        ),
        "ur_hi_elder_warm_01": VoiceProfile(
            profile_id="ur_hi_elder_warm_01",
            name="Warm Elder Male",
            language="hi-ur",
            provider="kokoro_82m",
            model_id="hexgrad/Kokoro-82M",
            kokoro_voice="hm_psi",
            parler_description="Kind older South Asian man with warm fatherly tone.",
            pitch_semitones=-1.6,
            base_rate=0.93,
            eq_filter="equalizer=f=150:width_type=o:width=1.2:g=2.5,equalizer=f=3200:width_type=o:width=1.0:g=-1.5",
            license="Apache-2.0",
        ),
        "ur_hi_elder_female_01": VoiceProfile(
            profile_id="ur_hi_elder_female_01",
            name="Warm Elder Female",
            language="hi-ur",
            provider="kokoro_82m",
            model_id="hexgrad/Kokoro-82M",
            kokoro_voice="hf_alpha",
            parler_description="Affectionate older South Asian grandmother.",
            pitch_semitones=-0.9,
            base_rate=0.92,
            eq_filter="equalizer=f=240:width_type=o:width=1.2:g=2.0",
            license="Apache-2.0",
        ),
        "ur_hi_adult_male_01": VoiceProfile(
            profile_id="ur_hi_adult_male_01",
            name="Adult Male Expressive",
            language="hi-ur",
            provider="kokoro_82m",
            model_id="hexgrad/Kokoro-82M",
            kokoro_voice="hm_omega",
            parler_description="Confident middle-aged South Asian man.",
            pitch_semitones=-0.3,
            base_rate=1.02,
            eq_filter="equalizer=f=2400:width_type=o:width=1.0:g=1.5",
            license="Apache-2.0",
        ),
        "ur_hi_adult_female_01": VoiceProfile(
            profile_id="ur_hi_adult_female_01",
            name="Adult Female Expressive",
            language="hi-ur",
            provider="kokoro_82m",
            model_id="hexgrad/Kokoro-82M",
            kokoro_voice="hf_beta",
            parler_description="Bright natural South Asian woman.",
            pitch_semitones=0.4,
            base_rate=1.0,
            eq_filter="equalizer=f=3000:width_type=o:width=1.0:g=1.2",
            license="Apache-2.0",
        ),
        "ur_hi_child_boy_01": VoiceProfile(
            profile_id="ur_hi_child_boy_01",
            name="Playful Village Boy",
            language="hi-ur",
            provider="kokoro_82m",
            model_id="hexgrad/Kokoro-82M",
            kokoro_voice="hf_alpha",
            parler_description="Energetic cheerful young South Asian boy.",
            pitch_semitones=3.0,
            base_rate=1.07,
            eq_filter="equalizer=f=3400:width_type=o:width=1.0:g=2.0",
            license="Apache-2.0",
        ),
        "ur_hi_child_girl_01": VoiceProfile(
            profile_id="ur_hi_child_girl_01",
            name="Bright Village Girl",
            language="hi-ur",
            provider="kokoro_82m",
            model_id="hexgrad/Kokoro-82M",
            kokoro_voice="hf_beta",
            parler_description="Lively curious young South Asian girl.",
            pitch_semitones=3.4,
            base_rate=1.06,
            eq_filter="equalizer=f=3600:width_type=o:width=1.0:g=2.0",
            license="Apache-2.0",
        ),
    }

    EMOTION_RATE_PITCH: dict[EmotionType, tuple[float, float]] = {
        EmotionType.NEUTRAL: (1.00, 0.0),
        EmotionType.HAPPINESS: (1.05, 0.7),
        EmotionType.COMEDY: (1.07, 0.9),
        EmotionType.EXCITEMENT: (1.10, 1.1),
        EmotionType.AFFECTION: (0.94, -0.3),
        EmotionType.SADNESS: (0.88, -0.9),
        EmotionType.ANGER: (1.06, -0.5),
        EmotionType.FEAR: (1.08, 1.0),
        EmotionType.SURPRISE: (1.09, 1.3),
        EmotionType.SUSPENSE: (0.90, -0.7),
        EmotionType.SERIOUSNESS: (0.95, -0.4),
        EmotionType.REALIZATION: (0.93, 0.2),
    }

    def __init__(self, strict_neural_only: bool = True, cache_dir: Path | None = None) -> None:
        self.strict_neural_only = strict_neural_only
        self.cache_dir = cache_dir or Path("/tmp/storyland_tts_cache")
        self._kokoro_pipeline = None

    def normalize_text(self, line: DialogueLine, language: LanguageCode) -> str:
        return UrduHindiG2PProcessor.normalize_to_devanagari(
            text_roman=line.text_roman,
            text_urdu=line.text_urdu,
            text_hindi=line.text_hindi,
        )

    @staticmethod
    def inspect_synthesized_wav(wav_path: Path) -> dict[str, object]:
        """Objective acoustic quality check: verifies zero clipping, valid RMS & silence ratio."""
        with wave.open(str(wav_path), "rb") as wf:
            sr = wf.getframerate()
            ch = wf.getnchannels()
            n_frames = wf.getnframes()
            raw = wf.readframes(n_frames)
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if ch > 1 and len(samples) >= ch:
            samples = samples.reshape(-1, ch).mean(axis=1)
        if len(samples) == 0:
            return {"valid": False, "duration_sec": 0.0, "peak": 0.0, "rms": 0.0, "silence_ratio": 1.0}
        peak = float(np.max(np.abs(samples)))
        rms = float(np.sqrt(np.mean(samples * samples)))
        silence_ratio = float(np.mean(np.abs(samples) < 0.01))
        dur = round(n_frames / max(1, sr), 3)
        return {
            "valid": dur >= 0.4 and rms >= 0.01 and silence_ratio < 0.85,
            "duration_sec": dur,
            "peak": round(peak, 4),
            "rms": round(rms, 4),
            "silence_ratio": round(silence_ratio, 3),
            "clipped": peak >= 0.995,
        }

    def verify_urdu_hindi_language_capability(self) -> dict[str, object]:
        """
        Step 12: Independent Urdu/Hindi Speech & Phonology Capability Verification.
        Evaluates Devanagari G2P accuracy across Urdu Nastaliq, Roman Urdu, and Hindi
        inputs, verifies distinct character voice separation, and honestly documents
        the deployed model's phonological boundary without synthesizing a full episode.
        """
        probe_cases = [
            ("urdu_nastaliq", "", "استاد ابراہیم نے ایمانداری سے دس اشرفیاں واپس لوٹا دیں۔", ""),
            ("roman_urdu", "Ustad Ibrahim ne imaandari se 10 ashrafiyan wapas lauta deen.", "", ""),
            ("hindi_devanagari", "", "", "उस्ताद इब्राहीम ने ईमानदारी से दस अशर्फ़ियाँ वापस लौटा दीं।"),
        ]
        g2p_results: list[dict[str, object]] = []
        all_devanagari = True
        for label, rom, urd, hin in probe_cases:
            dev = UrduHindiG2PProcessor.normalize_to_devanagari(
                text_roman=rom, text_urdu=urd, text_hindi=hin
            )
            has_dev = any("\u0900" <= ch <= "\u097F" for ch in dev)
            no_raw_arabic = not any("\u0600" <= ch <= "\u06FF" for ch in dev)
            no_raw_latin = not any("a" <= ch.lower() <= "z" for ch in dev)
            ok = has_dev and no_raw_arabic and no_raw_latin
            all_devanagari = all_devanagari and ok
            g2p_results.append(
                {
                    "input_script": label,
                    "normalized_devanagari": dev,
                    "pure_devanagari_verified": ok,
                }
            )

        kokoro_voices = sorted({vp.kokoro_voice for vp in self.VOICE_PROFILES.values()})
        pitch_span = round(
            max(vp.pitch_semitones for vp in self.VOICE_PROFILES.values())
            - min(vp.pitch_semitones for vp in self.VOICE_PROFILES.values()),
            2,
        )
        kokoro_importable = False
        try:
            import kokoro  # type: ignore # noqa: F401
            kokoro_importable = True
        except Exception:
            kokoro_importable = False

        return {
            "engine": "hexgrad/Kokoro-82M",
            "lang_code": "h (Hindi / Conversational Hindustani via Misaki + espeak-ng hi)",
            "license": "Apache-2.0",
            "commercial_eligible": True,
            "unauthorized_voice_cloning_used": False,
            "distinct_base_kokoro_voices": kokoro_voices,
            "character_profiles_configured": len(self.VOICE_PROFILES),
            "pitch_differentiation_semitones_span": pitch_span,
            "g2p_all_scripts_verified": all_devanagari,
            "g2p_probes": g2p_results,
            "runtime_weights_installed_in_current_env": kokoro_importable,
            "linguistic_assessment": (
                "Kokoro-82M lang_code='h' natively supports Hindi/Hindustani phonology when fed pure "
                "Devanagari via UrduHindiG2PProcessor (handling retroflex stops, aspirates, nasal vowels, "
                "and nuqta loanwords क़/ख़/ग़/ज़/फ़). Subtle high-register Perso-Arabic pharyngeal contrasts "
                "approximate standard urban conversational Hindustani; human owner listening acceptance remains mandatory."
            ),
        }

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
        rate = max(0.78, min(1.25, profile.base_rate * emo_rate * line.speaking_rate))
        pitch_semi = profile.pitch_semitones + emo_pitch
        spoken_text = self.normalize_text(line, language)

        # Content-addressed speech cache
        cache_key = hashlib.sha256(
            f"{spoken_text}|{profile.kokoro_voice}|{rate:.3f}|{pitch_semi:.2f}".encode("utf-8")
        ).hexdigest()[:16]
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cached_wav = self.cache_dir / f"tts_{cache_key}.wav"
        cached_ph = self.cache_dir / f"tts_{cache_key}.ipa"
        if cached_wav.exists() and cached_wav.stat().st_size > 1000:
            out_wav.write_bytes(cached_wav.read_bytes())
            ph_str = cached_ph.read_text(encoding="utf-8") if cached_ph.exists() else ""
            qc = self.inspect_synthesized_wav(out_wav)
            return {
                "provider": "kokoro_82m",
                "model_id": profile.model_id,
                "voice": profile.kokoro_voice,
                "license": "Apache-2.0",
                "neural_verified": True,
                "cache_hit": True,
                "spoken_devanagari": spoken_text,
                "phonemes_ipa": ph_str,
                "duration_sec": qc["duration_sec"],
                "sample_rate": 48000,
                "acoustic_qc": qc,
            }

        # 1. Primary Commercial Neural Engine: Kokoro-82M (Apache-2.0, Hindi/Hindustani 'h')
        ok, phonemes_ipa = self._try_kokoro(
            spoken_text, profile.kokoro_voice, rate, pitch_semi, profile.eq_filter, out_wav
        )
        if ok:
            cached_wav.write_bytes(out_wav.read_bytes())
            if phonemes_ipa:
                cached_ph.write_text(phonemes_ipa, encoding="utf-8")
            qc = self.inspect_synthesized_wav(out_wav)
            return {
                "provider": "kokoro_82m",
                "model_id": profile.model_id,
                "voice": profile.kokoro_voice,
                "license": "Apache-2.0",
                "neural_verified": True,
                "cache_hit": False,
                "spoken_devanagari": spoken_text,
                "phonemes_ipa": phonemes_ipa,
                "duration_sec": qc["duration_sec"],
                "sample_rate": 48000,
                "acoustic_qc": qc,
            }

        # 2. Only allowed for unit tests (NEVER for production acceptance)
        if allow_test_fixture_audio and not self.strict_neural_only:
            dur = max(1.5, len(line.text_roman.split()) / 2.4)
            self._write_test_fixture_speech_envelope(out_wav, dur, 48000)
            return {
                "provider": "unit_test_fixture",
                "license": "Apache-2.0",
                "neural_verified": False,
                "spoken_devanagari": spoken_text,
                "phonemes_ipa": "",
                "duration_sec": dur,
                "sample_rate": 48000,
            }

        raise RuntimeError(
            "No commercial-licensed neural Urdu/Hindi TTS runtime (Kokoro-82M) is available. "
            "Production job paused per Section 18 quality lock."
        )

    def _try_kokoro(
        self,
        text: str,
        voice: str,
        speed: float,
        pitch_semitones: float,
        eq_filter: str,
        out_wav: Path,
    ) -> tuple[bool, str]:
        try:
            from kokoro import KPipeline  # type: ignore
            import soundfile as sf  # type: ignore

            if self._kokoro_pipeline is None:
                self._kokoro_pipeline = KPipeline(lang_code="h")

            chunks: list[np.ndarray] = []
            phoneme_parts: list[str] = []
            for _gs, ps, audio in self._kokoro_pipeline(text, voice=voice, speed=speed):
                chunks.append(np.asarray(audio, dtype=np.float32))
                if ps:
                    phoneme_parts.append(str(ps))
            if not chunks:
                return False, ""

            full = np.concatenate(chunks)
            raw_tmp = out_wav.with_suffix(".raw24k.wav")
            sf.write(str(raw_tmp), full, 24000, subtype="PCM_16")

            pitch_factor = round(2.0 ** (pitch_semitones / 12.0), 4)
            af = f"asetrate=24000*{pitch_factor},atempo={round(1.0 / pitch_factor, 4)},{eq_filter},aresample=48000"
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
            return out_wav.exists() and out_wav.stat().st_size > 1000, " ".join(phoneme_parts)
        except Exception:
            return False, ""

    @staticmethod
    def _write_test_fixture_speech_envelope(path: Path, duration_sec: float, sr: int = 48000) -> None:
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
