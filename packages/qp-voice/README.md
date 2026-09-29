# qp-voice

Speech in, speech out. Import name: `qp_voice`. Both classes are heavy; the API creates them lazily on
first use and unloads the speech-to-text model when the last interview session ends.

| Module | Purpose |
|---|---|
| `speech_to_text.py` | `SpeechToText`: decodes Opus audio with **ffmpeg**, transcribes with **Qwen3-ASR-0.6B** (loaded from a local `Qwen3-ASR-0.6B/` folder, CPU, float32) and returns `{transcript, stutter_flag, disfluency_rate, details}` via `transcribe_and_analyze`. Also `analyze_disfluencies` (adjacent / windowed / phrase repetitions, fillers) and `combine_stress_signals` (browser model + stutter flag → `not_stressed / mild / stressed / highly_stressed`). |
| `text_to_speech.py` | `TextToSpeech`: Pocket-TTS (`alba` voice) → WAV bytes. |
| `testing.py` | Import-time benchmark scratch script; not part of the library. |

## Requirements

* `ffmpeg` on `PATH`.
* The Qwen3-ASR weights in `Qwen3-ASR-0.6B/` (git-ignored) in the working directory of the server.

No automated tests cover this package yet (the API tests stub `get_tts` / `get_stt`).
