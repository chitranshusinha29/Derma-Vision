import os
import platform
import subprocess
from gtts import gTTS

# ElevenLabs SDK (new style)
try:
    from elevenlabs import ElevenLabs  # modern import path
    _ELEVENLABS_IMPORT_OK = True
except Exception:
    _ELEVENLABS_IMPORT_OK = False

ELEVENLABS_API_KEY = os.environ.get("ELEVENLABS_API_KEY")

def _play_audio_cross_platform(output_filepath: str) -> None:
    """
    Play the audio file cross-platform.
    On Windows we try to convert to WAV if native player is used (optional).
    """
    os_name = platform.system()
    try:
        if os_name == "Darwin":  # macOS
            subprocess.run(['afplay', output_filepath], check=False)
        elif os_name == "Windows":
            # Optional WAV conversion if you really want to play via SoundPlayer.
            # Most Windows setups can play MP3 directly via 'start'.
            try:
                subprocess.run(['powershell', '-c', f'Start-Process -FilePath "{output_filepath}"'], check=False)
            except Exception:
                pass
        elif os_name == "Linux":
            # Try default 'xdg-open' which delegates to the system player.
            subprocess.run(['xdg-open', output_filepath], check=False)
    except Exception as e:
        print(f"[WARN] Could not auto-play audio: {e}")

def text_to_speech_with_gtts(input_text: str, output_filepath: str) -> str:
    """
    Fallback TTS using Google gTTS. Always writes an MP3 file.
    """
    language = "en"
    tts = gTTS(text=input_text, lang=language, slow=False)
    tts.save(output_filepath)
    _play_audio_cross_platform(output_filepath)
    return output_filepath

def text_to_speech_with_elevenlabs(input_text: str, output_filepath: str) -> str:
    """
    TTS using ElevenLabs. Uses the new SDK method. Falls back to gTTS on any error.
    Always returns a valid MP3 path that exists.
    """
    # If no key or import failed, fallback immediately
    if not ELEVENLABS_API_KEY or not _ELEVENLABS_IMPORT_OK:
        print("[INFO] ElevenLabs unavailable. Falling back to gTTS.")
        return text_to_speech_with_gtts(input_text, output_filepath)

    try:
        client = ElevenLabs(api_key=ELEVENLABS_API_KEY)

        # ===== New SDK pattern =====
        # Pick a voice_id (Aria is an example; replace with a voice you own if needed)
        # You can also list voices via client.voices.get_all() if you want.
        voice_id = "Aria"  # works for classic named voices on many accounts; else use a specific voice_id string
        model_id = "eleven_turbo_v2"

        # Streamed generator; we need to write chunks to a file.
        audio_stream = client.text_to_speech.convert(
            voice_id=voice_id,
            model_id=model_id,
            text=input_text,
            output_format="mp3_22050_32"
        )

        # Ensure directory exists
        os.makedirs(os.path.dirname(output_filepath) or ".", exist_ok=True)

        with open(output_filepath, "wb") as f:
            for chunk in audio_stream:
                if chunk:
                    f.write(chunk)

        # Quick sanity check: if file is empty for some reason, fallback
        if not os.path.exists(output_filepath) or os.path.getsize(output_filepath) == 0:
            print("[WARN] ElevenLabs returned empty audio. Falling back to gTTS.")
            return text_to_speech_with_gtts(input_text, output_filepath)

        _play_audio_cross_platform(output_filepath)
        return output_filepath

    except AttributeError:
        # Older code path (very old SDKs used client.generate). Try it, then fallback.
        try:
            # Lazy import to support older versions that expose this API:
            from elevenlabs import save  # type: ignore
            client = ElevenLabs(api_key=ELEVENLABS_API_KEY)
            audio = client.generate(
                text=input_text,
                voice="Aria",
                output_format="mp3_22050_32",
                model="eleven_turbo_v2",
            )
            save(audio, output_filepath)
            _play_audio_cross_platform(output_filepath)
            return output_filepath
        except Exception as e2:
            print(f"[WARN] ElevenLabs legacy path failed: {e2}. Falling back to gTTS.")
            return text_to_speech_with_gtts(input_text, output_filepath)

    except Exception as e:
        print(f"[WARN] ElevenLabs error: {e}. Falling back to gTTS.")
        return text_to_speech_with_gtts(input_text, output_filepath)

# Manual test
if __name__ == "__main__":
    sample_text = "Hi, this is a quick voice test from Derma Vision."
    out = text_to_speech_with_elevenlabs(sample_text, "elevenlabs_testing.mp3")
    print("Wrote:", out)
