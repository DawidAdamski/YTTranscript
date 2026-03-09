# yttranscript

Small CLI for transcribing Polish video or audio files with Whisper.

## Setup

```powershell
uv venv
.venv\Scripts\activate
uv pip install -e .
```

## Usage

Transcribe a file and save a plain text transcript next to it:

```powershell
yttranscript "video\your-file.mp4"
```

Choose a different model or output path:

```powershell
yttranscript "video\your-file.mp4" --model large-v3 --output transcript.txt
```

Force CPU if needed:

```powershell
yttranscript "video\your-file.mp4" --device cpu
```

Generate subtitles too:

```powershell
yttranscript "video\your-file.mp4" --srt
```

## Notes

- Default language is Polish (`pl`).
- Default model is `large-v3`.
- Default device is `auto`: the CLI tries CUDA first and falls back to CPU automatically.
- The first run will download the selected Whisper model.
