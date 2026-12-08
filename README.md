# VoiceOS: speech-to-speech AI assistant

**Talk to an LLM and hear it answer: Whisper speech-to-text, a Gemini reply, and Kokoro text-to-speech, in a small Streamlit app.**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![Whisper](https://img.shields.io/badge/Whisper-tiny-412991?logo=openai&logoColor=white)
![Gemini](https://img.shields.io/badge/Gemini-REST-8E75B2?logo=googlegemini&logoColor=white)
![Kokoro](https://img.shields.io/badge/Kokoro-TTS-444444)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)

## How it works

```mermaid
flowchart LR
    M[Microphone recording<br/>or uploaded audio] --> W[Whisper tiny<br/>speech to text]
    W --> G[Gemini<br/>reply with last 3 turns as context]
    G --> K[Kokoro TTS<br/>4 voices]
    K --> P[Audio player in the page]
```

- **Two ways in:** record from the microphone (fixed-length recording via `sounddevice`) or upload an audio file.
- **Speech to text:** OpenAI Whisper `tiny`, run locally on CPU.
- **Reply:** Gemini over its REST API, with an editable system prompt in the sidebar and the last three exchanges as context.
- **Text to speech:** Kokoro (American English pipeline), voice picked in the sidebar (`af_heart`, `af_bella`, `am_adam`, `bf_emma`).
- **Chat history** shown on the page, with a clear button.
- A fully local variant (Qwen3 4B through Ollama instead of Gemini) is kept as a commented-out `ask_ollama` function in `app.py`.

## Run it

You need Python 3.10+, ffmpeg and PortAudio (full per-OS steps in [SETUP.md](SETUP.md)).

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env              # add GEMINI_URL and GEMINI_API_KEY
streamlit run app.py
```

Whisper and Kokoro download their model weights on first use.

## Status

Personal prototype, one file (`app.py`, ~570 lines). No tests. Latency has not been measured.
