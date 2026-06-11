# Qwen3-TTS server (streaming)

Server TTS standalone per il voice-helpdesk, basato su
[faster-qwen3-tts](https://github.com/andimarafioti/faster-qwen3-tts)
(Qwen3-TTS accelerato con CUDA graphs) con voice cloning e **streaming reale**:
l'audio esce a chunk durante la generazione, non a frase finita.

## Setup

1. Mettere in `voices/ref.wav` il campione della voce da clonare: **3-10 secondi puliti**,
   senza rumore né riverbero (più è buono il campione, più è naturale la voce).
2. La trascrizione **esatta, parola per parola** del campione va in `QWEN_TTS_REF_TEXT`.
3. Avvio:

```bash
QWEN_TTS_REF_TEXT="testo esatto pronunciato nel campione" docker compose up -d --build
# primo avvio: scarica ~4GB di modello da HuggingFace
```

4. Test:

```bash
# streaming: PCM s16le mono, sample rate nell'header X-Sample-Rate (24000)
curl -N -X POST localhost:8021/synthesize/stream \
  -H 'Content-Type: application/json' \
  -d '{"text":"Buongiorno, sono l assistente vocale dell helpdesk.","language":"it"}' \
  -o /tmp/qwen_test.pcm && aplay -f S16_LE -r 24000 -c 1 /tmp/qwen_test.pcm

# non-streaming (compatibilità): WAV completo
curl -X POST localhost:8021/synthesize \
  -H 'Content-Type: application/json' \
  -d '{"text":"Prova.","language":"it"}' -o /tmp/qwen_test.wav && aplay /tmp/qwen_test.wav
```

## Collegamento al bot

Nel `.env` del voice-helpdesk-mvp:

```
TTS_BACKEND=qwen
LOCAL_TTS_URL=http://localhost:8021
```

Con `TTS_BACKEND=qwen` il bot usa automaticamente `/synthesize/stream` e inoltra
l'audio ad Asterisk chunk per chunk (ricampionando 24kHz -> 8kHz man mano).
(per tornare a XTTS: `TTS_BACKEND=xtts` e `LOCAL_TTS_URL=http://localhost:8020`)

## API

- `POST /synthesize/stream` — `{"text": "...", "language": "it", "chunk_size": 8}` →
  PCM s16le mono a chunk (`application/octet-stream`); sample rate in `X-Sample-Rate`.
  `chunk_size` = step del codec per chunk (8 ≈ 667ms di audio); 0/assente = default server.
- `POST /synthesize` — `{"text": "...", "language": "it"}` → WAV PCM16 completo
  (il bot legge il sample rate dall'header WAV e ricampiona a 8kHz da solo)
- `GET /health` — stato del modello
- `GET /info` — lingue supportate, sample rate, chunk size di default

## Note

- Il prompt della voce è precalcolato all'avvio (`create_voice_clone_prompt`) e il
  warm-up in streaming cattura i CUDA graphs: la prima frase di una chiamata vera
  non paga la compilazione.
- Una sola generazione alla volta (lock): in streaming il lock copre l'intera frase.
  Se il client chiude la connessione (barge-in), la generazione sulla GPU si ferma.
- VRAM: ~4-5GB in bf16. Sulla GPU condivisa con WhisperLive large-v3 (~10GB),
  controllare `nvidia-smi`; eventualmente spegnere il container XTTS.
- `QWEN_TTS_CHUNK_SIZE` regola la granularità dei chunk (default 8 ≈ 667ms):
  più piccolo = primo audio prima, ma più overhead per chunk.
