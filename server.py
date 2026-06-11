"""
Qwen3-TTS server — API nativa per il voice-helpdesk, con streaming reale.

Backend: faster-qwen3-tts (https://github.com/andimarafioti/faster-qwen3-tts),
Qwen3-TTS accelerato con CUDA graphs. Espone generate_voice_clone_streaming:
l'audio esce a chunk DURANTE la generazione, non a frase finita.

Il prompt della voce viene PRECALCOLATO all'avvio con create_voice_clone_prompt:
il campione di riferimento non viene rianalizzato a ogni richiesta.

API:
  POST /synthesize         {"text": "...", "language": "it"}  -> WAV completo (audio/wav)
  POST /synthesize/stream  {"text": "...", "language": "it", "chunk_size": 8}
                           -> PCM s16le mono a chunk (application/octet-stream),
                              sample rate nell'header X-Sample-Rate
  GET  /health                                                -> stato e modello
  GET  /info                                                  -> lingue, sample rate

Variabili d'ambiente:
  QWEN_TTS_MODEL       default Qwen/Qwen3-TTS-12Hz-1.7B-Base
  QWEN_TTS_REF_AUDIO   path del wav di riferimento della voce (obbligatoria, 3-10s puliti)
  QWEN_TTS_REF_TEXT    trascrizione ESATTA del wav di riferimento (obbligatoria)
  QWEN_TTS_LANGUAGE    lingua di default (default "Italian")
  QWEN_TTS_ATTN        attn_implementation (default "sdpa")
  QWEN_TTS_DEVICE      default "cuda"
  QWEN_TTS_CHUNK_SIZE  step del codec per chunk in streaming (default 8 ~ 667ms)

Avvio:  uvicorn server:app --host 0.0.0.0 --port 8021
"""
import asyncio
import io
import logging
import os
import queue
import threading
import time

import numpy as np
import soundfile as sf
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("QwenTTSServer")

MODEL_ID = os.environ.get("QWEN_TTS_MODEL", "Qwen/Qwen3-TTS-12Hz-1.7B-Base")
REF_AUDIO = os.environ.get("QWEN_TTS_REF_AUDIO", "")
REF_TEXT = os.environ.get("QWEN_TTS_REF_TEXT", "")
DEFAULT_LANGUAGE = os.environ.get("QWEN_TTS_LANGUAGE", "Italian")
ATTN_IMPL = os.environ.get("QWEN_TTS_ATTN", "sdpa")
DEVICE = os.environ.get("QWEN_TTS_DEVICE", "cuda")
DEFAULT_CHUNK_SIZE = int(os.environ.get("QWEN_TTS_CHUNK_SIZE", "8"))

# Codici brevi -> nomi lingua del modello.
LANGUAGE_MAP = {
    "it": "Italian", "en": "English", "fr": "French", "de": "German",
    "es": "Spanish", "pt": "Portuguese", "ru": "Russian", "zh": "Chinese",
    "ja": "Japanese", "ko": "Korean",
}

app = FastAPI(title="Qwen3-TTS server (faster-qwen3-tts, streaming)")
_model = None
_voice_prompt = None
_sample_rate = None
# Una sola inferenza alla volta: GPU condivisa con Whisper e CUDA graphs con
# stato interno non rientrante. In streaming il lock copre TUTTA la generazione.
_lock = asyncio.Lock()


class SynthesizeRequest(BaseModel):
    text: str
    language: str = ""
    chunk_size: int = 0  # solo per /synthesize/stream; 0 = default del server


def _resolve_language(value: str) -> str:
    value = (value or "").strip()
    if not value:
        return DEFAULT_LANGUAGE
    mapped = LANGUAGE_MAP.get(value.lower())
    if mapped:
        return mapped
    if value.capitalize() in LANGUAGE_MAP.values():
        return value.capitalize()
    return DEFAULT_LANGUAGE


def _to_pcm16(audio) -> bytes:
    """Converte il chunk del modello (float -1..1 o int16) in PCM s16le."""
    a = np.asarray(audio).reshape(-1)
    if a.dtype == np.int16:
        return a.tobytes()
    a = np.clip(a.astype(np.float32), -1.0, 1.0)
    return (a * 32767.0).astype(np.int16).tobytes()


@app.on_event("startup")
def load_model():
    global _model, _voice_prompt, _sample_rate
    if not REF_AUDIO or not REF_TEXT:
        raise RuntimeError(
            "Configurare QWEN_TTS_REF_AUDIO (wav 3-10s della voce) e "
            "QWEN_TTS_REF_TEXT (trascrizione esatta del wav)."
        )
    if not os.path.exists(REF_AUDIO):
        raise RuntimeError(f"Campione voce non trovato: {REF_AUDIO}")
    import torch
    from faster_qwen3_tts import FasterQwen3TTS

    t0 = time.monotonic()
    logger.info("Carico %s su %s (attn=%s)...", MODEL_ID, DEVICE, ATTN_IMPL)
    _model = FasterQwen3TTS.from_pretrained(
        MODEL_ID,
        device=DEVICE,
        dtype=torch.bfloat16,
        attn_implementation=ATTN_IMPL,
    )
    logger.info("Modello caricato in %.1fs.", time.monotonic() - t0)

    # Prompt voce precalcolato: da qui in poi le richieste non rianalizzano il campione.
    t0 = time.monotonic()
    _voice_prompt = _model.model.create_voice_clone_prompt(ref_audio=REF_AUDIO, ref_text=REF_TEXT)
    logger.info("Prompt voce precalcolato da %s in %.1fs.", REF_AUDIO, time.monotonic() - t0)

    # Warm-up in streaming: la prima generazione cattura i CUDA graphs (costosa);
    # meglio pagarla ora che sulla prima frase di una chiamata vera.
    t0 = time.monotonic()
    n_chunks = 0
    for _audio, sr, _timing in _model.generate_voice_clone_streaming(
        text="Pronto, sono l'assistente vocale.",
        language=DEFAULT_LANGUAGE,
        voice_clone_prompt=_voice_prompt,
        chunk_size=DEFAULT_CHUNK_SIZE,
    ):
        _sample_rate = sr
        n_chunks += 1
    logger.info(
        "Warm-up streaming completato in %.1fs (%d chunk, %d Hz). Server pronto.",
        time.monotonic() - t0, n_chunks, _sample_rate,
    )


@app.post("/synthesize/stream")
async def synthesize_stream(req: SynthesizeRequest):
    """Streaming reale: PCM s16le mono a chunk, man mano che il modello genera."""
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="testo vuoto")
    if _model is None:
        raise HTTPException(status_code=503, detail="modello in caricamento")
    language = _resolve_language(req.language)
    chunk_size = req.chunk_size if req.chunk_size > 0 else DEFAULT_CHUNK_SIZE

    # Il generatore del modello e' sincrono e blocca sulla GPU: gira in un thread
    # dedicato e passa i chunk all'event loop via coda bounded (backpressure).
    # `cancel` ferma la GPU se il client chiude (barge-in lato bot).
    out_q: "queue.Queue" = queue.Queue(maxsize=8)
    cancel = threading.Event()

    def producer():
        try:
            for audio, _sr, _timing in _model.generate_voice_clone_streaming(
                text=text,
                language=language,
                voice_clone_prompt=_voice_prompt,
                chunk_size=chunk_size,
            ):
                pcm = _to_pcm16(audio)
                while not cancel.is_set():
                    try:
                        out_q.put(("data", pcm), timeout=0.5)
                        break
                    except queue.Full:
                        continue
                if cancel.is_set():
                    return
            out_q.put(("end", None))
        except Exception as e:  # noqa: BLE001 — l'errore va riportato al consumer
            logger.exception("Streaming TTS fallito per: '%s'", text[:80])
            if not cancel.is_set():
                out_q.put(("error", str(e)))

    async def body():
        t0 = time.monotonic()
        sent = 0
        first = None
        async with _lock:
            thread = threading.Thread(target=producer, daemon=True)
            thread.start()
            try:
                while True:
                    kind, payload = await asyncio.to_thread(out_q.get)
                    if kind == "data":
                        if first is None:
                            first = time.monotonic()
                        sent += len(payload)
                        yield payload
                    elif kind == "end":
                        break
                    else:  # error
                        # Header gia' inviati: non si puo' piu' cambiare lo status,
                        # si tronca lo stream (il client fa retry/fallback).
                        raise RuntimeError(payload)
            finally:
                cancel.set()
                await asyncio.to_thread(thread.join)
                if sent:
                    logger.info(
                        "Stream: %.1fs audio (%d Hz), primo chunk in %.2fs, totale %.2fs: '%s'",
                        sent / 2 / _sample_rate, _sample_rate,
                        (first - t0) if first else -1.0,
                        time.monotonic() - t0, text[:60],
                    )

    return StreamingResponse(
        body(),
        media_type="application/octet-stream",
        headers={
            "X-Sample-Rate": str(_sample_rate),
            "X-Audio-Format": "pcm_s16le_mono",
        },
    )


def _synthesize(text: str, language: str):
    wavs, sr = _model.generate_voice_clone(
        text=text,
        language=language,
        voice_clone_prompt=_voice_prompt,
    )
    return wavs[0], sr


@app.post("/synthesize")
async def synthesize(req: SynthesizeRequest):
    """Compatibilita': sintesi completa in un colpo solo, risposta WAV."""
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="testo vuoto")
    if _model is None:
        raise HTTPException(status_code=503, detail="modello in caricamento")
    language = _resolve_language(req.language)

    t0 = time.monotonic()
    async with _lock:
        try:
            wav, sr = await asyncio.to_thread(_synthesize, text, language)
        except Exception as e:
            logger.exception("Sintesi fallita per: '%s'", text[:80])
            raise HTTPException(status_code=500, detail=str(e))

    buf = io.BytesIO()
    sf.write(buf, np.asarray(wav).reshape(-1), sr, format="WAV", subtype="PCM_16")
    logger.info(
        "Sintetizzati %.1fs (%d Hz) in %.2fs: '%s'",
        len(wav) / sr, sr, time.monotonic() - t0, text[:60],
    )
    return Response(content=buf.getvalue(), media_type="audio/wav")


@app.get("/health")
async def health():
    return {"status": "ok" if _model is not None else "loading", "model": MODEL_ID, "streaming": True}


@app.get("/info")
async def info():
    return {
        "model": MODEL_ID,
        "sample_rate": _sample_rate,
        "default_language": DEFAULT_LANGUAGE,
        "default_chunk_size": DEFAULT_CHUNK_SIZE,
        "languages": sorted(LANGUAGE_MAP.values()),
        "streaming": True,
    }
