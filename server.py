"""
Qwen3-TTS server — API nativa per il voice-helpdesk, con streaming reale.

Backend: faster-qwen3-tts (https://github.com/andimarafioti/faster-qwen3-tts),
Qwen3-TTS accelerato con CUDA graphs. Espone generate_voice_clone_streaming:
l'audio esce a chunk DURANTE la generazione, non a frase finita.

Il prompt della voce viene PRECALCOLATO all'avvio con create_voice_clone_prompt:
il campione di riferimento non viene rianalizzato a ogni richiesta.

Concorrenza: i CUDA graph del backend hanno stato per-istanza (self.graph,
self.static_cache), non globale di processo. Quindi piu' istanze del modello nello
STESSO processo hanno buffer separati e possono generare in parallelo senza
corrompersi. Carichiamo un POOL di QWEN_TTS_POOL_SIZE istanze e serviamo ogni
richiesta con un'istanza presa dal pool (una coda di istanze libere), invece di
serializzare tutto su un unico lock. Cosi' N chiamate simultanee non si bloccano
piu' a vicenda (e il client non va piu' in SocketTimeout aspettando il turno).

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
  QWEN_TTS_POOL_SIZE   numero di istanze del modello caricate (default 2). Ogni
                       istanza serve una chiamata alla volta; N istanze = N
                       chiamate in parallelo. Limitato da VRAM/GPU.

Avvio:  uvicorn server:app --host 0.0.0.0 --port 8021
"""
import asyncio
import io
import logging
import os
import queue
import threading
import time
from contextlib import asynccontextmanager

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
POOL_SIZE = max(1, int(os.environ.get("QWEN_TTS_POOL_SIZE", "2")))

# Codici brevi -> nomi lingua del modello.
LANGUAGE_MAP = {
    "it": "Italian", "en": "English", "fr": "French", "de": "German",
    "es": "Spanish", "pt": "Portuguese", "ru": "Russian", "zh": "Chinese",
    "ja": "Japanese", "ko": "Korean",
}

app = FastAPI(title="Qwen3-TTS server (faster-qwen3-tts, streaming, pool)")

# Pool di istanze: ognuna e' {"model", "voice_prompt"}. `_pool` contiene le
# istanze LIBERE; una richiesta ne preleva una e la rimette al termine. Il
# sample rate e' identico per tutte.
_instances: list = []
_pool: "asyncio.Queue" = None  # creata allo startup, dentro l'event loop
_sample_rate = None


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


# Tempo massimo di attesa per un'istanza libera. Oltre questo si risponde 503
# invece di restare appesi: se TUTTE le istanze sono occupate cosi' a lungo,
# o c'e' troppo carico o c'e' una perdita di istanze -> meglio un errore visibile.
ACQUIRE_TIMEOUT = float(os.environ.get("QWEN_TTS_ACQUIRE_TIMEOUT", "30"))


async def _get_instance():
    """Preleva un'istanza dal pool, ma NON aspetta all'infinito: se entro
    ACQUIRE_TIMEOUT non se ne libera una, solleva 503. Cosi' un eventuale pool
    esaurito diventa un errore visibile invece di un server piantato in silenzio."""
    try:
        return await asyncio.wait_for(_pool.get(), timeout=ACQUIRE_TIMEOUT)
    except asyncio.TimeoutError:
        logger.error("Nessuna istanza libera entro %.0fs (free=%d/%d): pool saturo o perso.",
                     ACQUIRE_TIMEOUT, _pool.qsize(), POOL_SIZE)
        raise HTTPException(status_code=503, detail="server occupato, riprovare")


@asynccontextmanager
async def _acquire_instance():
    """Preleva un'istanza dal pool e la rimette SEMPRE, anche su errore o
    GeneratorExit (client disconnesso). Sostituisce il vecchio lock globale."""
    inst = await _get_instance()
    try:
        yield inst
    finally:
        _pool.put_nowait(inst)


def _build_instance(index: int) -> dict:
    """Carica una singola istanza del modello, precalcola il prompt voce e cattura
    i CUDA graph col warm-up. Chiamata POOL_SIZE volte allo startup."""
    global _sample_rate
    import torch
    from faster_qwen3_tts import FasterQwen3TTS

    t0 = time.monotonic()
    logger.info("[istanza %d/%d] Carico %s su %s (attn=%s)...",
                index + 1, POOL_SIZE, MODEL_ID, DEVICE, ATTN_IMPL)
    model = FasterQwen3TTS.from_pretrained(
        MODEL_ID,
        device=DEVICE,
        dtype=torch.bfloat16,
        attn_implementation=ATTN_IMPL,
    )
    logger.info("[istanza %d/%d] Modello caricato in %.1fs.", index + 1, POOL_SIZE, time.monotonic() - t0)

    # Prompt voce precalcolato: da qui in poi le richieste non rianalizzano il campione.
    t0 = time.monotonic()
    voice_prompt = model.model.create_voice_clone_prompt(ref_audio=REF_AUDIO, ref_text=REF_TEXT)
    logger.info("[istanza %d/%d] Prompt voce precalcolato da %s in %.1fs.",
                index + 1, POOL_SIZE, REF_AUDIO, time.monotonic() - t0)

    # Warm-up in streaming: la prima generazione cattura i CUDA graph (costosa) di
    # QUESTA istanza; meglio pagarla ora che sulla prima frase di una chiamata vera.
    t0 = time.monotonic()
    n_chunks = 0
    for _audio, sr, _timing in model.generate_voice_clone_streaming(
        text="Pronto, sono l'assistente vocale.",
        language=DEFAULT_LANGUAGE,
        voice_clone_prompt=voice_prompt,
        chunk_size=DEFAULT_CHUNK_SIZE,
    ):
        _sample_rate = sr
        n_chunks += 1
    logger.info("[istanza %d/%d] Warm-up streaming in %.1fs (%d chunk, %d Hz).",
                index + 1, POOL_SIZE, time.monotonic() - t0, n_chunks, _sample_rate)

    return {"model": model, "voice_prompt": voice_prompt}


@app.on_event("startup")
async def load_models():
    global _pool
    if not REF_AUDIO or not REF_TEXT:
        raise RuntimeError(
            "Configurare QWEN_TTS_REF_AUDIO (wav 3-10s della voce) e "
            "QWEN_TTS_REF_TEXT (trascrizione esatta del wav)."
        )
    if not os.path.exists(REF_AUDIO):
        raise RuntimeError(f"Campione voce non trovato: {REF_AUDIO}")

    _pool = asyncio.Queue()
    t_all = time.monotonic()
    for i in range(POOL_SIZE):
        # Il caricamento blocca (GPU + I/O): fuori dall'event loop con to_thread,
        # cosi' lo startup non monopolizza il loop.
        inst = await asyncio.to_thread(_build_instance, i)
        _instances.append(inst)
        _pool.put_nowait(inst)
    logger.info(
        "Server pronto: %d istanze nel pool, %d Hz, %.1fs totali.",
        len(_instances), _sample_rate, time.monotonic() - t_all,
    )


@app.post("/synthesize/stream")
async def synthesize_stream(req: SynthesizeRequest):
    """Streaming reale: PCM s16le mono a chunk, man mano che il modello genera."""
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="testo vuoto")
    if not _instances:
        raise HTTPException(status_code=503, detail="modello in caricamento")
    language = _resolve_language(req.language)
    chunk_size = req.chunk_size if req.chunk_size > 0 else DEFAULT_CHUNK_SIZE

    # Il generatore del modello e' sincrono e blocca sulla GPU: gira in un thread
    # dedicato e passa i chunk all'event loop via coda bounded (backpressure).
    # `cancel` ferma la GPU se il client chiude (barge-in lato bot).
    out_q: "queue.Queue" = queue.Queue(maxsize=8)
    cancel = threading.Event()

    def producer(model, voice_prompt):
        try:
            for audio, _sr, _timing in model.generate_voice_clone_streaming(
                text=text,
                language=language,
                voice_clone_prompt=voice_prompt,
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

    # Si preleva l'istanza dal pool QUI, prima di restituire la response.
    # ATTENZIONE: il rilascio dell'istanza NON puo' vivere dentro body(): se il
    # client si disconnette tra questo get e l'inizio dell'iterazione della
    # StreamingResponse, Starlette non avvia mai body() e quindi il suo finally
    # non gira -> l'istanza non torna nel pool -> dopo POOL_SIZE volte _pool.get()
    # qui sopra blocca per sempre (server "piantato" silenzioso). Per questo il
    # release e' avvolto in una struttura che gira SEMPRE: o lo fa body() quando
    # parte, oppure lo fa il guard sottostante se body() non parte mai.
    inst = await _get_instance()
    released = threading.Event()

    def release_instance():
        # Idempotente: chiamabile sia da body() sia dal guard senza doppio put.
        if not released.is_set():
            released.set()
            cancel.set()
            _pool.put_nowait(inst)

    thread = threading.Thread(
        target=producer, args=(inst["model"], inst["voice_prompt"]), daemon=True
    )
    thread.start()

    async def body():
        t0 = time.monotonic()
        sent = 0
        first = None
        try:
            while True:
                # get con timeout in loop: cosi' e' interrompibile. Un get bloccante
                # in to_thread non sarebbe cancellabile e terrebbe appeso il thread
                # (e quindi l'istanza) se il client si disconnette a meta' stream.
                try:
                    kind, payload = await asyncio.to_thread(out_q.get, True, 0.5)
                except queue.Empty:
                    if cancel.is_set():
                        break
                    continue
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
            # Gira sia a stream esaurito sia su GeneratorExit (client disconnesso):
            # ferma la GPU, attende il thread con timeout (non blocca in eterno se
            # il producer e' incagliato) e rende l'istanza al pool (idempotente).
            cancel.set()
            await asyncio.to_thread(thread.join, 5.0)
            if thread.is_alive():
                logger.warning("Producer TTS non terminato entro 5s: '%s'", text[:60])
            release_instance()
            logger.info(
                "Stream chiuso (free=%d/%d): %.1fs audio, primo chunk in %.2fs, totale %.2fs: '%s'",
                _pool.qsize(), POOL_SIZE,
                sent / 2 / _sample_rate, (first - t0) if first else -1.0,
                time.monotonic() - t0, text[:60],
            )

    response = StreamingResponse(
        body(),
        media_type="application/octet-stream",
        headers={
            "X-Sample-Rate": str(_sample_rate),
            "X-Audio-Format": "pcm_s16le_mono",
        },
    )

    # Rete di sicurezza: se body() non viene mai iterato (client gia' sparito
    # quando la response e' pronta), questo callback rilascia comunque l'istanza.
    # release_instance e' idempotente, quindi non confligge col finally di body().
    async def _guard():
        try:
            await asyncio.sleep(15)
            if not released.is_set():
                logger.warning("body() non avviato entro 15s: rilascio istanza di guardia.")
                release_instance()
        except asyncio.CancelledError:
            pass

    asyncio.ensure_future(_guard())
    return response


def _synthesize(model, voice_prompt, text: str, language: str):
    wavs, sr = model.generate_voice_clone(
        text=text,
        language=language,
        voice_clone_prompt=voice_prompt,
    )
    return wavs[0], sr


@app.post("/synthesize")
async def synthesize(req: SynthesizeRequest):
    """Compatibilita': sintesi completa in un colpo solo, risposta WAV."""
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="testo vuoto")
    if not _instances:
        raise HTTPException(status_code=503, detail="modello in caricamento")
    language = _resolve_language(req.language)

    t0 = time.monotonic()
    async with _acquire_instance() as inst:
        try:
            wav, sr = await asyncio.to_thread(
                _synthesize, inst["model"], inst["voice_prompt"], text, language
            )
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
    return {
        "status": "ok" if _instances else "loading",
        "model": MODEL_ID,
        "pool_size": len(_instances),
        "streaming": True,
    }


@app.get("/info")
async def info():
    return {
        "model": MODEL_ID,
        "sample_rate": _sample_rate,
        "default_language": DEFAULT_LANGUAGE,
        "default_chunk_size": DEFAULT_CHUNK_SIZE,
        "pool_size": len(_instances),
        "languages": sorted(LANGUAGE_MAP.values()),
        "streaming": True,
    }
