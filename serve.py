#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Ad-hoc TTS server for VEGA TTS METAL. Seamless chunk-streaming to iOS Safari.

Usage:
    uv run serve.py

Then in another terminal:
    cloudflared tunnel --url http://localhost:8787
"""

import json
import struct
import subprocess
import threading
import time
import uuid
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
BINARY = str(ROOT / "engine" / "target" / "release" / "engine")
WORK_DIR = str(ROOT / "engine")
LOG_FILE = ROOT / "tts_debug.log"
PORT = 8787

_gen_lock = threading.Lock()
_jobs: dict = {}
_log_lock = threading.Lock()
_latest_job_id: str | None = None


## Silence gaps (seconds) by boundary tag — must match ChunkBoundary in main.rs
_BOUNDARY_SILENCE = {"start": 0.0, "comma": 0.1, "sentence": 0.3, "newline": 0.5}

def _build_concat_wav(tmp_dir: Path, boundaries: list[str] | None = None) -> bytes:
    """Read all chunk_XX.wav files in order, concatenate PCM, return single WAV."""
    chunk_files = sorted(tmp_dir.glob("chunk_*.wav"))
    if not chunk_files:
        return b""

    all_pcm = bytearray()

    for i, f in enumerate(chunk_files):
        data = f.read_bytes()
        if len(data) > 44:
            if i > 0:
                tag = boundaries[i] if boundaries and i < len(boundaries) else "sentence"
                gap_s = _BOUNDARY_SILENCE.get(tag, 0.3)
                silence = b"\x00\x00" * int(gap_s * 44100)
                all_pcm.extend(silence)
            all_pcm.extend(data[44:])

    data_size = len(all_pcm)
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF", 36 + data_size, b"WAVE",
        b"fmt ", 16, 1, 1, 44100, 44100 * 2, 2, 16,
        b"data", data_size,
    )
    return bytes(header) + bytes(all_pcm)


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>VEGA TTS METAL</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@300;400;500;600;700&display=swap" rel="stylesheet">
<style>
:root {
  --bg-1: #0a0a0a; --bg0: #0f0f0f; --bg1: #151515; --bg2: #1e1e1e; --bg3: #282828;
  --fg0: #ffffff; --fg1: #d0d0d0; --fg2: #8a8a8a;
  --accent: #3a3a3a; --focus: #6f6f6f;
  --urgent: #b85450; --success: #6b9b7a; --info: #5a8cc7;
  --font-mono: 'JetBrains Mono', monospace;
  --space-xs: 0.25rem; --space-sm: 0.5rem; --space-md: 1rem; --space-lg: 1.5rem;
  --shadow-sm: inset 0 1px 0 rgba(255,255,255,0.08), 0 2px 4px rgba(0,0,0,0.5);
  --shadow-md: inset 0 1px 1px rgba(255,255,255,0.1), 0 4px 8px rgba(0,0,0,0.6);
  color-scheme: dark;
}
* { box-sizing: border-box; margin: 0; padding: 0; }
html, body { height: auto; overflow: auto; -webkit-overflow-scrolling: touch; }
body { font-family: var(--font-mono); background: var(--bg0); color: var(--fg1); padding: var(--space-lg); padding-bottom: 100px; }
h1 { font-size: 1rem; font-weight: 600; margin-bottom: var(--space-md); color: var(--fg0); letter-spacing: 0.05em; text-transform: uppercase; }
textarea { width: 100%; height: 150px; font-size: 16px; padding: var(--space-sm) var(--space-md); border: 1px solid var(--accent); background: var(--bg1); color: var(--fg1); font-family: var(--font-mono); font-weight: 300; resize: vertical; -webkit-appearance: none; box-shadow: var(--shadow-sm); transition: border-color 0.2s; }
textarea:focus { outline: none; border-color: var(--focus); box-shadow: var(--shadow-md); }
textarea::placeholder { color: var(--fg2); font-style: italic; }
.btn { width: 100%; padding: 10px; font-size: 0.875rem; font-weight: 500; font-family: var(--font-mono); border: 1px solid var(--accent); background: var(--bg2); color: var(--fg1); margin-top: var(--space-md); cursor: pointer; -webkit-tap-highlight-color: transparent; box-shadow: var(--shadow-sm); transition: all 0.15s; letter-spacing: 0.05em; }
.btn:hover:not(:disabled) { background: var(--bg3); border-color: var(--focus); color: var(--fg0); box-shadow: var(--shadow-md); transform: translateY(-1px); }
.btn:disabled { opacity: 0.4; cursor: not-allowed; transform: none; }
#genBtn.cancel-mode { color: var(--urgent); border-color: var(--urgent); }
#genBtn.cancel-mode:hover:not(:disabled) { background: rgba(184,84,80,0.15); color: var(--urgent); border-color: var(--urgent); }
#pauseBtn { background: var(--bg1); color: var(--fg2); border-color: var(--accent); display: none; }
#status { margin-top: var(--space-md); font-size: 0.75rem; color: var(--fg2); min-height: 22px; font-style: italic; }
#progressWrap { width: 100%; height: 4px; background: var(--bg3); margin-top: var(--space-sm); overflow: hidden; display: none; }
#progressBar { height: 100%; background: var(--fg2); width: 0%; transition: width 0.3s; }
#scrubber { display: none; margin-top: var(--space-md); }
#scrubberTrack { width: 100%; height: 28px; background: var(--bg1); border: 1px solid var(--accent); position: relative; cursor: pointer; }
#scrubberFill { height: 100%; background: var(--bg3); position: absolute; left: 0; top: 0; pointer-events: none; }
#scrubberBuffered { height: 100%; background: var(--bg2); position: absolute; left: 0; top: 0; pointer-events: none; }
#scrubberTime { font-size: 0.65rem; color: var(--fg2); margin-top: var(--space-xs); text-align: center; }
#replayWrap { margin-top: var(--space-lg); display: none; border: 1px solid var(--accent); background: var(--bg1); padding: var(--space-sm) var(--space-md); }
#replayWrap audio { width: 100%; margin-top: var(--space-sm); }
#replayLabel { font-size: 0.65rem; color: var(--fg2); text-transform: uppercase; letter-spacing: 0.15em; }
</style>
</head>
<body>
<h1>> VEGA TTS METAL</h1>
<textarea id="text" placeholder="paste text here..."></textarea>
<button class="btn" id="genBtn" onclick="handleGenBtn()">generate</button>
<button class="btn" id="pauseBtn" onclick="togglePause()">pause</button>
<button class="btn" id="debugBtn" onclick="copyDebugLogs()" style="font-size:0.6rem;margin-top:4px;padding:4px;color:var(--fg2);background:var(--bg1);border-color:var(--accent);">copy logs</button>
<div id="status"></div>
<div id="progressWrap"><div id="progressBar"></div></div>
<div id="scrubber">
  <div id="scrubberTrack">
    <div id="scrubberBuffered"></div>
    <div id="scrubberFill"></div>
  </div>
  <div id="scrubberTime">0:00 / 0:00</div>
</div>
<div id="replayWrap">
  <div id="replayLabel"></div>
  <audio id="replay" controls preload="auto"></audio>
</div>

<script>
// Console log capture for mobile debugging
let _consoleLogs = [];
let _consoleErrors = [];
(function() {
    const origLog = console.log;
    const origError = console.error;
    const origWarn = console.warn;
    console.log = function() {
        _consoleLogs.push(Array.from(arguments).join(' '));
        if (_consoleLogs.length > 200) _consoleLogs.shift();
        return origLog.apply(console, arguments);
    };
    console.error = function() {
        _consoleErrors.push(Array.from(arguments).join(' '));
        if (_consoleErrors.length > 100) _consoleErrors.shift();
        return origError.apply(console, arguments);
    };
    console.warn = function() {
        _consoleLogs.push('[WARN] ' + Array.from(arguments).join(' '));
        if (_consoleLogs.length > 200) _consoleLogs.shift();
        return origWarn.apply(console, arguments);
    };
    // Capture unhandled errors
    window.onerror = function(msg, url, line) {
        _consoleErrors.push('Uncaught: ' + msg + ' at ' + line);
    };
    window.addEventListener('unhandledrejection', function(e) {
        _consoleErrors.push('Unhandled promise: ' + e.reason);
    });
})();

let audioCtx = null;
let fetchedChunks = 0;
let fetchingChunks = false;
let scheduledChunks = 0;
let nextStartTime = 0;    // end of last scheduled chunk (= total audio duration so far)
let playbackOrigin = 0;   // audioCtx.currentTime when first chunk started playing
let pollTimer = null;
let rafId = null;
let isPaused = false;
let currentJobId = null;
let listenMode = false;
let latestTimer = null;
const BUFFER_CHUNKS = 2;
let pendingBuffers = [];
let playbackStarted = false;
let genDone = false;
let decodedBuffers = [];
let activeSources = [];
let isGenerating = false;
let chunkBoundaries = [];  // boundary tags from engine: "start","comma","sentence","newline"
// Silence gaps (seconds) by boundary tag — single source of truth is ChunkBoundary in main.rs
const BOUNDARY_SILENCE = {start: 0, comma: 0.1, sentence: 0.3, newline: 0.5};

function fmt(sec) {
    const m = Math.floor(sec / 60);
    const s = Math.floor(sec % 60);
    return m + ':' + (s < 10 ? '0' : '') + s;
}

function copyDebugLogs() {
    const logs = '=== ERRORS ===\n' + _consoleErrors.join('\n') + '\n\n=== LOGS ===\n' + _consoleLogs.slice(-50).join('\n');
    // Use textarea trick for iOS Safari
    const ta = document.createElement('textarea');
    ta.value = logs;
    document.body.appendChild(ta);
    ta.style.position = 'fixed';
    ta.style.left = '-999px';
    ta.select();
    try { document.execCommand('copy'); } catch(e) {}
    document.body.removeChild(ta);
    setStatus('logs copied (' + _consoleErrors.length + ' errors, ' + _consoleLogs.length + ' lines)');
}

function setStatus(msg) { document.getElementById('status').textContent = msg; }

function setProgress(frac) {
    const el = document.getElementById('progressWrap');
    el.style.display = frac >= 0 ? 'block' : 'none';
    document.getElementById('progressBar').style.width = (frac * 100) + '%';
}

function togglePause() {
    if (!audioCtx) return;
    if (isPaused) {
        audioCtx.resume();
        isPaused = false;
        document.getElementById('pauseBtn').textContent = 'Pause';
    } else {
        audioCtx.suspend();
        isPaused = true;
        document.getElementById('pauseBtn').textContent = 'Resume';
    }
}

// --- Custom scrubber driven by audioCtx.currentTime ---
function startScrubberLoop() {
    const track = document.getElementById('scrubberTrack');
    const fill = document.getElementById('scrubberFill');
    const buffered = document.getElementById('scrubberBuffered');
    const timeEl = document.getElementById('scrubberTime');
    document.getElementById('scrubber').style.display = 'block';

    function tick() {
        if (!audioCtx) return;
        const totalDur = nextStartTime - playbackOrigin;
        const elapsed = audioCtx.currentTime - playbackOrigin;
        const cur = Math.max(0, Math.min(elapsed, totalDur));

        fill.style.width = (totalDur > 0 ? (cur / totalDur) * 100 : 0) + '%';

        // Show buffered region vs total expected (if we know total chunks)
        // For now buffered = 100% of what's scheduled
        buffered.style.width = '100%';

        timeEl.textContent = fmt(cur) + ' / ' + fmt(totalDur);
        rafId = requestAnimationFrame(tick);
    }
    if (rafId) cancelAnimationFrame(rafId);
    tick();
}

function stopScrubberLoop() {
    if (rafId) { cancelAnimationFrame(rafId); rafId = null; }
}

// --- Web Audio scheduling ---
function scheduleBuffer(audioBuf, index) {
    const src = audioCtx.createBufferSource();
    src.buffer = audioBuf;
    src.connect(audioCtx.destination);
    const tag = chunkBoundaries[index] || 'sentence';
    if (index > 0) nextStartTime += (BOUNDARY_SILENCE[tag] || 0.3);
    const startAt = Math.max(audioCtx.currentTime + 0.02, nextStartTime);
    if (scheduledChunks === 0) playbackOrigin = startAt;
    src.start(startAt);
    nextStartTime = startAt + audioBuf.duration;
    scheduledChunks++;
    if (decodedBuffers.length <= index) decodedBuffers.push(audioBuf);
    activeSources.push(src);
}

function getTotalDuration() {
    let d = 0;
    for (let i = 0; i < decodedBuffers.length; i++) {
        if (i > 0) { const t = chunkBoundaries[i] || 'sentence'; d += (BOUNDARY_SILENCE[t] || 0.3); }
        d += decodedBuffers[i].duration;
    }
    return d;
}

function stopAllSources() {
    for (const s of activeSources) { try { s.stop(); } catch(e) {} }
    activeSources = [];
}

function seekTo(frac) {
    if (!audioCtx || decodedBuffers.length === 0) return;
    const totalDur = getTotalDuration();
    const target = Math.max(0, Math.min(frac, 1)) * totalDur;
    stopAllSources();

    let cumTime = 0, startIdx = decodedBuffers.length - 1, offset = 0;
    for (let i = 0; i < decodedBuffers.length; i++) {
        const tag = chunkBoundaries[i] || 'sentence';
        const gap = i > 0 ? (BOUNDARY_SILENCE[tag] || 0.3) : 0;
        const chunkStart = cumTime + gap;
        const chunkEnd = chunkStart + decodedBuffers[i].duration;
        if (target < chunkEnd) { startIdx = i; offset = Math.max(0, target - chunkStart); break; }
        cumTime = chunkEnd;
    }

    const now = audioCtx.currentTime;
    nextStartTime = now + 0.02;
    playbackOrigin = nextStartTime - target;

    for (let i = startIdx; i < decodedBuffers.length; i++) {
        const src = audioCtx.createBufferSource();
        src.buffer = decodedBuffers[i];
        src.connect(audioCtx.destination);
        if (i > startIdx) { const t = chunkBoundaries[i] || 'sentence'; nextStartTime += (BOUNDARY_SILENCE[t] || 0.3); }
        if (i === startIdx) {
            src.start(nextStartTime, offset);
            nextStartTime += decodedBuffers[i].duration - offset;
        } else {
            src.start(nextStartTime);
            nextStartTime += decodedBuffers[i].duration;
        }
        activeSources.push(src);
    }
    if (isPaused) { audioCtx.resume(); isPaused = false; document.getElementById('pauseBtn').textContent = 'Pause'; }
}

function flushPending() {
    for (const {buf, index} of pendingBuffers) {
        scheduleBuffer(buf, index);
    }
    pendingBuffers = [];
    playbackStarted = true;
    startScrubberLoop();
}

async function fetchAndScheduleChunk(jobId, index) {
    const resp = await fetch('/chunk/' + jobId + '/' + index);
    if (!resp.ok) return false;
    const arrayBuf = await resp.arrayBuffer();
    const audioBuf = await audioCtx.decodeAudioData(arrayBuf);

    if (!playbackStarted) {
        pendingBuffers.push({buf: audioBuf, index: index});
        setStatus('Buffering: ' + pendingBuffers.length + '/' + BUFFER_CHUNKS + ' chunks...');
        if (pendingBuffers.length >= BUFFER_CHUNKS) {
            flushPending();
        }
    } else {
        scheduleBuffer(audioBuf, index);
    }
    return true;
}

async function fetchNewChunks(jobId, availableChunks) {
    if (fetchingChunks) return;
    fetchingChunks = true;
    try {
        while (fetchedChunks < availableChunks) {
            const idx = fetchedChunks;
            fetchedChunks++;  // claim slot before await
            const ok = await fetchAndScheduleChunk(jobId, idx);
            if (!ok) { fetchedChunks--; break; }
        }
    } finally {
        fetchingChunks = false;
    }
}

function showFinalPlayer(jobId, totalChunks, elapsed) {
    document.getElementById('replayWrap').style.display = 'block';
    const audio = document.getElementById('replay');
    // Don't disrupt an active client-side stream (blob URL) or live stream
    if (audio.src && !audio.src.startsWith('blob:') && !audio.src.includes('/live/')) {
        audio.src = '/audio/' + jobId;
    }
    document.getElementById('replayLabel').textContent =
        'Complete: ' + totalChunks + ' chunks in ' + elapsed + 's';
}

function startPolling(jobId) {
    if (pollTimer) clearInterval(pollTimer);

    pollTimer = setInterval(async () => {
        try {
            const r = await fetch('/status/' + jobId);
            if (!r.ok) {
                clearInterval(pollTimer);
                pollTimer = null;
                localStorage.removeItem('tts_job');
                setStatus('');
                setProgress(-1);
                stopScrubberLoop();
                document.getElementById('scrubber').style.display = 'none';
                setGenBtn('generate');
                return;
            }
            const d = await r.json();

            const total = d.total || '?';
            const chunks = d.chunks_done;
            if (d.chunk_boundaries && d.chunk_boundaries.length) chunkBoundaries = d.chunk_boundaries;

            // Fetch and schedule new chunks (guarded against concurrent polls)
            if (audioCtx) {
                await fetchNewChunks(jobId, chunks);
            }

            if (!d.done) {
                if (d.current_phase && d.current_phase !== 'ready' && !d.total) {
                    // Still in startup — show phase name
                    const phaseLabels = {
                        starting: 'starting...',
                        tokenizer: 'loading tokenizer...',
                        ref_codes: 'loading reference...',
                        gpu_init: 'initializing GPU...',
                        model_weights: 'uploading weights...',
                        codec: 'loading codec...',
                        ref_cache: 'building ref cache...',
                    };
                    setStatus(phaseLabels[d.current_phase] || ('loading: ' + d.current_phase));
                } else if (playbackStarted) {
                    setStatus('generating... ' + chunks + '/' + total + ' chunks');
                } else if (!audioCtx) {
                    if (!listenMode && !genDone) {
                        listenMode = true;
                        document.getElementById('pauseBtn').style.display = 'none';
                        showListenButton();
                    }
                    setStatus('generating... ' + chunks + '/' + total + ' chunks (tap listen to hear)');
                }
                setProgress(d.total ? chunks / d.total : 0);
            } else {
                // Check if cancelled (non-zero return code and flagged)
                if (d.cancelled || (d.returncode !== 0 && d.returncode !== null)) {
                    setStatus('cancelled.');
                    setProgress(-1);
                    stopAllSources();
                    stopScrubberLoop();
                    document.getElementById('scrubber').style.display = 'none';
                    document.getElementById('pauseBtn').style.display = 'none';
                    setGenBtn('generate');
                    clearInterval(pollTimer);
                    pollTimer = null;
                    localStorage.removeItem('tts_job');
                    return;
                }
                if (audioCtx) {
                    await fetchNewChunks(jobId, chunks);
                    if (!playbackStarted && pendingBuffers.length > 0) {
                        flushPending();
                    }
                }
                genDone = true;
                setStatus('done — ' + d.total + ' chunks in ' + d.elapsed_s.toFixed(1) + 's');
                setProgress(1);
                showFinalPlayer(jobId, d.total, d.elapsed_s.toFixed(1));
                setGenBtn('generate');
                document.getElementById('pauseBtn').style.display = 'none';
                clearInterval(pollTimer);
                pollTimer = null;
                localStorage.removeItem('tts_job');
            }
        } catch (e) { /* network hiccup, keep polling */ }
    }, 1500);
}

function setGenBtn(mode) {
    const btn = document.getElementById('genBtn');
    if (mode === 'cancel') {
        btn.textContent = 'cancel';
        btn.classList.add('cancel-mode');
        btn.disabled = false;
        isGenerating = true;
    } else {
        btn.textContent = 'generate';
        btn.classList.remove('cancel-mode');
        btn.disabled = false;
        isGenerating = false;
    }
}

function showListenButton() {
    const btn = document.getElementById('genBtn');
    btn.textContent = 'listen';
    btn.classList.add('cancel-mode');
    btn.disabled = false;
}

function hideListenButton() {
    const btn = document.getElementById('genBtn');
    btn.textContent = 'generate';
    btn.classList.remove('cancel-mode');
    btn.disabled = false;
}

async function listen() {
    listenMode = false;
    if (genDone) { hideListenButton(); return; }
    hideListenButton();
    document.getElementById('pauseBtn').style.display = 'none';
    document.getElementById('replayWrap').style.display = 'block';
    setStatus('streaming...');
    startClientSideStream(currentJobId);
}

// --- Client-side WAV builder for gapless background audio on Safari ---
// Fetch individual chunks, build a complete WAV Blob, play via <audio>.
// Only refresh when new chunks arrive AND playback is near the end.
let audioChunks = [];
let oldBlobUrl = null;
let streamRefreshTimer = null;

function concatU8(a, b) {
    const c = new Uint8Array(a.length + b.length);
    c.set(a, 0);
    c.set(b, a.length);
    return c;
}

function buildWavHeader(pcmLen) {
    const h = new ArrayBuffer(44);
    const v = new DataView(h);
    const totalLen = 36 + pcmLen;
    writeStr(v, 0, 'RIFF');
    v.setUint32(4, totalLen, true);
    writeStr(v, 8, 'WAVE');
    writeStr(v, 12, 'fmt ');
    v.setUint32(16, 16, true);  // chunk size
    v.setUint16(20, 1, true);   // PCM
    v.setUint16(22, 1, true);   // mono
    v.setUint32(24, 44100, true);
    v.setUint32(28, 88200, true); // byte rate
    v.setUint16(32, 2, true);   // block align
    v.setUint16(34, 16, true);  // bits per sample
    writeStr(v, 36, 'data');
    v.setUint32(40, pcmLen, true);
    return new Uint8Array(h);
    function writeStr(v, off, s) { for (let i = 0; i < s.length; i++) v.setUint8(off + i, s.charCodeAt(i)); }
}

function buildBlobWav(chunks, boundaries) {
    let pcm = new Uint8Array(0);
    const SILENCE = {start: 0, comma: 0.1, sentence: 0.3, newline: 0.5};
    for (let i = 0; i < chunks.length; i++) {
        if (i > 0) {
            const tag = (boundaries && boundaries[i]) || 'sentence';
            const gap = SILENCE[tag] || 0.3;
            if (gap > 0) {
                const samples = Math.floor(gap * 44100);
                const silence = new Uint8Array(samples * 2);  // 16-bit mono, all zeros
                pcm = concatU8(pcm, silence);
            }
        }
        // Skip 44-byte WAV header from each chunk file
        const raw = new Uint8Array(chunks[i]);
        const pcmData = raw.length > 44 ? raw.slice(44) : raw;
        pcm = concatU8(pcm, pcmData);
    }
    const header = buildWavHeader(pcm.length);
    return new Blob([header, pcm], {type: 'audio/wav'});
}

function startClientSideStream(jobId) {
    if (streamRefreshTimer) clearInterval(streamRefreshTimer);
    audioChunks = [];
    if (oldBlobUrl) { URL.revokeObjectURL(oldBlobUrl); oldBlobUrl = null; }

    const audio = document.getElementById('replay');
    let fetchedCount = 0;
    let currentSrcIndex = -1;  // which chunk-count the current src was built from
    let swapPending = false;

    async function maybeRefresh() {
        if (genDone && fetchedCount > 0 && fetchedCount === currentSrcIndex) {
            // Done fetching everything and audio src is current — stop
            clearInterval(streamRefreshTimer);
            streamRefreshTimer = null;
            return;
        }

        // Fetch new chunks from server
        const statusResp = await fetch('/status/' + jobId);
        if (!statusResp.ok) return;
        const d = await statusResp.json();
        if (d.done) genDone = true;
        const totalChunks = d.chunks_done || 0;

        if (totalChunks > 0 && d.chunk_boundaries && d.chunk_boundaries.length) {
            chunkBoundaries = d.chunk_boundaries;
        }

        // Fetch any new chunks
        while (fetchedCount < totalChunks) {
            const resp = await fetch('/chunk/' + jobId + '/' + fetchedCount);
            if (!resp.ok) break;
            const buf = await resp.arrayBuffer();
            audioChunks.push(buf);
            fetchedCount++;
        }

        if (fetchedCount === 0) return;

        // Decide whether to swap audio src
        const needSwap = currentSrcIndex < 0
            || (fetchedCount > currentSrcIndex && genDone)
            || (fetchedCount > currentSrcIndex && audio.duration > 0 && (audio.duration - audio.currentTime) < 2.0);

        if (!needSwap || swapPending) return;

        swapPending = true;
        const savePos = audio.currentTime || 0;
        const blob = buildBlobWav(audioChunks, chunkBoundaries);
        const url = URL.createObjectURL(blob);

        audio.src = url;
        audio.play().catch(function() {});

        // Restore position after enough data is loaded
        audio.addEventListener('canplay', function onCanPlay() {
            if (savePos > 0.3 && audio.duration > savePos) {
                audio.currentTime = savePos;
            }
            audio.removeEventListener('canplay', onCanPlay);
            if (oldBlobUrl) URL.revokeObjectURL(oldBlobUrl);
            oldBlobUrl = url;
            currentSrcIndex = fetchedCount;
            swapPending = false;
            setStatus('streaming... ' + fetchedCount + '/' + (d.total || '?') + ' chunks');
        }, { once: true });
    }

    // Initial fetch and play
    maybeRefresh();
    streamRefreshTimer = setInterval(maybeRefresh, 2000);
}

function handleGenBtn() {
    if (listenMode) {
        listen();
    } else if (isGenerating) {
        cancelGeneration();
    } else {
        generate();
    }
}

async function cancelGeneration() {
    if (!currentJobId) return;
    const btn = document.getElementById('genBtn');
    btn.disabled = true;
    setStatus('cancelling...');
    try {
        await fetch('/cancel/' + currentJobId, { method: 'POST' });
    } catch (e) {}
    // cleanup happens when polling detects the process exited
}

async function generate() {
    const text = document.getElementById('text').value.trim();
    if (!text) return;

    setGenBtn('cancel');
    setStatus('starting...');
    setProgress(0);
    document.getElementById('replayWrap').style.display = 'none';
    document.getElementById('replay').src = '';
    document.getElementById('scrubber').style.display = 'none';
    document.getElementById('pauseBtn').style.display = 'block';
    document.getElementById('pauseBtn').textContent = 'pause';
    isPaused = false;
    playbackStarted = false;
    fetchingChunks = false;
    pendingBuffers = [];
    genDone = false;
    decodedBuffers = [];
    chunkBoundaries = [];
    stopAllSources();
    stopScrubberLoop();

    if (audioCtx) { try { await audioCtx.close(); } catch(e){} }
    audioCtx = new (window.AudioContext || window.webkitAudioContext)({sampleRate: 44100});
    nextStartTime = 0;
    playbackOrigin = 0;
    fetchedChunks = 0;
    scheduledChunks = 0;

    try {
        const resp = await fetch('/generate', { method: 'POST', body: text });
        if (resp.status === 409) {
            setStatus('another generation in progress.');
            setGenBtn('generate');
            document.getElementById('pauseBtn').style.display = 'none';
            return;
        }
        const data = await resp.json();
        currentJobId = data.job_id;
        localStorage.setItem('tts_job', data.job_id);
        startPolling(data.job_id);
    } catch (err) {
        setStatus('error: ' + err.message);
        setGenBtn('generate');
    }
}

function startLatestPolling() {
    if (latestTimer) clearInterval(latestTimer);
    latestTimer = setInterval(async () => {
        try {
            const r = await fetch('/latest');
            if (!r.ok) return;
            const d = await r.json();
            if (d.job_id && d.job_id !== currentJobId) {
                switchToJob(d.job_id);
            }
        } catch (e) {}
    }, 2000);
}

function switchToJob(jobId) {
    currentJobId = jobId;
    localStorage.setItem('tts_job', jobId);
    stopAllSources();
    stopScrubberLoop();
    if (streamRefreshTimer) { clearInterval(streamRefreshTimer); streamRefreshTimer = null; }
    if (oldBlobUrl) { URL.revokeObjectURL(oldBlobUrl); oldBlobUrl = null; }
    audioChunks = [];
    document.getElementById('scrubber').style.display = 'none';
    document.getElementById('replayWrap').style.display = 'none';
    document.getElementById('pauseBtn').style.display = 'block';
    document.getElementById('pauseBtn').textContent = 'pause';
    if (audioCtx) { try { audioCtx.close(); } catch(e){} audioCtx = null; }
    fetchedChunks = 0;
    fetchingChunks = false;
    scheduledChunks = 0;
    pendingBuffers = [];
    decodedBuffers = [];
    chunkBoundaries = [];
    playbackStarted = false;
    genDone = false;
    isPaused = false;
    listenMode = true;
    setStatus('auto-detected job ' + jobId + '...');
    document.getElementById('pauseBtn').style.display = 'none';
    showListenButton();
    startPolling(jobId);
}

(function() {
    fetch('/latest').then(r => r.json()).then(d => {
        if (d.job_id) {
            switchToJob(d.job_id);
        } else {
            const saved = localStorage.getItem('tts_job');
            if (saved) {
                switchToJob(saved);
            }
        }
    }).catch(() => {
        const saved = localStorage.getItem('tts_job');
        if (saved) {
            switchToJob(saved);
        }
    });
    startLatestPolling();
})();

document.getElementById('scrubberTrack').addEventListener('click', function(e) {
    const rect = this.getBoundingClientRect();
    seekTo(Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width)));
});
</script>
</body>
</html>
"""


class TTSHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/":
            self._serve_html()
        elif self.path.startswith("/status/"):
            job_id = self.path.split("/status/")[1]
            self._serve_status(job_id)
        elif self.path.startswith("/audio/"):
            job_id = self.path.split("/audio/")[1].split("?")[0]
            self._serve_audio(job_id)
        elif self.path.startswith("/chunk/"):
            # /chunk/{job_id}/{index}
            parts = self.path.split("/chunk/")[1].split("/")
            if len(parts) == 2:
                self._serve_chunk(parts[0], int(parts[1]))
            else:
                self.send_error(404)
        elif self.path.startswith("/live/"):
            job_id = self.path.split("/live/")[1]
            self._serve_live(job_id)
        elif self.path == "/latest":
            self._serve_latest()
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path == "/generate":
            self._handle_generate()
        elif self.path.startswith("/cancel/"):
            job_id = self.path.split("/cancel/")[1]
            self._handle_cancel(job_id)
        else:
            self.send_error(404)

    def _serve_html(self):
        body = HTML_PAGE.encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _handle_generate(self):
        length = int(self.headers.get("Content-Length", 0))
        text = self.rfile.read(length).decode("utf-8").strip()
        if not text:
            self._json_response(400, {"error": "empty text"})
            return

        if not _gen_lock.acquire(blocking=False):
            self._json_response(409, {"error": "generation in progress"})
            return

        job_id = uuid.uuid4().hex[:8]
        tmp_dir = Path(f"/tmp/tts_{job_id}")
        tmp_dir.mkdir(parents=True, exist_ok=True)

        cmd = [
            BINARY,
            "--mode", "generate",
            "--dump-chunks",
            "--text", text,
            "--output", str(tmp_dir / "output.wav"),
        ]

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            cwd=WORK_DIR,
        )

        global _latest_job_id
        _latest_job_id = job_id

        _jobs[job_id] = {
            "proc": proc,
            "tmp_dir": tmp_dir,
            "started": time.time(),
            "total_chunks": None,
            "chunk_boundaries": [],  # list of boundary tags: "start","comma","sentence","newline"
            "current_phase": "starting",
            "phases": {},  # phase_name -> cumulative_ms
            "done": False,
            "returncode": None,
            "cancelled": False,
        }

        def _monitor():
            for line in proc.stdout:
                line_str = line.decode("utf-8", errors="replace")
                tagged = f"[{job_id}] {line_str}"
                print(tagged, end="")
                with _log_lock:
                    with open(LOG_FILE, "a") as lf:
                        lf.write(tagged)
                if line_str.startswith("[PHASE] "):
                    try:
                        parts = line_str.strip().split()
                        phase_name = parts[1]
                        phase_ms = parts[2].rstrip("ms")
                        _jobs[job_id]["current_phase"] = phase_name
                        _jobs[job_id]["phases"][phase_name] = float(phase_ms)
                    except (ValueError, IndexError):
                        pass
                if "Chunked text:" in line_str:
                    try:
                        rest = line_str.split("Chunked text:")[1]
                        n = int(rest.split("chunks")[0].strip())
                        _jobs[job_id]["total_chunks"] = n
                        # Parse boundary tags: "N chunks [start,sentence,comma,newline]"
                        if "[" in rest and "]" in rest:
                            tags_str = rest.split("[")[1].split("]")[0]
                            _jobs[job_id]["chunk_boundaries"] = tags_str.split(",")
                    except (ValueError, IndexError):
                        pass
            proc.wait()
            _jobs[job_id]["done"] = True
            _jobs[job_id]["returncode"] = proc.returncode
            _gen_lock.release()
            exit_msg = f"[{job_id}] Process exited with code {proc.returncode}\n"
            print(exit_msg, end="")
            with _log_lock:
                with open(LOG_FILE, "a") as lf:
                    lf.write(exit_msg)

        threading.Thread(target=_monitor, daemon=True).start()
        self._json_response(202, {"job_id": job_id})

    def _handle_cancel(self, job_id):
        if job_id not in _jobs:
            self._json_response(404, {"error": "unknown job"})
            return

        job = _jobs[job_id]
        if job["done"]:
            self._json_response(200, {"status": "already done"})
            return

        job["cancelled"] = True
        proc = job["proc"]
        proc.terminate()
        # Give it 2s to exit gracefully, then force kill
        def _force_kill():
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
        threading.Thread(target=_force_kill, daemon=True).start()
        print(f"[{job_id}] Cancelled by user")
        self._json_response(200, {"status": "cancelled"})

    def _serve_status(self, job_id):
        if job_id not in _jobs:
            self._json_response(404, {"error": "unknown job"})
            return

        job = _jobs[job_id]
        chunks_done = len(list(job["tmp_dir"].glob("chunk_*.wav")))

        self._json_response(200, {
            "job_id": job_id,
            "chunks_done": chunks_done,
            "total": job["total_chunks"],
            "chunk_boundaries": job["chunk_boundaries"],
            "done": job["done"],
            "returncode": job["returncode"],
            "cancelled": job["cancelled"],
            "elapsed_s": round(time.time() - job["started"], 1),
            "current_phase": job.get("current_phase", "starting"),
            "phases": job.get("phases", {}),
        })

    def _serve_chunk(self, job_id, index):
        if job_id not in _jobs:
            self.send_error(404, "Unknown job")
            return

        chunk_path = _jobs[job_id]["tmp_dir"] / f"chunk_{index:02d}.wav"
        if not chunk_path.exists():
            self.send_error(404, "Chunk not ready")
            return

        data = chunk_path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "audio/wav")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "public, max-age=3600")
        self.end_headers()
        self.wfile.write(data)

    def _serve_audio(self, job_id):
        if job_id not in _jobs:
            self.send_error(404, "Unknown job")
            return

        wav = _build_concat_wav(_jobs[job_id]["tmp_dir"], _jobs[job_id].get("chunk_boundaries"))
        if not wav:
            self.send_error(404, "No audio yet")
            return

        total = len(wav)
        range_hdr = self.headers.get("Range")

        if range_hdr and range_hdr.startswith("bytes="):
            spec = range_hdr[6:]
            parts = spec.split("-", 1)
            start = int(parts[0]) if parts[0] else 0
            end = int(parts[1]) if parts[1] else total - 1
            end = min(end, total - 1)
            length = end - start + 1

            self.send_response(206)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(length))
            self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(wav[start:end + 1])
        else:
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(total))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(wav)

    def _serve_live(self, job_id):
        if job_id not in _jobs:
            self.send_error(404)
            return
        job = _jobs[job_id]
        tmp_dir = job["tmp_dir"]
        boundaries = job.get("chunk_boundaries", [])

        self.send_response(200)
        self.send_header("Content-Type", "audio/wav")
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()

        # WAV header with unknown sizes (0xFFFFFFFF)
        header = struct.pack(
            "<4sI4s4sIHHIIHH4sI",
            b"RIFF", 0xFFFFFFFF, b"WAVE",
            b"fmt ", 16, 1, 1, 44100, 44100 * 2, 2, 16,
            b"data", 0xFFFFFFFF,
        )
        self._write_chunked(header)

        chunk_idx = 0
        try:
            while True:
                chunk_path = tmp_dir / f"chunk_{chunk_idx:02d}.wav"
                if chunk_path.exists():
                    data = chunk_path.read_bytes()
                    if len(data) > 44:
                        if chunk_idx > 0:
                            tag = boundaries[chunk_idx] if boundaries and chunk_idx < len(boundaries) else "sentence"
                            gap_s = _BOUNDARY_SILENCE.get(tag, 0.3)
                            silence = b"\x00\x00" * int(gap_s * 44100)
                            self._write_chunked(silence)
                        self._write_chunked(data[44:])
                    chunk_idx += 1
                elif job["done"]:
                    break
                else:
                    time.sleep(0.25)
        except (BrokenPipeError, ConnectionResetError, ConnectionError):
            pass
        self._write_chunked(b"", final=True)

    def _write_chunked(self, data: bytes, final: bool = False):
        if final:
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
            return
        if data:
            self.wfile.write(f"{len(data):x}\r\n".encode())
            self.wfile.write(data)
            self.wfile.write(b"\r\n")
            self.wfile.flush()

    def _serve_latest(self):
        self._json_response(200, {"job_id": _latest_job_id})

    def _json_response(self, code: int, data: dict):
        body = json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        pass


def main():
    if not Path(BINARY).exists():
        print(f"ERROR: Binary not found at {BINARY}")
        print("Run: cd engine && cargo build --release")
        return

    # Clear log file on startup
    LOG_FILE.write_text("")
    server = ThreadingHTTPServer(("0.0.0.0", PORT), TTSHandler)
    print(f"VEGA TTS METAL server on http://0.0.0.0:{PORT}")
    print(f"Binary: {BINARY}")
    print(f"Log file: {LOG_FILE}")
    print()
    print("Grep diagnostics:")
    print(f"  grep '\\[DIAG\\]' {LOG_FILE}")
    print(f"  grep 'REF LEAK' {LOG_FILE}")
    print()
    print("Expose with:")
    print(f"  cloudflared tunnel --url http://localhost:{PORT}")
    print()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
        server.shutdown()


if __name__ == "__main__":
    main()
