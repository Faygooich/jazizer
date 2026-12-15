0<0# : ^
'''
@echo off
chcp 65001 >nul
setlocal
title JAZIZER

rem ================= НАСТРОЙКИ =================
rem Свинг: 0.50 = ровно, 0.60 = лёгкий, 0.67 = триольный (классика джаза), 0.75 = шаффл
rem Если в треке уже есть свинг, он усиливается поверх (стакается), а не сбрасывается
set "JAZ_SWING=0.66"
rem Насколько громче первая доля такта, в децибелах
set "JAZ_ACCENT_DB=5"
rem Долей в такте (4 для 4/4, 3 для вальса)
set "JAZ_BEATS_PER_BAR=4"
rem Свой темп, если автоопределение ошиблось (0 = определить автоматически)
set "JAZ_BPM=0"
rem =============================================

set "PYTHONIOENCODING=utf-8"
set "PY="
where python >nul 2>nul && set "PY=python"
if not defined PY where py >nul 2>nul && set "PY=py"
if not defined PY (
  echo [!] Python не найден. Поставь его с https://www.python.org/downloads/
  echo     и при установке отметь галочку "Add python.exe to PATH".
  pause & exit /b 1
)

if "%~1"=="" (
  echo.
  echo   JAZIZER - перетащи аудиофайл ^(wav, mp3, m4a, flac, ogg...^) прямо на jazizer.bat
  echo   или запусти:  jazizer.bat "песня.mp3"
  echo.
  pause & exit /b 1
)

%PY% -c "import librosa, soundfile, numpy, av" >nul 2>nul || (
  echo Первый запуск: ставлю librosa, soundfile, numpy, av...
  %PY% -m pip install --user --quiet librosa soundfile numpy av || (echo [!] Не удалось поставить библиотеки & pause & exit /b 1)
)

%PY% "%~f0" %*
echo.
pause
exit /b
'''

# ---------------------------- Python part ----------------------------
import os
import warnings
warnings.filterwarnings("ignore")
import sys
import numpy as np
import librosa
import soundfile as sf

SWING = float(os.environ.get("JAZ_SWING", "0.66"))
ACCENT_DB = float(os.environ.get("JAZ_ACCENT_DB", "5"))
BEATS_PER_BAR = int(os.environ.get("JAZ_BEATS_PER_BAR", "4"))
FORCED_BPM = float(os.environ.get("JAZ_BPM", "0"))
N_FFT = 2048
HOP = 512


def detect_beats(y_mono, sr):
    kw = {}
    if FORCED_BPM > 0:
        kw = dict(start_bpm=FORCED_BPM, tightness=1000)
    tempo, beats = librosa.beat.beat_track(y=y_mono, sr=sr, units="time", **kw)
    tempo = float(np.atleast_1d(tempo)[0])
    beats = np.asarray(beats, dtype=float)
    if len(beats) >= 2:  # extend the grid to the start and end of the track
        step = float(np.median(np.diff(beats)))
        dur = len(y_mono) / sr
        head = np.arange(beats[0] - step, -step * 0.5, -step)[::-1]
        head = head[head >= 0]
        tail = np.arange(beats[-1] + step, dur, step)
        beats = np.concatenate([head, beats, tail])
    return tempo, beats


def analyze_swing(y_mono, sr, beats):
    """Find where the notes really sit inside a beat. Returns (grid_offset, swing_in):
    grid_offset - fraction of a beat to shift the grid so it lands on the real beat,
    swing_in    - the swing ratio already present (0.5 = straight)."""
    env = librosa.onset.onset_strength(y=y_mono, sr=sr, hop_length=256)
    t = librosa.frames_to_time(np.arange(len(env)), sr=sr, hop_length=256)
    idx = np.searchsorted(beats, t) - 1
    ok = (idx >= 0) & (idx < len(beats) - 1)
    ph = (t[ok] - beats[idx[ok]]) / (beats[idx[ok] + 1] - beats[idx[ok]])
    nb = 48
    h, _ = np.histogram(ph, bins=nb, range=(0, 1), weights=env[ok])
    k = np.array([1, 2, 3, 2, 1], float)
    h = np.convolve(np.r_[h[-2:], h, h[:2]], k / k.sum(), mode="valid")
    i1 = int(np.argmax(h))
    dist = np.minimum(np.abs(np.arange(nb) - i1), nb - np.abs(np.arange(nb) - i1))
    h2 = np.where(dist > nb * 0.15, h, 0)
    i2 = int(np.argmax(h2))
    p1, p2 = (i1 + 0.5) / nb, (i2 + 0.5) / nb
    base = np.median(h)
    if h2[i2] - base < 0.15 * (h[i1] - base):
        return p1 if p1 < 0.5 else p1 - 1, 0.5
    d = (p2 - p1) % 1
    if d < 0.5:      # grid sits on the swung "and": the real beat is the 2nd note
        off, r = p2, 1 - d
    else:
        off, r = p1, d
    if off > 0.5:
        off -= 1
    if abs(r - 0.5) < 0.06:
        r = 0.5
    return off, r


def shift_grid(beats, off):
    step = np.diff(beats)
    step = np.r_[step, step[-1]]
    b = beats + off * step
    return b[b >= 0]


def find_downbeats(y_mono, sr, beats):
    """Pick which beat of the bar is '1': the phase with the strongest bass hits."""
    if len(beats) < BEATS_PER_BAR * 2:
        return beats[::BEATS_PER_BAR]
    env = librosa.onset.onset_strength(y=y_mono, sr=sr, fmax=300, n_mels=8)
    rms = librosa.feature.rms(y=y_mono)[0]
    frames = np.clip(librosa.time_to_frames(beats, sr=sr), 0, len(env) - 1)
    score = env[frames] / (env.max() + 1e-9) + rms[np.clip(frames, 0, len(rms) - 1)] / (rms.max() + 1e-9)
    phases = [score[p::BEATS_PER_BAR].mean() for p in range(BEATS_PER_BAR)]
    p = int(np.argmax(phases))
    return beats[p::BEATS_PER_BAR]


def swing_map(t_out, beats, s, r=0.5):
    """Output time -> input time. Each beat keeps its place; the offbeat that sits
    at r of the beat in the input is moved to s of the beat in the output."""
    t_in = t_out.copy()
    for b0, b1 in zip(beats[:-1], beats[1:]):
        L = b1 - b0
        m = (t_out >= b0) & (t_out < b1)
        u = t_out[m] - b0
        split = s * L
        t_in[m] = np.where(
            u < split,
            b0 + u * (r / s),
            b0 + r * L + (u - split) * ((1 - r) / (1 - s)),
        )
    return t_in


def phase_vocoder(D, steps):
    """Phase vocoder with an arbitrary (time-varying) read position per output frame.
    D: (channels, bins, frames)."""
    ch, n_bins, n_frames = D.shape
    phi_adv = np.linspace(0, np.pi * HOP, n_bins)
    D = np.concatenate([D, np.zeros((ch, n_bins, 2), D.dtype)], axis=2)
    out = np.zeros((ch, n_bins, len(steps)), dtype=D.dtype)
    phase = np.angle(D[:, :, 0])
    for t, step in enumerate(steps):
        i = int(step)
        a = step - i
        c0, c1 = D[:, :, i], D[:, :, i + 1]
        mag = (1 - a) * np.abs(c0) + a * np.abs(c1)
        out[:, :, t] = mag * np.exp(1j * phase)
        dp = np.angle(c1) - np.angle(c0) - phi_adv
        dp -= 2 * np.pi * np.round(dp / (2 * np.pi))
        phase = phase + phi_adv + dp
    return out


def apply_swing(y, sr, beats, r_in, s_out):
    if abs(s_out - r_in) < 0.005 or len(beats) < 2:
        return y
    n_frames = 1 + len(y[0]) // HOP
    t_out = np.arange(n_frames) * HOP / sr
    t_in = swing_map(t_out, beats, s_out, r_in)
    steps = np.clip(t_in * sr / HOP, 0, n_frames - 1.001)
    D = np.stack([librosa.stft(c, n_fft=N_FFT, hop_length=HOP) for c in y])
    steps = np.clip(steps, 0, D.shape[2] - 1.001)
    D2 = phase_vocoder(D, steps)
    return np.stack([librosa.istft(d, hop_length=HOP, n_fft=N_FFT, length=len(y[0])) for d in D2])


def apply_accent(y, sr, downbeats):
    if ACCENT_DB <= 0:
        return y
    n = y.shape[1]
    t = np.arange(n) / sr
    boost = np.zeros(n)
    peak = 10 ** (ACCENT_DB / 20) - 1
    attack, tau = 0.010, 0.18
    for d in downbeats:
        a0 = max(d - attack, 0)
        i0, i1 = int(a0 * sr), min(int((d + tau * 5) * sr), n)
        tt = t[i0:i1]
        env = np.where(tt < d, (tt - a0) / attack, np.exp(-(tt - d) / tau))
        boost[i0:i1] = np.maximum(boost[i0:i1], peak * env)
    return y * (1 + boost)


def load_audio(path):
    """soundfile for wav/flac/ogg/mp3, PyAV (bundled ffmpeg) for m4a/aac/anything else."""
    try:
        y, sr = sf.read(path, dtype="float32", always_2d=True)
        return y.T, sr
    except Exception:
        pass
    import av
    with av.open(path) as f:
        st = f.streams.audio[0]
        sr = st.rate
        ch = st.channels
        rs = av.AudioResampler(format="fltp", layout="stereo" if ch >= 2 else "mono", rate=sr)
        parts = []
        for frame in f.decode(st):
            for fr in rs.resample(frame):
                parts.append(fr.to_ndarray())
        for fr in rs.resample(None):
            parts.append(fr.to_ndarray())
    return np.concatenate(parts, axis=1).astype(np.float32), sr


def process(path):
    print(f"\n>>> {os.path.basename(path)}")
    y, sr = load_audio(path)
    y_mono = librosa.to_mono(y)

    tempo, beats = detect_beats(y_mono, sr)
    if len(beats) < 2:
        print("   [!] Не нашёл ритм, пропускаю.")
        return
    print(f"   BPM: {tempo:.1f}   (долей найдено: {len(beats)})")

    off, r_in = analyze_swing(y_mono, sr, beats)
    if abs(off) > 0.03:
        beats = shift_grid(beats, off)
    s_out = min(r_in + (SWING - 0.5) * (1 - r_in) / 0.5, 0.85) if SWING > 0.5 else r_in
    if r_in > 0.5:
        print(f"   В треке уже есть свинг: {r_in:.2f} -> добавляю сверху до {s_out:.2f}")
    else:
        print(f"   Трек ровный -> свинг {s_out:.2f}")

    downbeats = find_downbeats(y_mono, sr, beats)
    print(f"   Первых долей: {len(downbeats)}, акцент +{ACCENT_DB:g} дБ")

    print("   Обработка... (может занять минуту)")
    y = apply_swing(y, sr, beats, r_in, s_out)
    y = apply_accent(y, sr, downbeats)

    pk = np.max(np.abs(y))
    if pk > 0.98:
        y *= 0.98 / pk

    out = os.path.splitext(path)[0] + "_jazz.wav"
    sf.write(out, y.T, sr, subtype="PCM_16")
    print(f"   Готово: {out}")


if __name__ == "__main__":
    print("=== JAZIZER ===")
    for p in sys.argv[1:]:
        try:
            process(p)
        except Exception as e:
            print(f"   [!] Ошибка с {p}: {e}")
