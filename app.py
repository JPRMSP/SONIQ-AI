
import streamlit as st
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import scipy.signal as signal
from scipy.fft import rfft, rfftfreq, dct
from scipy.linalg import toeplitz
from collections import deque
import threading
import time
import av

from streamlit_webrtc import (
    webrtc_streamer,
    WebRtcMode,
    AudioProcessorBase
)

st.set_page_config(
    page_title="SONIQ AI",
    page_icon="🎧",
    layout="wide"
)

st.title("SONIQ AI")
st.header("Real-Time Speech & Music Intelligence Lab")

st.write(
    "Analyze speech and music using digital signal processing."
)

with st.sidebar:
    st.title("Control Center")

    frame_size = st.select_slider(
        "Analysis window",
        options=[1024, 2048, 4096],
        value=2048
    )

    pitch_min = st.slider("Minimum pitch (Hz)", 50, 150, 70)
    pitch_max = st.slider("Maximum pitch (Hz)", 200, 1000, 500)

    noise_threshold = st.slider(
        "Voice activity threshold (dBFS)",
        -80, -10, -45
    )


# =====================================
# SIGNAL PROCESSING FUNCTIONS
# =====================================

def calculate_rms(x):
    return float(np.sqrt(np.mean(x ** 2) + 1e-12))


def calculate_db(x):
    return 20 * np.log10(calculate_rms(x) + 1e-12)


def calculate_zcr(x):
    if len(x) < 2:
        return 0.0
    return float(np.mean(np.abs(np.diff(np.signbit(x)))))


def calculate_spectral_features(x, sr):

    spectrum = np.abs(rfft(x * np.hanning(len(x))))
    frequencies = rfftfreq(len(x), 1 / sr)

    total = np.sum(spectrum) + 1e-12

    centroid = np.sum(frequencies * spectrum) / total

    bandwidth = np.sqrt(
        np.sum(((frequencies - centroid) ** 2) * spectrum)
        / total
    )

    flatness = (
        np.exp(np.mean(np.log(spectrum + 1e-12)))
        / (np.mean(spectrum) + 1e-12)
    )

    dominant = frequencies[np.argmax(spectrum)]

    return frequencies, spectrum, float(centroid), float(bandwidth), float(flatness), float(dominant)


def detect_pitch(x, sr):

    x = x - np.mean(x)

    if calculate_rms(x) < 0.005:
        return 0.0

    x = x * np.hanning(len(x))

    correlation = signal.correlate(
        x, x, mode="full", method="fft"
    )

    correlation = correlation[len(correlation)//2:]

    minimum = max(1, int(sr / pitch_max))
    maximum = min(len(correlation) - 1, int(sr / pitch_min))

    if maximum <= minimum:
        return 0.0

    section = correlation[minimum:maximum + 1]
    peak = np.argmax(section) + minimum

    if correlation[peak] < 0.2 * correlation[0]:
        return 0.0

    return float(sr / peak)


# =====================================
# LPC FORMANT ESTIMATION
# =====================================

def calculate_lpc_formants(x, sr, order=16):

    if len(x) <= order + 1:
        return []

    x = signal.lfilter([1, -0.97], [1], x)
    x = x * np.hamming(len(x))

    ac = signal.correlate(
        x, x, mode="full", method="fft"
    )

    ac = ac[len(ac)//2:]

    if len(ac) <= order:
        return []

    r = ac[:order + 1]

    try:

        coefficients = np.linalg.solve(
            toeplitz(r[:-1]), -r[1:]
        )

        roots = np.roots(
            np.concatenate(([1], coefficients))
        )

        roots = roots[np.imag(roots) >= 0]

        frequencies = np.angle(roots) * sr / (2 * np.pi)

        bandwidths = (
            -0.5 * sr / (2 * np.pi)
            * np.log(np.abs(roots) + 1e-12)
        )

        formants = [
            float(f)
            for f, bw in zip(frequencies, bandwidths)
            if 200 < f < 4000 and bw < 700
        ]

        return sorted(formants)[:4]

    except (np.linalg.LinAlgError, ValueError):
        return []


# =====================================
# MFCC EXTRACTION - CORRECTED
# =====================================

def calculate_mfcc(x, sr):

    n_fft = 2048

    if len(x) < n_fft:
        x = np.pad(x, (0, n_fft - len(x)))

    x = x[:n_fft]

    spectrum = np.abs(
        rfft(x * np.hamming(n_fft))
    ) ** 2

    def hz_to_mel(f):
        return 2595 * np.log10(1 + f / 700)

    def mel_to_hz(m):
        return 700 * (10 ** (m / 2595) - 1)

    mel_points = np.linspace(
        hz_to_mel(0),
        hz_to_mel(sr / 2),
        26
    )

    hz_points = mel_to_hz(mel_points)

    bins = np.floor(
        (n_fft + 1) * hz_points / sr
    ).astype(int)

    bins = np.clip(
        bins, 0, len(spectrum) - 1
    )

    bank = np.zeros((24, len(spectrum)))

    for i in range(1, 25):

        left, center, right = bins[i-1:i+2]

        if center > left:
            for j in range(left, center):
                bank[i-1, j] = (j-left)/(center-left)

        if right > center:
            for j in range(center, right):
                bank[i-1, j] = (right-j)/(right-center)

    energies = np.dot(bank, spectrum)

    log_energies = np.log(energies + 1e-10)

    # Correct DCT implementation
    mfcc = dct(
        log_energies,
        type=2,
        norm="ortho"
    )[:13]

    return mfcc


# =====================================
# LIVE AUDIO PROCESSOR
# =====================================

class LiveAudioProcessor(AudioProcessorBase):

    def __init__(self):

        self.lock = threading.Lock()

        self.metrics = {}
        self.waveform = np.zeros(2048)
        self.frequencies = np.zeros(1025)
        self.spectrum = np.zeros(1025)

        self.spectrogram = deque(maxlen=60)
        self.history = deque(maxlen=100)
        self.flux_history = deque(maxlen=500)

        self.previous_spectrum = None
        self.sr = 48000
        self.last_update = 0

    def recv(self, frame):

        try:

            raw = frame.to_ndarray()

            if raw.ndim == 2:
                raw = np.mean(raw, axis=0)

            if np.issubdtype(raw.dtype, np.integer):

                info = np.iinfo(raw.dtype)

                audio = raw.astype(np.float32) / max(
                    abs(info.min), info.max
                )

            else:
                audio = raw.astype(np.float32)

            audio = np.nan_to_num(audio)

            self.sr = frame.sample_rate or 48000

            if len(audio) < 128:
                return frame

            rms = calculate_rms(audio)
            db = calculate_db(audio)
            zcr = calculate_zcr(audio)

            (
                frequencies,
                spectrum,
                centroid,
                bandwidth,
                flatness,
                dominant
            ) = calculate_spectral_features(audio, self.sr)

            pitch = detect_pitch(audio, self.sr)

            normalized = spectrum / (
                np.sum(spectrum) + 1e-12
            )

            if self.previous_spectrum is not None:

                if len(normalized) == len(self.previous_spectrum):

                    flux = np.sum(
                        np.maximum(
                            normalized - self.previous_spectrum,
                            0
                        )
                    )

                    self.flux_history.append(float(flux))

            self.previous_spectrum = normalized

            if db < noise_threshold:
                label = "SILENCE / LOW ENERGY"
            elif pitch > 0:
                label = "VOICED AUDIO DETECTED"
            elif centroid > 2500 and flatness > 0.1:
                label = "MUSIC / COMPLEX AUDIO"
            else:
                label = "GENERAL AUDIO ACTIVITY"

            with self.lock:

                self.waveform = audio.copy()
                self.spectrum = spectrum.copy()
                self.frequencies = frequencies.copy()

                self.spectrogram.append(spectrum.copy())

                self.history.append({
                    "pitch": pitch,
                    "db": db,
                    "centroid": centroid
                })

                self.metrics = {
                    "rms": rms,
                    "db": db,
                    "pitch": pitch,
                    "zcr": zcr,
                    "centroid": centroid,
                    "bandwidth": bandwidth,
                    "flatness": flatness,
                    "dominant": dominant,
                    "label": label
                }

                self.last_update = time.time()

        except Exception as e:
            print("Audio processing error:", e)

        return frame

    def snapshot(self):

        with self.lock:

            return {
                "metrics": self.metrics.copy(),
                "waveform": self.waveform.copy(),
                "spectrum": self.spectrum.copy(),
                "frequencies": self.frequencies.copy(),
                "spectrogram": list(self.spectrogram),
                "history": list(self.history),
                "flux": list(self.flux_history),
                "sr": self.sr,
                "last_update": self.last_update
            }


# =====================================
# MICROPHONE CONNECTION
# =====================================

@st.cache_resource
def get_processor():
    return LiveAudioProcessor()


processor = get_processor()

st.header("Live Microphone Input")

ctx = webrtc_streamer(
    key="soniq-audio",
    mode=WebRtcMode.SENDONLY,
    audio_processor_factory=lambda: processor,
    media_stream_constraints={
        "audio": True,
        "video": False
    },
    async_processing=True
)

st.write("Click START and allow microphone access.")


# =====================================
# REAL-TIME DASHBOARD
# =====================================

@st.fragment(run_every=0.5)
def live_dashboard():

    data = processor.snapshot()
    m = data["metrics"]

    if not m or time.time() - data["last_update"] > 5:
        st.warning("Waiting for live microphone input...")
        return

    st.header("Audio Intelligence Dashboard")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Pitch",
        f"{m['pitch']:.1f} Hz" if m["pitch"] else "--"
    )

    c2.metric("Loudness", f"{m['db']:.1f} dBFS")
    c3.metric("Spectral Centroid", f"{m['centroid']:.1f} Hz")
    c4.metric("Zero Crossing Rate", f"{m['zcr']:.4f}")

    st.success(f"Audio Status: {m['label']}")

    # WAVEFORM

    left, right = st.columns(2)

    with left:

        st.subheader("1. Live Waveform")

        fig = go.Figure()

        fig.add_trace(go.Scatter(
            y=data["waveform"],
            mode="lines",
            name="Waveform"
        ))

        fig.update_layout(
            height=280,
            title="Amplitude vs Samples",
            xaxis_title="Samples",
            yaxis_title="Amplitude"
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
            key="waveform_chart"
        )

    # FFT

    with right:

        st.subheader("2. Frequency Spectrum")

        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=data["frequencies"],
            y=20*np.log10(data["spectrum"] + 1e-8),
            mode="lines",
            name="FFT"
        ))

        fig.update_layout(
            height=280,
            title="FFT Frequency Analysis",
            xaxis_title="Frequency (Hz)",
            yaxis_title="Magnitude (dB)",
            xaxis_range=[0, min(8000, data["sr"]/2)]
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
            key="fft_chart"
        )

    # SPECTROGRAM

    st.subheader("3. Live Spectrogram")

    if data["spectrogram"]:

        spec = np.array(data["spectrogram"])

        spec_db = 20*np.log10(spec.T + 1e-8)

        fig = go.Figure(
            data=go.Heatmap(
                z=spec_db,
                colorscale="Turbo",
                colorbar=dict(title="Magnitude (dB)")
            )
        )

        fig.update_layout(
            height=350,
            xaxis_title="Time Frames",
            yaxis_title="Frequency Bins"
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
            key="spectrogram_chart"
        )

    # SPEECH ANALYSIS

    st.header("Speech Signal Analysis")

    audio = data["waveform"]
    sr = data["sr"]

    formants = calculate_lpc_formants(audio, sr)
    mfcc = calculate_mfcc(audio, sr)

    a, b = st.columns(2)

    with a:

        st.subheader("4. LPC Formants")

        if formants:

            for i, f in enumerate(formants):
                st.metric(f"Formant F{i+1}", f"{f:.1f} Hz")

        else:
            st.info("Speak a sustained vowel such as AAAA.")

    with b:

        st.subheader("5. MFCC Coefficients")

        fig = px.bar(
            x=[f"C{i}" for i in range(13)],
            y=mfcc,
            color=mfcc,
            color_continuous_scale="Viridis"
        )

        fig.update_layout(
            height=280,
            xaxis_title="MFCC Coefficient",
            yaxis_title="Coefficient Value"
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
            key="mfcc_chart"
        )

    # MUSIC ANALYSIS

    st.header("Music Intelligence")

    flux = np.array(data["flux"], dtype=float)

    bpm = 0.0

    if len(flux) >= 100:

        flux = flux - np.mean(flux)

        ac = signal.correlate(
            flux,
            flux,
            mode="full",
            method="fft"
        )

        ac = ac[len(ac)//2:]

        frame_rate = 50

        minimum = int(frame_rate * 60 / 180)
        maximum = int(frame_rate * 60 / 60)

        if len(ac) > maximum:

            peak = np.argmax(
                ac[minimum:maximum+1]
            ) + minimum

            if ac[peak] > 0:
                bpm = 60 * frame_rate / peak

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Estimated Tempo",
        f"{bpm:.1f} BPM" if bpm else "--"
    )

    c2.metric(
        "Spectral Bandwidth",
        f"{m['bandwidth']:.1f} Hz"
    )

    c3.metric(
        "Spectral Flatness",
        f"{m['flatness']:.4f}"
    )

    # FEATURE TRENDS

    st.header("Acoustic Feature Trends")

    history = data["history"]

    if len(history) > 1:

        fig = go.Figure()

        fig.add_trace(go.Scatter(
            y=[h["pitch"] for h in history],
            name="Pitch (Hz)"
        ))

        fig.add_trace(go.Scatter(
            y=[h["db"] for h in history],
            name="Loudness (dBFS)",
            yaxis="y2"
        ))

        fig.update_layout(
            height=320,
            yaxis=dict(title="Pitch (Hz)"),
            yaxis2=dict(
                title="Loudness (dBFS)",
                overlaying="y",
                side="right"
            )
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
            key="trend_chart"
        )

    # DOWNLOAD REPORT

    st.header("Download Analysis Report")

    report = f"""
SONIQ AI - AUDIO ANALYSIS REPORT

Sample Rate: {sr} Hz
Pitch: {m['pitch']:.2f} Hz
RMS Energy: {m['rms']:.6f}
Loudness: {m['db']:.2f} dBFS
Spectral Centroid: {m['centroid']:.2f} Hz
Spectral Bandwidth: {m['bandwidth']:.2f} Hz
Spectral Flatness: {m['flatness']:.5f}
Zero Crossing Rate: {m['zcr']:.5f}
Dominant Frequency: {m['dominant']:.2f} Hz
Estimated Tempo: {bpm:.2f} BPM
LPC Formants: {formants}
MFCC: {np.round(mfcc, 3).tolist()}
Audio Classification: {m['label']}
"""

    st.download_button(
        "Download Audio Report",
        data=report,
        file_name="soniq_analysis_report.txt",
        mime="text/plain"
    )


if ctx.state.playing:
    live_dashboard()


st.divider()

st.write(
    "SONIQ AI | Speech and Music Signal Processing"
)
