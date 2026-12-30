
"""
TinyASR - Lightweight speech recognition library.

Usage:

import tinyasr

print(tinyasr.transcribe("audio.mp3"))

print(tinyasr.languages)

asr = tinyasr.Recognizer(lang="uz")
print(asr.transcribe("audio.mp3"))
"""

import ctypes as C
import json
import struct
import threading
from array import array
from pathlib import Path
import platform

import miniaudio


__all__ = [
    "transcribe",
    "Recognizer",
    "AudioStream",
    "languages",
]


HOME = Path(__file__).resolve().parent
MODELS_DIR = HOME / "assets" / "models"


def _get_languages(home=HOME):
    """Return available languages from installed model files."""

    models_dir = Path(home) / "assets" / "models"

    if not models_dir.exists():
        return []

    return sorted(
        file.stem
        for file in models_dir.glob("*.tzf")
        if file.is_file()
    )


languages = _get_languages()


# Rust Module

def _load_library(assets_dir):
    """Automatically load the native TinyASR library for the current OS."""

    assets_dir = Path(assets_dir)
    system = platform.system()

    library_names = {
        "Windows": ["tinyasr.dll"],
        "Linux": ["libtinyasr.so", "tinyasr.so"],
        "Darwin": ["libtinyasr.dylib", "tinyasr.dylib"],
    }

    if system not in library_names:
        raise RuntimeError(
            f"Unsupported operating system: {system}. "
            "Supported systems: Windows, Linux, macOS."
        )

    candidates = [
        assets_dir / name
        for name in library_names[system]
    ]

    library_path = next(
        (path for path in candidates if path.is_file()),
        None
    )

    if library_path is None:
        searched = "\n".join(f"  - {path}" for path in candidates)

        raise FileNotFoundError(
            f"TinyASR native library not found for {system}.\n"
            f"Searched locations:\n{searched}\n\n"
            "Build the native library using the original Rust project:\n"
            "https://github.com/dkaraush/tinyasr\n\n"
            "Then place the compiled library inside:\n"
            f"{assets_dir}"
        )

    try:
        lib = C.CDLL(str(library_path))
    except OSError as exc:
        raise RuntimeError(
            f"Failed to load TinyASR library:\n"
            f"{library_path}\n\n"
            f"System error: {exc}\n"
            "Check that the library matches your OS and architecture "
            "and that its dependencies are installed."
        ) from exc

    signatures = {
        "tinyasr_load": (
            C.c_void_p,
            [
                C.c_char_p, C.c_size_t,
                C.c_char_p, C.c_size_t,
                C.c_char_p, C.c_size_t,
            ],
        ),
        "tinyasr_free": (None, [C.c_void_p]),
        "tinyasr_set_threads": (None, [C.c_void_p, C.c_uint32]),
        "tinyasr_file_new": (
            C.c_void_p,
            [
                C.c_void_p, C.c_char_p, C.c_uint32,
                C.c_char_p, C.c_size_t,
            ],
        ),
        "tinyasr_file_push": (
            None,
            [C.c_void_p, C.POINTER(C.c_float), C.c_size_t],
        ),
        "tinyasr_file_finish": (None, [C.c_void_p]),
        "tinyasr_file_next": (C.c_char_p, [C.c_void_p]),
        "tinyasr_file_free": (None, [C.c_void_p]),
    }

    for name, (restype, argtypes) in signatures.items():
        try:
            func = getattr(lib, name)
        except AttributeError as exc:
            raise RuntimeError(
                f"Native library is missing required function: {name}"
            ) from exc

        func.restype = restype
        func.argtypes = argtypes

    return lib


# ---------------------------------------------------------
# Recognizer
# ---------------------------------------------------------

class Recognizer:
    """
    Load an ASR model once and reuse it.

    Supported input:
        - File paths
        - Encoded audio bytes
        - bytearray
        - memoryview
        - NumPy arrays
        - Python lists

    Audio arrays must contain mono float32 samples at 16 kHz.

    threads sets how many CPU threads recognition uses. It changes
    only the speed, not the recognized text.
    """

    languages = languages

    def __init__(self, lang="uz", home=HOME, threads=4):

        if threads < 1:
            raise ValueError("threads must be at least 1")

        home = Path(home).resolve()
        assets_dir = home / "assets"
        models_dir = assets_dir / "models"
        
        asr_path = models_dir / f"{lang}.tzf"
        vad_path = models_dir / "silero_vad.onnx"

        if not asr_path.is_file():
            raise ValueError(
                f"Unsupported language: {lang}. "
                f"Available languages: {_get_languages(home)}"
            )

        if not vad_path.is_file():
            raise FileNotFoundError(
                f"VAD model not found: {vad_path}"
            )

        self._model = None
        self._lang = lang.encode("utf-8")
        self._lock = threading.RLock()

        self._lib = _load_library(assets_dir)

        asr = asr_path.read_bytes()
        vad = vad_path.read_bytes()

        err = C.create_string_buffer(512)

        self._model = self._lib.tinyasr_load(
            asr, len(asr),
            vad, len(vad),
            err, len(err),
        )

        if not self._model:
            raise RuntimeError(
                "Failed to load model: "
                + err.value.decode("utf-8", "replace")
            )

        self._lib.tinyasr_set_threads(self._model, threads)

    # Audio decoding

    @staticmethod
    def _decode_audio(source):
        """Decode an audio file or encoded audio bytes."""

        if isinstance(source, (bytes, bytearray, memoryview)):
            data = bytes(source)

        elif isinstance(source, (str, Path)):
            data = Path(source).read_bytes()

        else:
            raise TypeError(
                "Expected a file path or encoded audio bytes"
            )

        return miniaudio.decode(
            data,
            output_format=miniaudio.SampleFormat.FLOAT32,
            nchannels=1,
            sample_rate=16000,
        )

    # File / bytes transcription

    def words(self, source):
        """
        Return recognized words with timestamps.

        Example:
            [
                {"text": "Hello", "start": 0.1, "end": 0.4}
            ]
        """

        audio = self._decode_audio(source)

        return self.transcribe_pcm(audio.samples)

    def transcribe(self, source):
        """Transcribe an audio file or encoded audio bytes."""

        return " ".join(
            word["text"] for word in self.words(source)
        )

    def transcribe_bytes(self, data):
        """Transcribe encoded audio bytes."""

        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise TypeError("data must be bytes-like")

        return self.transcribe(data)

    # Raw PCM transcription

    def transcribe_pcm(self, samples):
        """
        Transcribe raw PCM float32 samples.

        Required:
            Sample rate: 16000 Hz
            Channels: 1
            Format: float32
        """

        if isinstance(samples, memoryview):
            samples = samples.cast("f")

        elif isinstance(samples, (bytes, bytearray)):
            if len(samples) % 4:
                raise ValueError("Invalid float32 PCM data")

            samples = memoryview(samples).cast("f")

        elif not isinstance(samples, array):
            if hasattr(samples, "astype"):
                samples = samples.astype("float32", copy=False)
                samples = samples.ravel()

            else:
                samples = array("f", samples)

        count = len(samples)

        if not count:
            return []

        # Ensure a contiguous float32 buffer.
        if isinstance(samples, array) and samples.typecode != "f":
            samples = array("f", samples)

        pcm = (C.c_float * count).from_buffer_copy(
            memoryview(samples).cast("B")
        )

        with self._lock:
            if not self._model:
                raise RuntimeError("Recognizer is closed")

            err = C.create_string_buffer(512)

            job = self._lib.tinyasr_file_new(
                self._model,
                self._lang,
                0,
                err,
                len(err),
            )

            if not job:
                raise RuntimeError(
                    "Failed to create ASR job: "
                    + err.value.decode("utf-8", "replace")
                )

            results = []

            try:
                for i in range(0, count, 16000):

                    n = min(16000, count - i)

                    part = C.cast(
                        C.byref(pcm, i * C.sizeof(C.c_float)),
                        C.POINTER(C.c_float),
                    )

                    self._lib.tinyasr_file_push(
                        job, part, n
                    )

                    results.extend(
                        self._drain(job)
                    )

                self._lib.tinyasr_file_finish(job)

                results.extend(
                    self._drain(job)
                )

            finally:
                self._lib.tinyasr_file_free(job)

            return results

    def _drain(self, job):
        """Read all currently available recognition results."""

        results = []

        while True:
            chunk = self._lib.tinyasr_file_next(job)

            if chunk is None:
                break

            results.extend(
                json.loads(chunk.decode("utf-8"))
            )

        return results

    # Streaming

    def stream(self):
        """Create a continuous audio streaming session."""

        return AudioStream(self)

    # Cleanup

    def close(self):
        """Release the loaded ASR model."""

        with self._lock:
            if self._model:
                self._lib.tinyasr_free(self._model)
                self._model = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# Real-time audio stream

class AudioStream:
    """
    Continuous ASR session.

    Audio format:
        - Mono
        - 16000 Hz
        - int16 or float32 PCM

    Usage:
        stream = asr.stream()
        results = stream.push(audio_bytes)
        final_results = stream.finish()
    """

    def __init__(self, recognizer):

        self.recognizer = recognizer
        self.job = None
        self.closed = False

        with recognizer._lock:

            if not recognizer._model:
                raise RuntimeError("Recognizer is closed")

            err = C.create_string_buffer(512)

            self.job = recognizer._lib.tinyasr_file_new(
                recognizer._model,
                recognizer._lang,
                0,
                err,
                len(err),
            )

            if not self.job:
                raise RuntimeError(
                    "Failed to create stream: "
                    + err.value.decode("utf-8", "replace")
                )

    def push(self, audio, sample_format="int16"):
        """
        Push an audio chunk.

        sample_format:
            int16   - Raw signed 16-bit PCM bytes
            float32 - Raw 32-bit floating point PCM bytes
        """

        if self.closed:
            raise RuntimeError("Stream is closed")

        # Convert incoming audio to float32.
        if isinstance(audio, (bytes, bytearray, memoryview)):

            data = bytes(audio)

            if sample_format == "int16":

                if len(data) % 2:
                    raise ValueError("Invalid int16 PCM data")

                values = array("h")
                values.frombytes(data)

                if struct.pack("=H", 1) != b"\x01\x00":
                    values.byteswap()

                count = len(values)

                samples = (C.c_float * count)(
                    *(value / 32768.0 for value in values)
                )

            elif sample_format == "float32":

                if len(data) % 4:
                    raise ValueError("Invalid float32 PCM data")

                count = len(data) // 4

                samples = (C.c_float * count).from_buffer_copy(data)

            else:
                raise ValueError(
                    "sample_format must be 'int16' or 'float32'"
                )

        else:

            if hasattr(audio, "astype"):
                audio = audio.astype("float32", copy=False)
                audio = audio.ravel()

            samples = (C.c_float * len(audio))(*audio)
            count = len(samples)

        if count == 0:
            return []

        with self.recognizer._lock:

            if self.closed or not self.job:
                raise RuntimeError("Stream is closed")

            self.recognizer._lib.tinyasr_file_push(
                self.job,
                samples,
                count,
            )

            return self.recognizer._drain(self.job)

    def finish(self):
        """Finish the stream and retrieve remaining results."""

        if self.closed:
            return []

        with self.recognizer._lock:

            if self.closed:
                return []

            self.recognizer._lib.tinyasr_file_finish(
                self.job
            )

            results = self.recognizer._drain(
                self.job
            )

            self.recognizer._lib.tinyasr_file_free(
                self.job
            )

            self.job = None
            self.closed = True

            return results

    def close(self):
        """Close the streaming session."""

        return self.finish()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# Default recognizer

_default = None
_default_lock = threading.Lock()


def transcribe(source, lang="uz"):
    """
    Simple transcription API.

    Accepts:
        - File path
        - Encoded audio bytes
        - bytearray
        - memoryview
    """

    global _default

    with _default_lock:

        if (
            _default is None
            or _default._lang != lang.encode("utf-8")
        ):

            if _default is not None:
                _default.close()

            _default = Recognizer(lang=lang)

        recognizer = _default

    return recognizer.transcribe(source)


def transcribe_bytes(data, lang="uz"):
    """Transcribe encoded audio bytes."""

    return transcribe(data, lang=lang)


def close():
    """Close the default recognizer."""

    global _default

    with _default_lock:

        if _default is not None:
            _default.close()
            _default = None
