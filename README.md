# TinyASR for Python

**A lightweight Python interface for TinyASR — powered by Rust.**

TinyASR for Python brings the original [dkaraush/tinyasr](https://github.com/dkaraush/tinyasr) speech recognition engine to Python with a simple and convenient API.

The original Rust implementation was adapted to Python using `ctypes`, making it possible to use TinyASR from Python applications without rewriting the recognition engine.

## Features

- Simple Python API.
- Native Rust inference engine.
- Audio file transcription.
- In-memory audio processing (`bytes`, `bytearray`, `memoryview`).
- Raw PCM audio support.
- Word-level timestamps.
- Streaming audio API.
- Multiple language model support.
- Model reuse between transcription requests.
- Silero VAD integration.

## Installation

Clone this repository, then install it from the project folder:

```bash
pip install .
```

Or using uv:

```bash
uv pip install .
```

This also installs the `miniaudio` dependency. The Windows and Linux libraries, the Uzbek model and the Silero VAD model are included.

### Native Library

The wrapper picks the native library for the current operating system from `tinyasr/assets/`:

| Platform | Expected filename | Included |
|---|---|---|
| Windows (x86-64) | `tinyasr.dll` | Yes |
| Linux (x86-64, glibc 2.34+) | `libtinyasr.so` | Yes |
| macOS | `libtinyasr.dylib` | No, build it from source |

**Building from source**

Install Rust and Cargo, then build the original project as a shared library:

```bash
git clone https://github.com/dkaraush/tinyasr
cd tinyasr
cargo rustc --release --lib --features c-api --crate-type cdylib
```

Copy the library from `target/release/` into `tinyasr/assets/`, then install the package.

## Language Models

The Uzbek model (`uz.tzf`) is included. Models for other languages are available from the original project as `.tzf.gz` files:

https://github.com/dkaraush/tinyasr/tree/main/models

Decompress the file and place the resulting `.tzf` next to the existing models before installing the package:

```text
tinyasr/
└── assets/
    └── models/
        ├── uz.tzf
        ├── silero_vad.onnx
        └── ...
```

The available languages are detected automatically from installed `.tzf` files.

```python
import tinyasr

print(tinyasr.languages)
```

Example:

```python
['uz']
```

## Quick Start

```python
import tinyasr

text = tinyasr.transcribe("audio.wav")

print(text)
```

The default language is Uzbek (`uz`).

## Using a Recognizer

For repeated transcription requests, create a recognizer instance and reuse the loaded model.

```python
import tinyasr

with tinyasr.Recognizer(lang="uz") as asr:
    print(asr.transcribe("audio.wav"))
    print(asr.transcribe("audio2.wav"))
```

### Threads

Recognition uses 4 CPU threads by default. Change this with `threads`:

```python
asr = tinyasr.Recognizer(lang="uz", threads=2)
```

The number of threads affects only the speed, not the recognized text. Speed for a 53-second recording on an AMD Ryzen 5 7535HS (6 cores):

| Threads | Speed |
|---|---|
| 1 | 26x realtime |
| 2 | 43x realtime |
| 4 | 62x realtime |
| 6 | 68x realtime |

## Audio Input

TinyASR accepts both file paths and encoded audio data.

### File

```python
text = asr.transcribe("audio.wav")
```

### Bytes

```python
with open("audio.wav", "rb") as f:
    audio_data = f.read()

text = asr.transcribe(audio_data)
```

Supported in-memory input types:

- `bytes`
- `bytearray`
- `memoryview`

### Word-Level Timestamps

```python
words = asr.words("audio.wav")

for word in words:
    print(word["text"], word["start"], word["end"])
```

## Raw PCM Audio

You can also process raw PCM samples without encoding them into an audio file.

`transcribe_pcm()` expects:

- Sample rate: 16000 Hz
- Channels: 1 (mono)
- Format: float32

```python
import numpy as np
import tinyasr

audio = np.zeros(16000, dtype=np.float32)

with tinyasr.Recognizer(lang="uz") as asr:
    results = asr.transcribe_pcm(audio)
    print(results)
```

NumPy is optional and only needed for this example.

## Real-Time Streaming

TinyASR provides a streaming interface for sending continuous PCM audio chunks to a single recognition session.

```python
import tinyasr

asr = tinyasr.Recognizer(lang="uz")

with asr.stream() as stream:
    results = stream.push(
        audio_chunk,
        sample_format="int16"
    )

    for word in results:
        print(word["text"])

    remaining = stream.finish()

asr.close()
```

### Streaming Audio Requirements

| Property | Value |
|---|---|
| Sample rate | 16000 Hz |
| Channels | Mono |
| PCM formats | int16, float32 |

Streaming uses one persistent native ASR job instead of creating a new recognition session for every chunk.

Note: Recognition results are not guaranteed after every chunk. Partial-result behavior depends on the native Rust implementation and its VAD/segmentation logic.

## API Reference

### Module

| API | Description |
|---|---|
| `tinyasr.transcribe()` | Transcribe an audio file or bytes |
| `tinyasr.transcribe_bytes()` | Transcribe encoded audio bytes |
| `tinyasr.languages` | List available language models |
| `tinyasr.close()` | Release the default recognizer |

### Recognizer

| Method | Description |
|---|---|
| `Recognizer(lang="uz", threads=4)` | Initialize a recognizer |
| `asr.transcribe()` | Transcribe audio |
| `asr.transcribe_bytes()` | Transcribe audio bytes |
| `asr.words()` | Return word-level timestamps |
| `asr.transcribe_pcm()` | Process raw PCM samples |
| `asr.stream()` | Create a streaming session |
| `asr.close()` | Release model resources |

### AudioStream

| Method | Description |
|---|---|
| `stream.push()` | Send an audio chunk |
| `stream.finish()` | Finish recognition |
| `stream.close()` | Close the session |

## Project Structure

```text
pytinyasr/
├── tinyasr/
│   ├── __init__.py
│   └── assets/
│       ├── tinyasr.dll
│       ├── libtinyasr.so
│       └── models/
│           ├── uz.tzf
│           └── silero_vad.onnx
├── README.md
├── pyproject.toml
└── LICENSE
```

## Platform Support

| Platform | Native library |
|---|---|
| Windows | `tinyasr.dll` |
| Linux | `libtinyasr.so` |
| macOS | Rust dynamic library (`.dylib`) |

The Windows and Linux libraries are included. On macOS or other architectures, build it first (see [Native Library](#native-library)); the wrapper then finds it automatically.

## Credits

This Python implementation is based on the original Rust project:

**[dkaraush/tinyasr](https://github.com/dkaraush/tinyasr)**

The original project provides the underlying speech recognition engine. This repository adapts its native functionality for Python applications through a Python wrapper.

All credit for the original ASR engine belongs to its original author.

## License

This project is licensed under the Apache License 2.0.

It is a Python adaptation of the original [TinyASR](https://github.com/dkaraush/tinyasr) Rust project.

Original project and its authors retain their respective copyrights. Modifications made for the Python implementation are documented separately.

See the [LICENSE](LICENSE) file for details.