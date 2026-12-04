"""render_to_file: default and explicit WAV sample formats."""
import numpy as np
import soundfile as sf

import pygmu2 as pg


def _source():
    return pg.CropPE(pg.SinePE(frequency=440.0, amplitude=0.5), 0, 4410)


def test_default_subtype_is_pcm16(tmp_path):
    pg.set_sample_rate(44100)
    path = tmp_path / "out.wav"
    pg.render_to_file(_source(), str(path))
    assert sf.info(path).subtype == "PCM_16"
    assert sf.info(path).frames == 4410


def test_pcm24_subtype(tmp_path):
    pg.set_sample_rate(44100)
    path = tmp_path / "out24.wav"
    pg.render_to_file(_source(), str(path), subtype="PCM_24")
    info = sf.info(path)
    assert info.subtype == "PCM_24"
    assert info.frames == 4410
    data, _ = sf.read(path)
    expected = 0.5 * np.sin(2 * np.pi * 440.0 * np.arange(4410) / 44100)
    # 24-bit quantization step is 2**-23 ~ 1.2e-7; allow float32 rendering error too
    assert np.max(np.abs(data.reshape(len(data), -1)[:, 0] - expected)) < 1e-5
