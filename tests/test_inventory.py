"""Folder inventory. Standard library only."""

import struct
import wave

import pytest

from src.inventory import build_report, evenly, human_size, main, read_wav_header, scan


def write_pcm(path, rate=45000, ch=1, seconds=0.5):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(ch)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00" * int(rate * seconds) * ch)


def write_float_wav(path, rate=44100, ch=2, frames=1000):
    data = b"\x00\x00\x00\x00" * frames * ch
    fmt = struct.pack("<HHIIHH", 3, ch, rate, rate * ch * 4, ch * 4, 32)
    body = b"WAVE" + b"fmt " + struct.pack("<I", 16) + fmt + b"LIST" + struct.pack("<I", 3) \
        + b"abc\x00" + b"data" + struct.pack("<I", len(data)) + data
    path.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)


def test_pcm_wav_header(tmp_path):
    p = tmp_path / "a.wav"
    write_pcm(p, rate=45000, ch=1, seconds=0.5)
    h = read_wav_header(p)
    assert h == {"format": "PCM", "channels": 1, "sample_rate_hz": 45000, "bits": 16,
                 "duration_s": 0.5}


def test_float_wav_with_extra_chunk_and_stereo(tmp_path):
    p = tmp_path / "f.wav"
    write_float_wav(p, rate=44100, ch=2, frames=44100)
    h = read_wav_header(p)
    assert h["format"] == "IEEE float" and h["channels"] == 2 and h["bits"] == 32
    assert h["sample_rate_hz"] == 44100 and h["duration_s"] == pytest.approx(1.0)


def test_bad_files_are_reported_not_raised(tmp_path):
    (tmp_path / "x.wav").write_bytes(b"this is not a wav file at all")
    assert "error" in read_wav_header(tmp_path / "x.wav")
    (tmp_path / "e.wav").write_bytes(b"")
    assert "error" in read_wav_header(tmp_path / "e.wav")
    assert "error" in read_wav_header(tmp_path / "missing.wav")


def test_report_lists_types_folders_names_and_wav_settings(tmp_path):
    (tmp_path / "500W").mkdir()
    write_pcm(tmp_path / "500W" / "run1.wav")
    write_pcm(tmp_path / "500W" / "run2.wav", rate=20000)
    (tmp_path / "raw1.tdms").write_bytes(b"x" * 2048)
    (tmp_path / "notes.txt").write_text("power,focus\n500,0\n")
    (tmp_path / ".hidden").mkdir()
    (tmp_path / ".hidden" / "skip.wav").write_bytes(b"")
    r = build_report(tmp_path, peek=True)
    assert "files: 4" in r and ".hidden" not in r
    assert ".wav" in r and ".tdms" in r and "500W: 2 file(s)" in r
    assert "500W/run1.wav: 45000 Hz, 1 ch, 16 bit PCM, 0.5 s" in r
    assert "(45000, 1, 16, 'PCM'): 1" in r and "(20000, 1, 16, 'PCM'): 1" in r
    assert "power,focus" in r                                  # --peek shows text content
    assert "power,focus" not in build_report(tmp_path, peek=False)


def test_empty_folder_and_helpers(tmp_path):
    assert "No files found" in build_report(tmp_path)
    assert scan(tmp_path) == []
    picked = evenly(list(range(100)), 5)
    assert len(picked) == 5 and picked[0] == 0 and picked[-1] == 99 and picked == sorted(picked)
    assert evenly([1, 2], 5) == [1, 2]
    assert human_size(512) == "512 B" and human_size(2048) == "2.0 KB"


def test_cli_writes_report_and_rejects_missing_folder(tmp_path, capsys):
    write_pcm(tmp_path / "a.wav")
    out = tmp_path / "rep.txt"
    assert main([str(tmp_path), "--out", str(out)]) == 0
    assert "a.wav" in out.read_text() and "saved:" in capsys.readouterr().out
    assert main([str(tmp_path / "nope")]) == 1
