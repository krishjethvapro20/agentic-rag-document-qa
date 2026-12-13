from pathlib import Path
from unittest.mock import patch

import pytest

import agentic_rag.audio_loader as al

SEGS = [
    {"start": 0.0, "end": 8.0, "text": "Hello everyone."},
    {"start": 9.0, "end": 20.0, "text": "Revenue was high."},
    {"start": 46.0, "end": 55.0, "text": "Now hiring."},
    {"start": 80.5, "end": 90.0, "text": "Final point."},
    {"start": 92.0, "end": 99.0, "text": "Thanks."},
]


def test_time_formatting():
    assert al.mmss(0) == "00:00" and al.mmss(754.9) == "12:34" and al.mmss(3725) == "1:02:05"


def test_page_number_encodes_the_start_second_and_round_trips():
    assert al.page_for_start(753.6) == 754 and al.start_for_page(754) == 753 and al.start_for_page(1) == 0


def test_segments_are_grouped_into_windows_that_start_at_their_first_segment():
    assert al.segments_to_windows(SEGS, 45) == [
        (1, "Hello everyone. Revenue was high."),
        (47, "Now hiring. Final point."),
        (93, "Thanks."),
    ]


def test_no_segments_means_no_windows():
    assert al.segments_to_windows([], 45) == []


def test_audio_citations_become_timestamps_and_other_citations_stay():
    text = "A [talk.wav, p.754] B [policy_v2.pdf, v2, p.3] C [call.MP3, v1, p.1] D [notes.txt, p.1]"
    assert al.format_audio_citations(text) == "A [talk.wav, 12:33] B [policy_v2.pdf, v2, p.3] C [call.MP3, 00:00] D [notes.txt, p.1]"


def test_missing_whisper_gives_a_clear_error(monkeypatch):
    monkeypatch.setattr(al, "_model", None)
    import builtins
    real_import = builtins.__import__

    def fake_import(name, *a, **k):
        if name == "faster_whisper":
            raise ImportError("no")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(RuntimeError, match="pip install faster-whisper"):
        al._get_model()


def test_load_document_reads_audio_through_the_transcriber(tmp_path):
    from agentic_rag.ingestion import load_document

    path = tmp_path / "talk.wav"
    path.write_bytes(b"RIFF")
    with patch.object(al, "transcribe", return_value=SEGS):
        docs = load_document(str(path))
    assert [d.metadata["page"] for d in docs] == [1, 47, 93] and docs[0].metadata["source"] == "talk.wav"
    assert docs[1].page_content == "Now hiring. Final point."


def test_silent_audio_is_rejected_with_the_normal_message(tmp_path):
    from agentic_rag.ingestion import load_document

    path = tmp_path / "quiet.mp3"
    path.write_bytes(b"x")
    with patch.object(al, "transcribe", return_value=[]):
        with pytest.raises(ValueError, match="No extractable text"):
            load_document(str(path))


def test_unsupported_types_still_say_what_is_supported(tmp_path):
    from agentic_rag.ingestion import load_document

    bad = tmp_path / "x.xyz"
    bad.write_text("hello", encoding="utf-8")
    with pytest.raises(ValueError, match="Supported formats are .pdf and .txt"):
        load_document(str(bad))


def test_verify_citations_shows_audio_citations_as_timestamps_and_still_removes_invalid_ones():
    from agentic_rag.nodes import verify_citations

    parents = [{"source": "talk.wav", "page": 754, "version": None, "text": "x"}]
    out = verify_citations("It was said [talk.wav, p.754] and also [talk.wav, p.9].", parents)
    assert "[talk.wav, 12:33]" in out and "p.9" not in out and "p.754" not in out


def test_verify_citations_leaves_pdf_citations_in_the_old_form():
    from agentic_rag.nodes import verify_citations

    parents = [{"source": "a.pdf", "page": 2, "version": None, "text": "x"}]
    assert "[a.pdf, p.2]" in verify_citations("See [a.pdf, p.2].", parents)
