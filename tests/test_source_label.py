from agentic_rag.nodes import format_source_label


def test_audio_source_shows_minutes_and_seconds():
    assert format_source_label("talk.wav", 46) == "talk.wav (00:45)"


def test_audio_source_long_recording():
    assert format_source_label("talk.wav", 754) == "talk.wav (12:33)"


def test_audio_source_with_hours():
    assert format_source_label("talk.wav", 3601) == "talk.wav (1:00:00)"


def test_audio_extension_is_case_insensitive():
    assert format_source_label("Talk.MP3", 1) == "Talk.MP3 (00:00)"


def test_document_sources_keep_the_page_number():
    assert format_source_label("report.pdf", 3) == "report.pdf (p.3)"
    assert format_source_label("policy.txt", 1) == "policy.txt (p.1)"


def test_missing_source_name_falls_back():
    assert format_source_label(None, 1) == "document (p.1)"
