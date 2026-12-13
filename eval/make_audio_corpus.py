"""Builds the invented audio corpus (text to speech, so the true time of every sentence is known).

Run: python eval/make_audio_corpus.py
Needs gTTS (online text to speech) and av (installed with faster-whisper). Writes eval/corpus_audio/*.wav
(not committed), eval/corpus_audio_manifest.json and eval/golden_audio.json.
"""
import io
import json
import sys
import time
import wave
from pathlib import Path

RATE = 16000
GAP_SECONDS = 0.8

SCRIPTS = {
    "town_hall_recording.wav": [
        "Good morning everyone and welcome to the Northwind Logistics quarterly town hall.",
        "I will start with the numbers, then move to hiring, and finish with the office move.",
        "Revenue for the quarter came in at forty two million dollars, which is up eleven percent on last year.",
        "The Rotterdam warehouse handled three hundred and eighty thousand parcels in March alone.",
        "Our on time delivery rate reached ninety six point two percent, the best result we have ever recorded.",
        "Customer complaints fell from four hundred and ten to two hundred and ninety.",
        "Now to hiring. We plan to recruit twenty seven new drivers before the end of September.",
        "The new driver academy in Lisbon will be led by Marta Quintero.",
        "Each trainee will receive eight weeks of paid training before their first route.",
        "Finally, the office move. The headquarters will relocate to Harbour Street on the fourteenth of November.",
        "Parking at the new building will be limited to one hundred and twenty spaces.",
        "Employees who cycle will get a free locker and shower access on the second floor.",
        "Questions can be sent to the communications team by Friday.",
        "Thank you all, and have a great rest of the week.",
    ],
    "vendor_call.wav": [
        "This is the monthly call between Northwind and Calloway Packaging.",
        "On the agenda are pricing, delivery schedules, and the recycled cardboard trial.",
        "Calloway will raise the price of a standard carton from one dollar eighty to two dollars ten starting in January.",
        "Large cartons stay at three dollars fifty until at least June.",
        "Deliveries will arrive every Tuesday and Thursday before nine in the morning.",
        "The minimum order is five hundred cartons per delivery.",
        "For the recycled cardboard trial, Calloway will supply two thousand cartons free of charge.",
        "The trial runs for six weeks, beginning on the third of February.",
        "The contact for the trial is Henrik Aalto, extension four one seven.",
        "If cartons arrive damaged, Northwind must report it within forty eight hours.",
        "Calloway promises a replacement within three working days.",
        "The next call is scheduled for the first Monday of March.",
        "Thank you, talk to you then.",
    ],
    "onboarding_session.wav": [
        "Welcome to the information technology onboarding session for new starters.",
        "Your laptop will be a thirteen inch model with sixteen gigabytes of memory.",
        "You must change your temporary password within twenty four hours of first login.",
        "New passwords need at least fourteen characters and cannot reuse your last five passwords.",
        "Two factor authentication is mandatory and is set up through the Authenticator app.",
        "If you lose your laptop, call the security desk on extension nine nine nine immediately.",
        "The help desk is open from eight in the morning to six in the evening on weekdays.",
        "For urgent issues outside those hours, use the on call number printed on your badge.",
        "Software requests go through the portal and are approved by your manager within two days.",
        "Personal USB drives are not allowed on company laptops.",
        "Visitors can use the guest wifi called Northwind Guest, which resets every day at midnight.",
        "Your account will be reviewed after ninety days, and unused licences will be removed.",
        "That is all for today. Please sign the equipment form before you leave.",
    ],
}

# (file, 1-based sentence number, question, facts) - every fact is a list of accepted spellings
QUESTIONS = [
    ("town_hall_recording.wav", 4, "How many parcels did the Rotterdam warehouse handle in March?", [["380000", "380 thousand", "three hundred and eighty thousand", "three hundred eighty thousand"]]),
    ("town_hall_recording.wav", 5, "What was the on time delivery rate this quarter?", [["96.2", "ninety six point two"]]),
    ("town_hall_recording.wav", 8, "Who will lead the driver academy in Lisbon?", [["Marta Quintero"]]),
    ("town_hall_recording.wav", 10, "On what date will the headquarters move to Harbour Street?", [["14", "fourteenth"]]),
    ("town_hall_recording.wav", 11, "How many parking spaces will the new building have?", [["120", "one hundred and twenty", "one hundred twenty"]]),
    ("vendor_call.wav", 3, "What will the price of a standard carton be from January?", [["2.10", "two dollars ten", "2 dollars 10"]]),
    ("vendor_call.wav", 5, "On which days will Calloway deliver?", [["Tuesday"], ["Thursday"]]),
    ("vendor_call.wav", 9, "Who is the contact person for the recycled cardboard trial?", [["Henrik Aalto"]]),
    ("vendor_call.wav", 10, "Within how many hours must damaged cartons be reported?", [["48", "forty eight"]]),
    ("onboarding_session.wav", 4, "How many characters must a new password have at least?", [["14", "fourteen"]]),
    ("onboarding_session.wav", 6, "Which extension should I call if I lose my laptop?", [["999", "nine nine nine"]]),
    ("onboarding_session.wav", 11, "What is the name of the guest wifi network?", [["Northwind Guest"]]),
]


def build_timeline(sentences, synth, rate=RATE, gap_seconds=GAP_SECONDS):
    """Returns (samples, starts). synth(text) -> list/array of int16 samples at `rate`."""
    import numpy as np

    gap = np.zeros(int(rate * gap_seconds), dtype=np.int16)
    parts, starts, cursor = [], [], 0
    for text in sentences:
        clip = np.asarray(synth(text), dtype=np.int16)
        starts.append(round(cursor / rate, 2))
        parts.extend([clip, gap])
        cursor += len(clip) + len(gap)
    return np.concatenate(parts), starts


def decode_to_pcm16(data: bytes, rate=RATE):
    import av
    import numpy as np

    container = av.open(io.BytesIO(data))
    resampler = av.AudioResampler(format="s16", layout="mono", rate=rate)
    chunks = []
    for frame in container.decode(audio=0):
        out = resampler.resample(frame)
        if out is None:
            continue
        for piece in (out if isinstance(out, list) else [out]):
            chunks.append(piece.to_ndarray().reshape(-1))
    flushed = resampler.resample(None)
    if flushed is not None:
        for piece in (flushed if isinstance(flushed, list) else [flushed]):
            chunks.append(piece.to_ndarray().reshape(-1))
    container.close()
    return np.concatenate(chunks).astype(np.int16)


def gtts_synth(text: str):
    from gtts import gTTS

    last = None
    for attempt in range(4):
        try:
            buf = io.BytesIO()
            gTTS(text, lang="en").write_to_fp(buf)
            return decode_to_pcm16(buf.getvalue())
        except Exception as exc:  # network hiccup or rate limit
            last = exc
            time.sleep(2 + attempt * 2)
    raise RuntimeError(f"text to speech failed for: {text[:50]!r}: {last}")


def write_wav(path, samples, rate=RATE):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(samples.tobytes())


def build_golden(manifest):
    items = []
    for n, (file, sentence_no, question, facts) in enumerate(QUESTIONS, start=1):
        sentence = manifest["files"][file]["sentences"][sentence_no - 1]
        items.append({"id": f"a-{n:03d}", "file": file, "sentence": sentence_no, "question": question,
                      "facts": facts, "truth_start": sentence["start"], "truth_text": sentence["text"], "verified": False})
    return items


def main():
    root = Path(__file__).resolve().parent
    out = root / "corpus_audio"
    out.mkdir(exist_ok=True)
    manifest = {"rate": RATE, "gap_seconds": GAP_SECONDS, "files": {}}
    for name, sentences in SCRIPTS.items():
        samples, starts = build_timeline(sentences, gtts_synth)
        write_wav(out / name, samples)
        manifest["files"][name] = {
            "duration": round(len(samples) / RATE, 1),
            "sentences": [{"n": i + 1, "start": s, "text": t} for i, (s, t) in enumerate(zip(starts, sentences))],
        }
        print(f"wrote {name}: {manifest['files'][name]['duration']} s, {len(sentences)} sentences", flush=True)
    (root / "corpus_audio_manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    (root / "golden_audio.json").write_text(json.dumps(build_golden(manifest), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("manifest and 12 audio questions written")


if __name__ == "__main__":
    sys.exit(main())
