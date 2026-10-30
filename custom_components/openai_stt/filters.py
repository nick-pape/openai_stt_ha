"""Drop transcripts that are Whisper hallucinations rather than speech."""

from __future__ import annotations

# Whole-clip transcripts Whisper produces from silence, breath or noise.
# Matched against the entire transcript only (lowercased, quotes and
# surrounding whitespace stripped), so these words inside a real sentence are
# untouched.
HALLUCINATIONS = frozenset(
    {
        # Video-caption boilerplate
        "you",
        "thank you.",
        "thank you",
        "thanks for watching!",
        "thanks for watching.",
        "thank you for watching.",
        "thank you for watching!",
        "bye.",
        "please subscribe!",
        "subtitles by the amara.org community",
        # Markers and punctuation
        ".",
        "...",
        "[blank_audio]",
        "[music]",
        "(music)",
        # Sentence openers invented from breath
        "so,",
        "so",
        "i'm",
        "i'm going to",
        "i think",
        "s.",
        "the",
        "okay.",
        "yeah.",
        # Fillers
        "um",
        "uh",
        "hmm",
        "mm",
        "mm-hmm",
    }
)


def is_hallucination(text: str) -> bool:
    """Return True if the whole transcript is a known hallucination."""
    normalized = text.strip().strip("\"'“”‘’").strip().lower()
    return normalized in HALLUCINATIONS
