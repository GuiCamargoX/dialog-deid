"""Measure language use for each speaker in an already redacted dialogue."""
import json

from _common import DATA
from dialog_deid.core.types import Segment, Transcript
from dialog_deid.processors import StanzaFeatureExtractor


def main():
    dialogue = Transcript(segments=[
        Segment(start=0, end=2, speaker="S1", text="What do you like to read?"),
        Segment(start=2, end=5, speaker="S2", text="I like novels by [NAME]."),
    ])
    stanza = StanzaFeatureExtractor(DATA / "stanza")
    features = stanza.extract(dialogue)
    print(json.dumps(features, indent=2))


if __name__ == "__main__":
    main()
