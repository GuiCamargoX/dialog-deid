"""Replace detected personal information in a made-up sentence."""
from _common import SAMPLE_TEXT
from dialog_deid.processors import PresidioExtractor
from dialog_deid.processors.pii.redactor import apply_redaction


def main():
    text = SAMPLE_TEXT
    detector = PresidioExtractor()
    entities = detector.extract(text)
    print(apply_redaction(text, entities))


if __name__ == "__main__":
    main()
