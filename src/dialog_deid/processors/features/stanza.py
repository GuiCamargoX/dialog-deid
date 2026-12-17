"""Per-speaker lexical and syntactic features from redacted English transcripts."""
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import get_args

from dialog_deid.core.processor import BaseProcessor, ProcessorRegistry
from dialog_deid.core.types import PIICategory, Transcript


PACKAGES = {
    "tokenize": "combined",
    "mwt": "combined",
    "pos": "combined_nocharlm",
    "lemma": "combined_nocharlm",
    "depparse": "combined_nocharlm",
}
PLACEHOLDER = re.compile(r"\[(?:" + "|".join(get_args(PIICategory)) + r")\]")


@ProcessorRegistry.register("stanza")
class StanzaFeatureExtractor(BaseProcessor[dict]):
    def __init__(self, model_dir: Path):
        import stanza

        self.nlp = stanza.Pipeline(
            lang="en", dir=str(model_dir), processors=PACKAGES.copy(), package=None,
            download_method=None, use_gpu=False, verbose=False,
        )

    def process(self, input_path: Path) -> dict:
        return self.extract(Transcript.from_json_file(input_path))

    def extract(self, transcript: Transcript) -> dict:
        """Parse segments separately so dependencies never cross speaker boundaries."""
        speakers = defaultdict(list)
        for segment in transcript.segments:
            texts = speakers[segment.speaker or "UNKNOWN"]
            text = PLACEHOLDER.sub(" ", segment.text).strip()
            if text:
                texts.append(text)
        return {speaker: self._summarize(texts) for speaker, texts in speakers.items()}

    def _summarize(self, texts: list[str]) -> dict:
        lemmas = set()
        pos = Counter()
        distances = []
        documents = self.nlp.bulk_process(texts) if texts else ()
        for doc in documents:
            for sentence in doc.sentences:
                for word in sentence.words:
                    if word.upos in {"PUNCT", "SYM"}:
                        continue
                    pos[word.upos] += 1
                    lemmas.add((word.lemma or word.text).casefold())
                    if word.head:
                        distances.append(abs(word.id - word.head))
        return {
            "word_count": pos.total(),
            "unique_lemmas": len(lemmas),
            "pos_counts": dict(pos),
            "mean_dependency_distance": sum(distances) / len(distances) if distances else None,
        }
