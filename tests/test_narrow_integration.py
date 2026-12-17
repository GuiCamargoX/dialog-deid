
import pytest

pytest.importorskip("presidio_analyzer", reason="presidio-analyzer not installed")

from dialog_deid.processors.pii.presidio import PresidioExtractor

def test_presidio_narrow_filtering():
    """Test that Presidio applying narrow filtering drops broad locations and Keeps specific ones."""

    # 1. Broad / Vague input
    text_broad = "I went to London yesterday."

    # Without narrow (default)
    extractor_broad = PresidioExtractor(narrow=False)
    entities_broad = extractor_broad.extract(text_broad)

    # Expect "London" (LOCATION) and "yesterday" (DATE/TIME)
    has_london = any(e.span_text == "London" for e in entities_broad)
    # Presidio might or might not catch "yesterday", but let's check London
    assert has_london, "Presidio should detect London by default"

    # With narrow
    extractor_narrow = PresidioExtractor(narrow=True)
    entities_narrow = extractor_narrow.extract(text_broad)

    # Expect "London" to be filtered out because it's in the RE_BROAD_PLACE list
    has_london_narrow = any(e.span_text == "London" for e in entities_narrow)
    assert not has_london_narrow, "Narrow schema should filter out broad location 'London'"


    # 2. Specific input
    text_specific = "I went to King's College Hospital on 12/05/2023."

    entities_specific = extractor_narrow.extract(text_specific)

    has_date = any("12/05/2023" in e.span_text for e in entities_specific)
    assert has_date, "Narrow schema should keep numeric date"
