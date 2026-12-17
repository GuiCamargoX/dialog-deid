#!/usr/bin/env python3
"""Generate extended meaning flip audit (50 snippets from 25 sessions)."""

import json
import csv
import re
from pathlib import Path
from collections import defaultdict
import argparse

PROJECT_ROOT = Path(__file__).resolve().parents[3]


data_dir = PROJECT_ROOT / 'data'
gold_dir = data_dir / 'psychs-bench' / 'transcripts'
aws_dir = data_dir / 'transcript_aws'
whisperx_dir = data_dir / 'transcript_whisperx'


NEGATION_CUES = ['not', 'never', "don't", "didn't", "won't", "can't", "couldn't", "wouldn't", 'nothing', 'none', 'no']
TEMPORAL_CUES = ['yesterday', 'last week', 'last month', 'since', 'ago', 'before', 'recently', 'lately', 'now', 'today', 'tomorrow']
MODALITY_CUES = ['maybe', 'perhaps', 'i think', 'i guess', 'might', 'possibly', 'probably', 'sort of', 'kind of', 'could', 'would', 'should']

def find_cues(text):
    text_lower = text.lower()
    found = []
    for cue in NEGATION_CUES:
        if re.search(r'\b' + re.escape(cue) + r'\b', text_lower):
            found.append(('NEG', cue))
    for cue in TEMPORAL_CUES:
        if re.search(r'\b' + re.escape(cue) + r'\b', text_lower):
            found.append(('TEMP', cue))
    for cue in MODALITY_CUES:
        if cue in text_lower:
            found.append(('MOD', cue))
    return found

def find_matching_asr_text(asr_segs, start, end, margin=1.5):
    matching = []
    for seg in asr_segs:
        seg_start = seg.get('start', 0)
        seg_end = seg.get('end', 0)
        if seg_start <= end + margin and seg_end >= start - margin:
            matching.append(seg.get('text', ''))
    return ' '.join(matching).strip()

def load_asr_segs(asr_dir, session):
    path = asr_dir / session
    if not path.exists():
        return []
    files = list(path.glob('*.json'))
    if not files:
        return []
    with open(files[0]) as f:
        data = json.load(f)
    return data.get('segments', data) if isinstance(data, dict) else data

def check_cue_preserved(ref_text, hyp_text, cues):
    """Return list of (cue_type, cue, preserved_bool)"""
    ref_lower = ref_text.lower()
    hyp_lower = hyp_text.lower()
    results = []
    for cue_type, cue in cues:
        preserved = cue in hyp_lower if cue in ref_lower else True
        results.append((cue_type, cue, preserved))
    return results

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    for folder in (gold_dir, aws_dir, whisperx_dir):
        if not folder.is_dir():
            parser.error(f"Missing directory: {folder}")
    sessions = sorted(d.name for d in gold_dir.iterdir() if d.is_dir())
    # Collect snippets
    all_snippets = []

    for session_id in sessions:
        gold_path = gold_dir / session_id / 'gold.json'
        if not gold_path.exists():
            continue

        with open(gold_path) as f:
            gold_segs = json.load(f)

        aws_segs = load_asr_segs(aws_dir, session_id)
        whisperx_segs = load_asr_segs(whisperx_dir, session_id)

        session_snippets_risky = []
        session_snippets_control = []

        for i, seg in enumerate(gold_segs):
            text = seg.get('text', '')
            cues = find_cues(text)

            word_count = len(text.split())
            if not cues or word_count < 8 or word_count > 40:
                continue

            start = seg.get('start', 0)
            end = seg.get('end', 0)
            speaker = seg.get('speaker', '?')

            aws_text = find_matching_asr_text(aws_segs, start, end)
            whisperx_text = find_matching_asr_text(whisperx_segs, start, end)

            if len(aws_text.split()) < 5 or len(whisperx_text.split()) < 5:
                continue

            # Check preservation
            aws_pres = check_cue_preserved(text, aws_text, cues)
            wx_pres = check_cue_preserved(text, whisperx_text, cues)

            aws_drop = any(not p[2] for p in aws_pres)
            wx_drop = any(not p[2] for p in wx_pres)

            snippet = {
                'session': session_id,
                'seg_idx': i,
                'speaker': speaker,
                'start': start,
                'end': end,
                'ref_text': text,
                'aws_text': aws_text,
                'whisperx_text': whisperx_text,
                'cues': cues,
                'cue_type': cues[0][0] if cues else 'UNK',
                'aws_drop': aws_drop,
                'wx_drop': wx_drop,
                'dropped_cues_aws': [p[1] for p in aws_pres if not p[2]],
                'dropped_cues_wx': [p[1] for p in wx_pres if not p[2]],
            }

            if aws_drop or wx_drop:
                session_snippets_risky.append(snippet)
            else:
                session_snippets_control.append(snippet)

        # Pick 1 risky and 1 control per session
        if session_snippets_risky:
            all_snippets.append(('A', session_snippets_risky[0]))
        if session_snippets_control:
            control = session_snippets_control[1] if len(session_snippets_control) > 1 else session_snippets_control[0]
            all_snippets.append(('B', control))

    rows = []
    for idx, (snippet_type, s) in enumerate(all_snippets, 1):
        aws_cue_drop = 1 if s['aws_drop'] else 0
        wx_cue_drop = 1 if s['wx_drop'] else 0

        # Hard flip: only if negation is dropped
        aws_hard_flip = 1 if s['aws_drop'] and s['cue_type'] == 'NEG' and any(c in ['not', 'never', "don't", "didn't"] for c in s['dropped_cues_aws']) else 0
        wx_hard_flip = 1 if s['wx_drop'] and s['cue_type'] == 'NEG' and any(c in ['not', 'never', "don't", "didn't"] for c in s['dropped_cues_wx']) else 0

        notes = ''
        if s['dropped_cues_aws']:
            notes += f"AWS dropped: {','.join(s['dropped_cues_aws'])}; "
        if s['dropped_cues_wx']:
            notes += f"WX dropped: {','.join(s['dropped_cues_wx'])}"

        rows.append({
            'snippet_id': idx,
            'snippet_type': snippet_type,
            'session_id': s['session'],
            'speaker': s['speaker'],
            'cue_type': s['cue_type'],
            'ref_text': s['ref_text'].replace('"', '""'),
            'hyp_text_aws': s['aws_text'].replace('"', '""')[:300],
            'hyp_text_whisperx': s['whisperx_text'].replace('"', '""')[:300],
            'cue_drop_aws': aws_cue_drop,
            'cue_drop_whisperx': wx_cue_drop,
            'hard_flip_aws': aws_hard_flip,
            'hard_flip_whisperx': wx_hard_flip,
            'notes': notes.strip(),
        })

    if not rows:
        raise SystemExit("No matching cue-bearing snippets found.")

    # Write CSV
    output_path = data_dir / 'interspeech2026' / 'meaning_flip_audit_50.csv'
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=[
            'snippet_id', 'snippet_type', 'session_id', 'speaker', 'cue_type',
            'ref_text', 'hyp_text_aws', 'hyp_text_whisperx',
            'cue_drop_aws', 'cue_drop_whisperx', 'hard_flip_aws', 'hard_flip_whisperx', 'notes'
        ])
        writer.writeheader()
        writer.writerows(rows)

    print('Local review CSV saved under data/interspeech2026/.')
    print()

    # Summary statistics
    n_total = len(rows)
    n_sessions = len(set(r['session_id'] for r in rows))
    n_type_a = sum(1 for r in rows if r['snippet_type'] == 'A')
    n_type_b = sum(1 for r in rows if r['snippet_type'] == 'B')

    aws_drops = sum(r['cue_drop_aws'] for r in rows)
    wx_drops = sum(r['cue_drop_whisperx'] for r in rows)
    aws_flips = sum(r['hard_flip_aws'] for r in rows)
    wx_flips = sum(r['hard_flip_whisperx'] for r in rows)

    print('=' * 70)
    print('SUMMARY STATISTICS')
    print('=' * 70)
    print(f'Total snippets: {n_total}')
    print(f'Sessions covered: {n_sessions}/25')
    print(f'Snippet A (risky/QTP mismatch): {n_type_a}')
    print(f'Snippet B (control): {n_type_b}')
    print()
    print('Cue drops:')
    print(f'  AWS: {aws_drops}/{n_total} ({aws_drops/n_total*100:.1f}%)')
    print(f'  WhisperX: {wx_drops}/{n_total} ({wx_drops/n_total*100:.1f}%)')
    print()
    print('Hard meaning flips (negation dropped):')
    print(f'  AWS: {aws_flips}/{n_total} ({aws_flips/n_total*100:.1f}%)')
    print(f'  WhisperX: {wx_flips}/{n_total} ({wx_flips/n_total*100:.1f}%)')
    print()

    # By cue type
    for cue_type in ['NEG', 'MOD', 'TEMP']:
        type_rows = [r for r in rows if r['cue_type'] == cue_type]
        n = len(type_rows)
        if n > 0:
            aws_d = sum(r['cue_drop_aws'] for r in type_rows)
            wx_d = sum(r['cue_drop_whisperx'] for r in type_rows)
            print(f'{cue_type}: n={n}, AWS drops={aws_d}, WX drops={wx_d}')

    # QTP miss rate: drops in control snippets
    type_b_rows = [r for r in rows if r['snippet_type'] == 'B']
    b_aws_drops = sum(r['cue_drop_aws'] for r in type_b_rows)
    b_wx_drops = sum(r['cue_drop_whisperx'] for r in type_b_rows)
    print()
    print('QTP miss rate (drops in control snippets):')
    print(f'  AWS: {b_aws_drops}/{len(type_b_rows)}')
    print(f'  WhisperX: {b_wx_drops}/{len(type_b_rows)}')


if __name__ == "__main__":
    main()
