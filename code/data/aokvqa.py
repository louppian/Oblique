import json
from . import ROOT

def records(split='val'):
    return json.loads((ROOT/f'data/aokvqa/aokvqa_v1p0_{split}.json').read_text())

def paths(rows):
    files={int(p.stem):p for split in ('train','val','test') for p in (ROOT/f'data/coco/{split}2017').glob('*.jpg')}
    missing={r['image_id'] for r in rows}-files.keys()
    if missing: raise FileNotFoundError(f'COCO images missing: {len(missing)} IDs; first={min(missing):012d}; root={ROOT / "data/coco"}')
    return [files[r['image_id']] for r in rows]

def prompts(rows):
    return [r['question']+' '+c for r in rows for c in r['choices']]

def answer_bank(rows):
    return sorted({a for r in records('train')+rows for a in r['choices']+r.get('direct_answers',[])})
