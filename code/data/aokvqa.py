import json
from . import ROOT

def records(split='val'):
    return json.loads((ROOT/f'data/aokvqa/aokvqa_v1p0_{split}.json').read_text())

def prompts(rows):
    return [r['question']+' '+c for r in rows for c in r['choices']]

def answer_bank(rows):
    return sorted({a for r in records('train')+rows for a in r['choices']+r['direct_answers']})
