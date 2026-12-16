"""Readers for the datasets stored under D:/Oblique/data."""
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]

DATASETS={'NIH':'nih','coco':'coco','cifar':'cifar','aokvqa':'aokvqa','imagenet':'imagenet','mimic-cxr-jpg-2.1.0-archives':'mimic_cxr'}

def load_dataset(name):
    from importlib import import_module
    return import_module(f'.{DATASETS[name]}', __name__)
