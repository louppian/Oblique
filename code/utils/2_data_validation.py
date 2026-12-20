"""Check the original JPEG and PNG bytes in MIMIC Train/Test and NIH Test."""
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from hashlib import sha256
from itertools import groupby
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataloader import mimic_cxr, nih
from main.experiments.dataset import MIMIC

MIMIC_COUNTS = {'mimic_train': (237972, 442664), 'mimic_test': (3403, 7459)}
JPG_DIR = 'jpg/mimic-cxr-jpg-2.1.0/'


def _checksums(path):
    result = {}
    with path.open(encoding='utf-8-sig') as f:
        for line in f:
            digest, name = line.rstrip().split(maxsplit=1)
            if name in result or len(digest) != 64 or len(bytes.fromhex(digest)) != 32:
                raise ValueError(f'Invalid SHA256 record in {path}: {name}')
            result[name] = digest.lower()
    return result


@lru_cache(maxsize=1)
def _frontal():
    keys = ['dicom_id', 'subject_id', 'study_id']
    with ZipFile(mimic_cxr.DIRECTORY / 'metadata.zip') as z:
        with z.open(JPG_DIR + 'mimic-cxr-2.0.0-metadata.csv.gz') as f:
            views = pd.read_csv(f, compression='gzip', usecols=keys + ['ViewPosition'])
    split = mimic_cxr.official_split()
    table = split.merge(views, on=keys, validate='1:1')
    if len(table) != len(split) or len(table) != len(views):
        raise ValueError('MIMIC metadata and split disagree')
    table = table[table.ViewPosition.isin(['AP', 'PA'])].set_index('dicom_id', verify_integrity=True)
    if set(table.subject_id[table.split == 'train']).intersection(table.subject_id[table.split == 'test']):
        raise ValueError('MIMIC Train/Test patient overlap')
    return table


def cohort(dataset, index=None):
    """Return IDs, ordered image sources, binary labels and patient IDs for step 4."""
    if dataset == 'nih_test':
        ids = nih.ids()
        selected = set(ids)
        if len(ids) != 25596 or len(selected) != len(ids) or selected.intersection(nih.ids('train_val')):
            raise ValueError('Invalid NIH Test split')
        files = {}
        for p in (nih.ROOT / 'data/NIH').glob('images_*/images/*.png'):
            if p.name in selected:
                if p.name in files:
                    raise ValueError(f'Duplicate NIH image: {p.name}')
                files[p.name] = p
        patients = nih.metadata().loc[ids, 'Patient ID'].to_numpy(dtype=np.int64)
        np.testing.assert_array_equal(patients, [int(name.split('_')[0]) for name in ids])
        return ids, [files[i] for i in ids], nih.labels(ids), patients

    if dataset not in MIMIC_COUNTS:
        raise ValueError(dataset)
    split = dataset.split('_')[1]
    records = (mimic_cxr.index() if index is None else index)[split]
    ids = np.array(list(records))
    table = _frontal()
    expected = table[table.split == split]
    if len(ids) != len(expected) or len(ids) != MIMIC_COUNTS[dataset][0]:
        raise ValueError(f'Invalid AP/PA count for {dataset}')
    ordered = expected.loc[ids]
    rows, studies = zip(*records.values())
    np.testing.assert_array_equal(ordered.study_id.to_numpy(), studies)
    labels = mimic_cxr.labels()[MIMIC + ['No Finding']].reindex(studies, fill_value=False).to_numpy()
    if labels.sum() != MIMIC_COUNTS[dataset][1]:
        raise ValueError(f'Invalid label count for {dataset}')
    return ids, list(rows), labels, ordered.subject_id.to_numpy(dtype=np.int64)


def validate_mimic():
    """Restore JPEG bytes in memory and verify both splits in a single JXL pass."""
    import imagecodecs
    import pyarrow.parquet as pq

    root = mimic_cxr.DIRECTORY
    hashes = _checksums(root / 'SHA256SUMS.txt')
    with ZipFile(root / 'metadata.zip') as z:
        for kind in ('split', 'metadata', 'chexpert'):
            name = f'mimic-cxr-2.0.0-{kind}.csv.gz'
            if sha256(z.read(JPG_DIR + name)).hexdigest() != hashes[name]:
                raise ValueError(f'SHA256 mismatch: {name}')

    index = mimic_cxr.index()
    work = []
    manifests = {name: [] for name in MIMIC_COUNTS}
    for name in manifests:
        split = name.split('_')[1]
        ids, rows, _, patients = cohort(name, index)
        work.extend((row, name, int(pid), index[split][uid][1]) for row, uid, pid in zip(rows, ids, patients))
    work.sort(key=lambda item: item[0])

    def check(item):
        row, dataset, patient, study = item
        i = row.row
        path = f'files/p{str(patient)[:2]}/p{patient}/s{study}/{row.dicom_id}.jpg'
        if (batch['image_path'][i].as_py() != path or batch['dicom_id'][i].as_py() != row.dicom_id
                or batch['subject_id'][i].as_py() != patient or batch['study_id'][i].as_py() != study):
            raise ValueError(f'Parquet ID mismatch: {path}')
        jpg = imagecodecs.jpegxl_decode_jpeg(batch['jxl'][i].as_py(), numthreads=1)
        digest = sha256(jpg).hexdigest()
        if hashes[path] != digest:
            raise ValueError(f'SHA256 mismatch: {path}')
        return dataset, f'{digest}  {path}\n'

    columns = ['image_path', 'dicom_id', 'subject_id', 'study_id', 'jxl']
    with ThreadPoolExecutor(4) as pool, tqdm(total=len(work), desc='MIMIC JPEG') as progress:
        for path, part in groupby(work, key=lambda item: item[0].path):
            with pq.ParquetFile(path) as file:
                for group, items in groupby(part, key=lambda item: item[0].group):
                    batch = file.read_row_group(group, columns=columns)
                    for name, line in pool.map(check, items):
                        manifests[name].append(line)
                        progress.update()

    for name, lines in manifests.items():
        path = root / f'SHA256SUMS_{name}.txt'
        text = ''.join(lines)
        if path.exists():
            if path.read_text(encoding='ascii') != text:
                raise ValueError(f'Checksum or row order mismatch: {path}')
        else:
            tmp = path.with_suffix('.partial')
            tmp.write_bytes(text.encode('ascii'))
            tmp.replace(path)
        print(name, len(lines), 'verified', path)


def validate_nih():
    root = nih.ROOT / 'data/NIH'
    hashes = _checksums(root / 'SHA256SUMS.txt')
    _, paths, _, _ = cohort('nih_test')
    if len(hashes) != len(paths):
        raise ValueError('NIH checksum list does not match Test split')

    def check(path):
        name = path.relative_to(root).as_posix()
        if sha256(path.read_bytes()).hexdigest() != hashes[name]:
            raise ValueError(f'SHA256 mismatch: {name}')

    with ThreadPoolExecutor(4) as pool:
        for _ in tqdm(pool.map(check, paths), total=len(paths), desc='NIH PNG'):
            pass
    print('nih_test', len(paths), 'verified', root / 'SHA256SUMS.txt')


if __name__ == '__main__':
    validate_mimic()
    validate_nih()
