"""Build missing MIMIC-CXR-JPG 2.1.0 shards from files/pXX/... or JPG ZIPs.

Keep metadata.zip, reports.zip and the original SHA256SUMS.txt alongside the
images. Each row stores a reversible JPEG XL transcode of the original JPEG.
"""
import csv
import gzip
import io
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import imagecodecs
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataloader.mimic_cxr import DIRECTORY

SCHEMA = pa.schema([
    ('subject_id', pa.int64()), ('study_id', pa.int64()), ('dicom_id', pa.string()),
    ('image_path', pa.string()), ('jxl', pa.binary()), ('report', pa.string()),
    ('split', pa.string()), ('metadata', pa.string()),
])


def ordered_blocks(part, paths):
    """Preserve the original archive order, including p13's three recovery writes."""
    paths = sorted(paths)
    if part != 'p13':
        yield paths
        return
    # These zero-based positions refer to the sorted 2.1.0 p13 JPEG paths.
    # Each append restarted row groups. Existing caches use this physical order.
    if sha256('\n'.join(paths).encode()).hexdigest() != 'ac49eaae5b793c031131f31017d60212d71dcf6a60dfa5a10bcde50ada8d9a63':
        raise ValueError('Unexpected MIMIC-CXR-JPG 2.1.0 p13 file list')
    last = (19590, 19618, 19647, 19679, 19690, 36104)
    yield [p for i, p in enumerate(paths) if i != 19549 and not 19702 <= i < 21134 and i not in last]
    yield [paths[19549], *paths[19702:21134]]
    yield [paths[i] for i in last]


def metadata(root, sums):
    def rows(kind):
        name = f'mimic-cxr-2.0.0-{kind}.csv.gz'
        data = archive.read('jpg/mimic-cxr-jpg-2.1.0/' + name)
        if sha256(data).hexdigest() != sums[name]:
            raise ValueError(f'SHA256 mismatch: {name}')
        with gzip.open(io.BytesIO(data), 'rt', encoding='utf8', newline='') as f:
            for row in csv.DictReader(f):
                subject = row['subject_id']
                path = f"files/p{subject[:2]}/p{subject}/s{row['study_id']}/{row['dicom_id']}.jpg"
                yield path, row

    with ZipFile(root / 'metadata.zip') as archive:
        splits = {path: row['split'] for path, row in rows('split')}
        records = {}
        for path, row in rows('metadata'):
            if path not in sums or path not in splits:
                raise ValueError(f'Inconsistent metadata: {path}')
            records[path] = (int(row['subject_id']), int(row['study_id']), row['dicom_id'],
                             splits.pop(path), json.dumps(row, separators=(',', ':')))
    if splits or len(records) != sum(p.endswith('.jpg') for p in sums):
        raise ValueError('MIMIC metadata, split and SHA256 lists disagree')
    return records


def image_reader(root, stack):
    members = {}
    for path in sorted(root.glob('*.zip')):
        if path.name in ('metadata.zip', 'reports.zip'):
            continue
        archive = stack.enter_context(ZipFile(path))
        for name in archive.namelist():
            if name.endswith('.jpg'):
                members[name.rsplit('/', 1)[-1]] = (archive, name)

    def read(path):
        item = members.get(path.rsplit('/', 1)[-1])
        if item:
            return item[0].read(item[1])
        return (root / path).read_bytes()
    return read


def write_shard(target, part, records, sums, read, reports, pool):
    def encode(path):
        jpeg = read(path)
        if sha256(jpeg).hexdigest() != sums[path]:
            raise ValueError(f'SHA256 mismatch: {path}')
        jxl = imagecodecs.jpegxl_encode_jpeg(jpeg, numthreads=1)
        if imagecodecs.jpegxl_decode_jpeg(jxl, numthreads=1) != jpeg:
            raise ValueError(f'JPEG reconstruction mismatch: {path}')
        return len(jpeg), jxl

    paths = [path for path in records if path.startswith(f'files/{part}/')]
    if not paths:
        raise ValueError(f'Empty shard: {part}')
    dictionary = ['subject_id', 'study_id', 'report', 'split'] if part <= 'p12' else True
    count = jpg_bytes = jxl_bytes = 0
    with TemporaryDirectory(dir=target.parent) as temp:
        partial = Path(temp) / target.name
        with pq.ParquetWriter(partial, SCHEMA, version='2.6', compression='zstd', use_dictionary=dictionary) as writer:
            for block in ordered_blocks(part, paths):
                for i in range(0, len(block), 64):
                    batch = block[i:i + 64]
                    rows = []
                    for path, (size, jxl) in zip(batch, pool.map(encode, batch)):
                        subject, study, uid, split, meta = records[path]
                        report = reports.read(path.rsplit('/', 1)[0] + '.txt').decode('utf8')
                        rows.append(dict(subject_id=subject, study_id=study, dicom_id=uid, image_path=path,
                                         jxl=jxl, report=report, split=split, metadata=meta))
                        jpg_bytes += size
                        jxl_bytes += len(jxl)
                    writer.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), row_group_size=64)
                    count += len(rows)
                    if count % 1024 == 0 or count == len(paths):
                        print(part, count, '/', len(paths), flush=True)
        with pq.ParquetFile(partial) as f:
            if f.metadata.num_rows != len(paths) or f.schema_arrow != SCHEMA:
                raise ValueError(f'Invalid Parquet shard: {part}')
        os.link(partial, target)  # Publish only the complete file, without replacing a concurrent build.
    stat = target.stat()
    result = dict(images=count, studies=len({records[p][1] for p in paths}), jpg_bytes=jpg_bytes,
                  jxl_bytes=jxl_bytes, parquet_bytes=stat.st_size, parquet_mtime_ns=stat.st_mtime_ns,
                  full_disk_verified=False, lossless_verified_images=count, originals_deleted=False,
                  codec=imagecodecs.jpegxl_version())
    log = target.with_name(f'{part}-jxl-result.json')
    if not log.exists():
        with log.open('x', encoding='utf8') as f:
            json.dump(result, f, indent=2)


def main(root=DIRECTORY):
    root = Path(root)
    missing = {f'p{i}': root / f'p{i}-jxl.parquet' for i in range(10, 20)
               if not (root / f'p{i}-jxl.parquet').is_file()}
    if not missing:
        print('All ten MIMIC Parquet shards already exist.')
        return
    with (root / 'SHA256SUMS.txt').open(encoding='utf8') as f:
        sums = {name: digest for digest, name in (line.strip().split(maxsplit=1) for line in f if line.strip())}
    records = metadata(root, sums)
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count() or 1
    with ExitStack() as stack, ZipFile(root / 'reports.zip') as reports, ThreadPoolExecutor(min(cpus, 16)) as pool:
        read = image_reader(root, stack)
        for part, target in missing.items():
            write_shard(target, part, records, sums, read, reports, pool)


if __name__ == '__main__':
    main()
