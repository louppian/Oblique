"""Keep generated analysis sections together, with links relative to analysis/."""
from pathlib import Path
import os
import re
from tempfile import NamedTemporaryFile, gettempdir
from filelock import FileLock

ROOT = Path(__file__).resolve().parents[1] / 'analysis'
REPORT = ROOT / 'README.md'

def section(folder, name):
    key = Path(folder).resolve().relative_to(ROOT).as_posix() + '/' + name
    return f'<!-- experiment {key} -->', '<!-- end experiment -->'

def read(folder, name):
    start, end = section(folder, name)
    return REPORT.read_text(encoding='utf-8').partition(start)[2].partition(end)[0].strip()

def write(folder, name, body, append=False):
    start, end = section(folder, name)
    prefix = Path(folder).resolve().relative_to(ROOT).as_posix()
    def link(match):
        target = match[1]
        if target.startswith(('https:', 'http:', '#')):
            return match[0]
        if ':/Oblique/code/analysis/' in target:
            target = target.split(':/Oblique/code/analysis/')[1]
            if target.startswith('NIH/'):
                target = prefix + '/' + target.split('/')[-1]
        elif prefix != '.':
            target = prefix + '/' + target
        return '](' + target + ')'
    body = re.sub(r'\]\(([^)\n]+)\)', link, body.strip())
    body = re.sub(r'^(#{1,5}) ', r'#\1 ', body, flags=re.M)
    with FileLock(str(Path(gettempdir()) / 'oblique-analysis.lock')):
        old = REPORT.read_text(encoding='utf-8')
        common = old.partition('<!-- shared -->')[2].partition('<!-- /shared -->')[0].strip()
        if common:
            body = body.replace(common, '').replace('\n\n\n\n', '\n\n')
        before, found, tail = old.partition(start)
        current, closed, after = tail.partition(end)
        if found and not closed:
            raise ValueError(start)
        if append:
            current = current.split('### Rephrasing (Fig. 10)')[0] if body.startswith('### Rephrasing (Fig. 10)') else current
            body = current.strip() + '\n\n' + body
        if not found:
            anchor = (prefix + '-' + name).replace('/', '-').strip('.-')
            before = before.rstrip() + f'\n\n<a id="{anchor}"></a>\n\n'
            after = '\n'
        new = before + start + '\n' + body + '\n' + end + after
        with NamedTemporaryFile('w', dir=REPORT.parent, encoding='utf-8', newline='\n', delete=False) as f:
            f.write(new)
        try:
            os.replace(f.name, REPORT)
        finally:
            Path(f.name).unlink(missing_ok=True)
