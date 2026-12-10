"""Progress of the rerun: finished, failed, running, not started."""
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def state(d):
    log = d / 'su2.log'
    if not log.exists():
        return 'not started'
    text = log.read_text(errors='ignore')
    if 'Exit Success' in text:
        return 'finished'
    if (d / 'done.txt').exists():
        return 'failed'
    return 'running'


runs = sorted(p for p in (ROOT / 'runs').iterdir() if p.is_dir())
states = {d.name: state(d) for d in runs}
print(Counter(states.values()), 'of', len(runs))
failed = [k for k, v in states.items() if v == 'failed']
if failed:
    print('failed:', ' '.join(failed))
