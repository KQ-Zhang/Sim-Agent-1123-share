"""Audit official Twitter15 reproduction inputs without fabricating missing data."""
import csv
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
UP = ROOT / 'upstream'
DATA = UP / 'data/twitter_dataset'


def main():
    rows = list(csv.DictReader((DATA / 'all_topics.csv').open(encoding='utf-8')))
    manifest = []
    for row in rows:
        if row['source'] != 'twitter15':
            continue
        topic = row['topic_name']
        paths = [DATA / 'anonymous_topic_200_1h' / f'{topic}.csv']
        paths += [DATA / 'real_world_prop_data' / f'real_data_{m}' / f'{topic}.pkl'
                  for m in ('scale', 'depth', 'max_breadth')]
        manifest.append({**row, 'files': [
            {'path': str(p.relative_to(UP)), 'exists': p.is_file(),
             'sha256': hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None}
            for p in paths], 'ready': all(p.is_file() for p in paths)})
    result = {'upstream_commit': subprocess.check_output(
        ['git', '-C', str(UP), 'rev-parse', 'HEAD'], text=True).strip(),
        'all_cases': len(rows), 'twitter15_cases': len(manifest),
        'ready_cases': sum(r['ready'] for r in manifest),
        'status': 'inputs_incomplete', 'simulation_executed': False,
        'cases': manifest}
    (ROOT / 'twitter15-input-audit.json').write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    with (ROOT / 'twitter15-cases.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({k: r[k] for k in rows[0]} for r in manifest)
    print(json.dumps({k: v for k, v in result.items() if k != 'cases'}))


if __name__ == '__main__':
    main()
