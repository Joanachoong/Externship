"""Refresh the Glassdoor-only website report and pie charts from the revised CSV.

Usage from the repository root:
    .venv-theme/bin/python web/scripts/export_analysis.py
    .venv-theme/bin/python web/scripts/export_analysis.py --update-readme
"""

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.cache/matplotlib'))
os.environ.setdefault('MPLBACKEND', 'Agg')

from text_engine.result_report import (
    RESULTS_FILENAME, build_glassdoor_report, create_glassdoor_pies,
    render_glassdoor_readme,
)


def export(*, update_readme=False):
    report = build_glassdoor_report(
        ROOT / 'data/processed' / RESULTS_FILENAME,
        raw_path=ROOT / 'data/raw/glass_reviews.csv',
    )
    charts = create_glassdoor_pies(report, ROOT / 'web/assets/glassdoor')
    import matplotlib.pyplot as plt
    for figure, _, _ in charts:
        plt.close(figure)
    destination = ROOT / 'web/data/analysis.json'
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    if update_readme:
        (ROOT / 'README.md').write_text(render_glassdoor_readme(report))
    print('Source:', report['meta']['sourceCsv'])
    print('Scope:', report['meta']['chartScope'])
    for field in report['fields']:
        print(f"{field['title']}: {field['available']} nonblank fields, "
              f"{field['themeAssignments']} theme assignments, "
              f"{field['coverage']['percent']:.1f}% theme coverage")
    print('Saved aggregate JSON and eight pie charts (PNG + SVG).')
    if update_readme:
        print('Replaced the main README with the current Glassdoor results.')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--update-readme', action='store_true',
                        help='Replace the main README with results from this exact CSV.')
    export(update_readme=parser.parse_args().update_readme)
