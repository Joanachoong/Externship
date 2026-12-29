"""Run the Glassdoor comparison and save local tables without rerunning old cells."""
import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for name, suffix in [('HF_HOME', 'huggingface'), ('NUMBA_CACHE_DIR', 'numba'),
                     ('MPLCONFIGDIR', 'matplotlib')]:
    os.environ.setdefault(name, str(ROOT / '.cache' / suffix))
sys.path.insert(0, str(ROOT / 'src'))

import pandas as pd
from text_engine.comparison_cache import cached_compare_theme_models, save_theme_comparison

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recompute', action='store_true',
                        help='Explicitly run models and replace saved comparison results.')
    args = parser.parse_args()
    data = pd.read_csv(ROOT / 'data/raw/glass_reviews.csv')
    data.rename(columns={data.columns[0]: 'review_id'}, inplace=True)
    destination = ROOT / '.cache/theme_comparison'
    result = cached_compare_theme_models(data, cache_dir=destination, recompute=args.recompute)
    save_theme_comparison(result, destination)
    print(result['metadata'])
    print(result['coverage'].to_string(index=False))
    print('Mean Jaccard on nonempty label unions:', result['agreement'].jaccard.mean())
    print('Saved outputs:', destination)
