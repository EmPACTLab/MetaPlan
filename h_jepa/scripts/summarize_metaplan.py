"""Success and planning computation of finished evals, averaged over seeds.

python scripts/summarize_metaplan.py                      # metaplan_{original,h,e}
python scripts/summarize_metaplan.py my_output_dir ...    # other output.dir names
"""

import json
import os
import sys
from pathlib import Path
from statistics import mean, stdev

import yaml


def read_run(folder: Path) -> tuple[float, float]:
    """Success (%) and solver TFLOPs per episode of one eval."""
    metrics = yaml.safe_load((folder / 'metrics.yaml').read_text())
    solves = json.loads((folder / 'planning_compute.json').read_text())
    # flops_per_iter is None for a solve that stopped after one iteration
    flops = sum((s['flops_per_iter'] or 0) * sum(s['n_iters']) for s in solves)
    episodes = len(metrics['episode_successes'])
    return metrics['success_rate'], flops / episodes / 1e12


def main():
    names = sys.argv[1:] or [f'metaplan_{p}' for p in ('original', 'h', 'e')]
    root = Path(os.environ['HJEPA_HOME']) / 'ckpts'
    print(f'{"model":<20}{"eval":<22}{"success (%)":<16}{"TFLOPs":<10}seeds')
    for model in sorted(root.glob('*/*')):
        for name in names:
            found = sorted(model.glob(f'seed*/{name}/metrics.yaml'))
            if not found:
                continue
            success, tflops = zip(*(read_run(f.parent) for f in found))
            text = f'{mean(success):.1f}'
            if len(found) > 1:
                text += f' ± {stdev(success) / len(found) ** 0.5:.1f}'
            seeds = ' '.join(f.parts[-3].removeprefix('seed') for f in found)
            print(
                f'{model.name:<20}{name:<21} {text:<16}'
                f'{mean(tflops):<10.2f}{seeds}'
            )


if __name__ == '__main__':
    main()
