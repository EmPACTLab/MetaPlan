"""Train the MVM on the data of ``metaplan.data`` (a few minutes on one GPU).

Run from h_jepa/:
  python -m metaplan.train --env cube --model hjepa_l2 --seed 42

Writes ``mvm.pt`` beside the world model checkpoint, where the planner looks
for it.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from metaplan.data import NUM_ACTIONS, checkpoint_dir, data_dir
from metaplan.mvm import EPS, MVM, MVMNet, log_distances, option_features


def load_split(folder: Path, split: str, device) -> tuple[dict, dict]:
    files = sorted(folder.glob(f'{split}_*of*.pt'))
    if not files:
        raise FileNotFoundError(f'No {split} data in {folder}')
    parts = [torch.load(f, weights_only=True) for f in files]
    settings = parts[0].pop('settings')
    data = {
        k: torch.cat([part[k] for part in parts]).to(device) for k in parts[0]
    }
    data['distances'] = log_distances(
        data['z_now'], data['target'], data['z_end'], data['keep_cost']
    )
    keep = (data['keep_cost'] + EPS).log().unsqueeze(1)
    data['log_ratio'] = (data['costs'] + EPS).log() - keep
    return data, settings


def predict(net: MVMNet, data: dict, rows, option, options) -> torch.Tensor:
    keys = ('z_now', 'target', 'z_end', 'plan', 'distances')
    return net(*(data[k][rows] for k in keys), options[option])


@torch.no_grad()
def r2_score(net: MVMNet, data: dict, options, batch: int = 8192) -> float:
    net.eval()
    truth = data['log_ratio'].flatten()
    index = torch.arange(len(truth), device=truth.device).split(batch)
    n = options.shape[0]
    pred = [predict(net, data, i // n, i % n, options) for i in index]
    error = ((torch.cat(pred) - truth) ** 2).mean()
    return float(1 - error / truth.var(unbiased=False))


def fit(net: MVMNet, train: dict, dev: dict, options, args) -> MVMNet:
    """Huber regression of log(U_p / U_0); keeps the best epoch on ``dev``."""
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    truth = train['log_ratio'].flatten()
    n = options.shape[0]
    steps = max(1, len(truth) // args.batch_size)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, args.lr, total_steps=steps * args.epochs, pct_start=0.05
    )
    best, best_state = -float('inf'), None
    for epoch in range(args.epochs):
        net.train()
        order = torch.randperm(len(truth), device=truth.device)
        for step in range(steps):
            i = order[step * args.batch_size : (step + 1) * args.batch_size]
            pred = predict(net, train, i // n, i % n, options)
            loss = F.huber_loss(pred, truth[i])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
        score = r2_score(net, dev, options)
        print(f'epoch {epoch + 1}/{args.epochs}: dev R2 {score:.4f}', flush=True)
        if score > best or best_state is None:
            best = score
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    return net


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--env', required=True)
    parser.add_argument('--model', required=True, help='e.g. hjepa_l2')
    parser.add_argument('--seed', type=int, default=42, help='world model')
    parser.add_argument('--train_seed', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=4096)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--weight_decay', type=float, default=0.01)
    parser.add_argument('--output', type=Path, help='default: beside the ckpt')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()

    folder = data_dir(args.env, args.model, args.seed)
    data, settings = load_split(folder, 'train', args.device)
    val, _ = load_split(folder, 'val', args.device)
    is_dev = data['episode'] % 20 == 0  # used to select the epoch
    train = {k: v[~is_dev] for k, v in data.items()}
    dev = {k: v[is_dev] for k, v in data.items()}

    candidates_per_action = settings['num_samples'] // NUM_ACTIONS
    iterations = train['iterations'].float().mean(0)
    config = {
        'env': args.env,
        'world_model': args.model,
        'world_model_seed': args.seed,
        'latent_dim': train['z_now'].shape[1],
        'num_actions': NUM_ACTIONS,
        'action_dim': train['plan'].shape[1] // NUM_ACTIONS,
        'cost_ref': float(train['keep_cost'].median()),
        'candidates_per_action': candidates_per_action,
        'iterations': iterations.tolist(),
        'effort_ref': float(
            iterations[-1] * candidates_per_action * NUM_ACTIONS * NUM_ACTIONS
        ),
    }
    torch.manual_seed(args.train_seed)
    net = MVMNet(
        config['latent_dim'], config['num_actions'], config['action_dim']
    ).to(args.device)
    options = option_features(NUM_ACTIONS, args.device)
    net = fit(net, train, dev, options, args)
    print(f'validation R2 {r2_score(net, val, options):.4f}')

    output = args.output or (
        checkpoint_dir(args.env, args.model, args.seed) / 'mvm.pt'
    )
    MVM(config, net.state_dict(), args.device).save(output)
    print(f'saved {output}')


if __name__ == '__main__':
    main()
