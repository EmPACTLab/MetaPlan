"""Generate training data for the MVM.

Each example is a level-1 situation from the world model's training episodes:
the state z_t, the target T (the state 5 actions later) and an imperfect plan,
made by corrupting the 5 expert actions in between. For p = 1..5, the planner's
own solver revises the first p actions, and the label is the cost that remains.
Costs are measured in the level-2 space, as in planning.

Run from h_jepa/, one process per shard:
  python -m metaplan.data --env cube --model hjepa_l2 --seed 42 --split val
  python -m metaplan.data --env cube --model hjepa_l2 --seed 42 --split train \\
      --shard 0 --num_shards 4
"""

from __future__ import annotations

import argparse
import math
import os
import time
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401  (registers the HDF5 compression filters)
import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset

NUM_ACTIONS = 5  # primitive actions per level-1 step
MAX_SHIFT = 2

# File in $HJEPA_HOME, and situations per episode for 2- and 3-level models.
DATASETS = {
    'pusht': 'pusht_expert_train.h5',
    'cube': 'cube_single_expert_train.h5',
    'fourroom': 'fourroom_tp35_d1.h5',
    'ant': 'visual_antmaze_medium_explore_stitch_train.h5',
}
SITUATIONS_PER_EPISODE = {
    ('pusht', 'hjepa_l2'): 6,
    ('pusht', 'hjepa_l3'): 3,
    ('pusht', 'hwm_l2'): 3,
    ('cube', 'hjepa_l2'): 2,
    ('cube', 'hjepa_l3'): 2,
    ('cube', 'hwm_l2'): 2,
    ('fourroom', 'hjepa_l2'): 12,
    ('fourroom', 'hjepa_l3'): 12,
    ('fourroom', 'hwm_l2'): 12,
    ('ant', 'hjepa_l2'): 2,
    ('ant', 'hjepa_l3'): 4,
    ('ant', 'hwm_l2'): 2,
}
# Proprioception of the fused level-1 encoder: (column, first dimension).
PROPRIO = {'ant': (('qpos', 2), ('qvel', 0))}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

CORRUPTIONS = {
    'clean': 0.10,  # the expert actions
    'prefix': 0.15,  # noise on the first k actions
    'suffix': 0.15,  # noise on the last k actions
    'random': 0.15,  # noise on k random actions
    'all': 0.15,  # noise on every action
    'swap': 0.15,  # the actions of another situation
    'timeshift': 0.15,  # actions of the same episode, 1-2 steps earlier/later
}
NOISE_RANGE = (0.1, 1.5)  # log-uniform std of the noise


def hjepa_home() -> Path:
    return Path(os.environ['HJEPA_HOME'])


def checkpoint_dir(env: str, model: str, seed: int) -> Path:
    return hjepa_home() / 'ckpts' / env / f'{env}_{model}' / f'seed{seed}'


def data_dir(env: str, model: str, seed: int) -> Path:
    return hjepa_home() / 'mvm_data' / env / model / f'seed{seed}'


def planner_settings(env: str, model: str) -> dict:
    """Level-1 solver settings of the planner that the MVM serves."""
    configs = Path(__file__).resolve().parents[1] / 'config' / 'eval'
    cfg = OmegaConf.load(configs / f'{env}_{model[-2:]}.yaml')
    level1 = cfg.solver.solvers.level1
    return {
        'num_samples': int(level1.num_samples),
        'n_steps': int(level1.n_steps),
        'lr': float(level1.optimizer_kwargs.lr),
    }


# ------------------------------------------------------------------ situations


def split_episodes(
    n: int, val_frac: float = 0.1, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    order = np.random.default_rng(seed).permutation(n)
    n_val = int(round(val_frac * n))
    return np.sort(order[n_val:]), np.sort(order[:n_val])


class SituationDataset(Dataset):
    """One item per episode: random situations with their frames and actions."""

    def __init__(
        self, path: str | Path, env: str, episodes: np.ndarray, per_episode: int
    ):
        self.path, self.env = str(path), env
        self.episodes, self.per_episode = episodes, per_episode
        self.h5 = None

    def __len__(self) -> int:
        return len(self.episodes)

    def __getitem__(self, i: int) -> dict:
        if self.h5 is None:
            self.h5 = h5py.File(self.path, 'r', rdcc_nbytes=256 * 1024**2)
        ep = int(self.episodes[i])
        offset = int(self.h5['ep_offset'][ep])
        length = int(self.h5['ep_len'][ep])
        rng = np.random.default_rng([7, ep])
        n = min(self.per_episode, length - NUM_ACTIONS)
        starts = np.sort(rng.choice(length - NUM_ACTIONS, n, replace=False))
        shifts = []
        for t in starts:
            valid = [
                d
                for d in (-2, -1, 1, 2)
                if t + d >= 0 and t + d + NUM_ACTIONS <= length
            ]
            shifts.append(int(rng.choice(valid)))

        first = int(max(0, (starts + np.minimum(shifts, 0)).min()))
        last = int(min(length, starts.max() + NUM_ACTIONS + 1 + MAX_SHIFT))
        rows = slice(offset + first, offset + last)
        pixels, actions = self.h5['pixels'][rows], self.h5['action'][rows]
        rel = starts - first
        item = {
            'episode': np.full(n, ep),
            'frames': np.stack([pixels[rel], pixels[rel + NUM_ACTIONS]], 1),
            'actions': np.stack([actions[r : r + NUM_ACTIONS] for r in rel]),
            'shifted_actions': np.stack(
                [
                    actions[r + d : r + d + NUM_ACTIONS]
                    for r, d in zip(rel, shifts, strict=True)
                ]
            ),
        }
        if self.env in PROPRIO:
            proprio = np.concatenate(
                [self.h5[key][rows][:, k:] for key, k in PROPRIO[self.env]], 1
            ).astype(np.float32)
            item['proprio'] = np.stack(
                [proprio[rel], proprio[rel + NUM_ACTIONS]], 1
            )
        return {k: torch.from_numpy(v) for k, v in item.items()}


def collate(items: list[dict]) -> dict:
    return {k: torch.cat([item[k] for item in items]) for k in items[0]}


def corrupt(
    actions: torch.Tensor,
    shifted_actions: torch.Tensor,
    generator: torch.Generator,
) -> torch.Tensor:
    """Turn expert actions (N, n, action_dim) into imperfect plans."""
    n, n_actions, _ = actions.shape
    device = actions.device
    rand = {'device': device, 'generator': generator}
    names = list(CORRUPTIONS)
    weights = torch.tensor(list(CORRUPTIONS.values()), device=device)
    kind = torch.multinomial(weights, n, replacement=True, generator=generator)
    is_kind = {name: kind == i for i, name in enumerate(names)}

    k = torch.randint(1, n_actions + 1, (n,), **rand).unsqueeze(1)
    low, high = map(math.log, NOISE_RANGE)
    std = torch.exp(low + (high - low) * torch.rand(n, **rand))
    order = torch.rand(n, n_actions, **rand).argsort(1).argsort(1)
    step = torch.arange(n_actions, device=device).unsqueeze(0)
    noisy = torch.zeros(n, n_actions, dtype=torch.bool, device=device)
    for name, mask in (
        ('prefix', step < k),
        ('suffix', step >= n_actions - k),
        ('random', order < k),
        ('all', torch.ones_like(noisy)),
    ):
        noisy |= is_kind[name].unsqueeze(1) & mask

    noise = torch.randn(actions.shape, **rand)
    out = actions + noisy.unsqueeze(-1) * std.view(n, 1, 1) * noise
    others = actions[torch.randperm(n, **rand)]
    out = torch.where(is_kind['swap'].view(n, 1, 1), others, out)
    return torch.where(
        is_kind['timeshift'].view(n, 1, 1), shifted_actions, out
    )


# --------------------------------------------------------------------- labels


class Level1Model:
    """One-step level-1 predictions, with costs in the level-2 space."""

    # Attention kernels on CUDA fail above about 65k rows (batch x heads).
    chunk = 8192

    def __init__(self, world: torch.nn.Module):
        self.level1, self.level2 = world.get_level(1), world.get_level(2)

    def encode(self, frames, proprio=None) -> torch.Tensor:
        info = {'pixels': frames.unsqueeze(1)}
        if proprio is not None:
            info['proprio'] = proprio.unsqueeze(1)
        return self.level1.encode(info)['embed_0'][:, 0]

    def to_level2(self, z: torch.Tensor) -> torch.Tensor:
        info = {'embed_1': z.reshape(-1, 1, z.shape[-1])}
        out = self.level2.encode(info, key='embed_1')['embed_0'][:, 0]
        return out.reshape(*z.shape[:-1], -1)

    def predict(self, z: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        out = []
        for z_i, a_i in zip(
            z.split(self.chunk), actions.split(self.chunk), strict=True
        ):
            action_emb = self.level1.action_embed(a_i.unsqueeze(1))
            out.append(self.level1.predict(z_i.unsqueeze(1), action_emb)[:, -1])
        return torch.cat(out)

    def cost(self, z_end: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return ((self.to_level2(z_end) - target) ** 2).sum(-1)


def early_stop(
    curve: torch.Tensor,
    min_its: int = 30,
    patience: int = 5,
    rel_delta: float = 0.01,
) -> torch.Tensor:
    """Iterations after which ``GradientSolver`` stops on these cost curves.

    ``curve[..., k]`` is the best candidate's cost after k updates.
    """
    n_steps = curve.shape[-1] - 1
    best = torch.full_like(curve[..., 0], float('inf'))
    stalled = torch.zeros_like(best, dtype=torch.long)
    iterations = torch.full_like(stalled, n_steps)
    stopped = torch.zeros_like(best, dtype=torch.bool)
    for step in range(n_steps):
        cost = curve[..., step]
        margin = rel_delta * best.abs().clamp_min(1e-12)
        improved = ~torch.isfinite(best) | (best - cost > margin)
        best = torch.where(improved, cost, best)
        stalled = torch.where(improved, 0, stalled + 1)
        stop = ~stopped & (step + 1 >= min_its) & (stalled >= patience)
        iterations = torch.where(stop, step + 1, iterations)
        stopped |= stop
    return iterations


def revise_all(
    model: Level1Model,
    z: torch.Tensor,
    target: torch.Tensor,
    plans: torch.Tensor,
    generator: torch.Generator,
    num_samples: int,
    n_steps: int,
    lr: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Revise the first p = 1..5 actions of each plan, as the planner would.

    Batched version of ``GradientSolver`` for one action block: candidate 0
    starts from the plan, the others add unit noise to the free actions.
    Option p uses the first p/5 of the candidates; candidates are optimized
    independently, so one solve serves all options. Returns the remaining
    costs and the solver iterations, both (N, 5).
    """
    n, plan_dim = plans.shape
    p = torch.arange(1, NUM_ACTIONS + 1, device=plans.device).repeat(n)
    rows = torch.arange(n, device=plans.device)
    rows = rows.repeat_interleave(NUM_ACTIONS)
    action = torch.arange(NUM_ACTIONS, device=plans.device)
    action = action.repeat_interleave(plan_dim // NUM_ACTIONS)
    shape = (len(rows), num_samples, plan_dim)
    free = (action.unsqueeze(0) < p.unsqueeze(1)).unsqueeze(1).expand(shape)
    fixed = plans[rows].unsqueeze(1).expand(shape)
    noise = torch.randn(shape, device=plans.device, generator=generator)
    noise[:, 0] = 0.0
    candidates = torch.where(free, fixed + noise, fixed).clone()
    candidates.requires_grad_(True)
    optimizer = torch.optim.AdamW([candidates], lr=lr)

    z = z[rows].unsqueeze(1).expand(-1, num_samples, -1).flatten(0, 1)
    target = target[rows].unsqueeze(1).expand(-1, num_samples, -1)
    target = target.flatten(0, 1)
    count = (num_samples // NUM_ACTIONS) * p.unsqueeze(1)
    unused = torch.arange(num_samples, device=plans.device) >= count
    curve = []
    for step in range(n_steps + 1):
        z_end = model.predict(z, candidates.reshape(-1, plan_dim))
        costs = model.cost(z_end, target).view(-1, num_samples)
        used = costs.detach().masked_fill(unused, float('inf'))
        curve.append(used.min(1).values)
        if step == n_steps:
            break
        costs.sum().backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            candidates.copy_(torch.where(free, candidates, fixed))

    curve = torch.stack(curve, 1).view(n, NUM_ACTIONS, -1)
    curve = torch.where(torch.isfinite(curve), curve, 1e9)
    iterations = early_stop(curve)
    costs = curve.gather(2, iterations.unsqueeze(2))[:, :, 0]
    return costs, iterations


# ----------------------------------------------------------------------- main


def load_world_model(env: str, model: str, seed: int, device) -> tuple:
    """The frozen world model and its normalizer statistics."""
    root = checkpoint_dir(env, model, seed)
    world = torch.load(
        root / f'{env}_{model}_object.ckpt',
        map_location='cpu',
        weights_only=False,
    )
    world.eval().requires_grad_(False).to(device)
    saved = torch.load(root / 'normalizer.pt', weights_only=False)['stats']

    def stats(key):
        return [
            torch.as_tensor(np.asarray(saved[key][s]), dtype=torch.float32)
            .view(-1)
            .to(device)
            for s in ('mean', 'std')
        ]

    return world, stats('action'), stats('proprio') if env in PROPRIO else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--env', choices=list(DATASETS), required=True)
    parser.add_argument('--model', required=True, help='e.g. hjepa_l2')
    parser.add_argument('--seed', type=int, default=42, help='world model')
    parser.add_argument('--split', choices=('train', 'val'), required=True)
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--num_shards', type=int, default=1)
    parser.add_argument('--episodes_per_batch', type=int, default=16)
    parser.add_argument('--max_episodes', type=int, help='for quick tests')
    parser.add_argument('--num_workers', type=int, default=3)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()

    path = hjepa_home() / DATASETS[args.env]
    with h5py.File(path, 'r') as f:
        train, val = split_episodes(len(f['ep_len']))
    episodes = train if args.split == 'train' else val
    episodes = episodes[args.shard :: args.num_shards][: args.max_episodes]
    per_episode = SITUATIONS_PER_EPISODE[args.env, args.model]
    loader = DataLoader(
        SituationDataset(path, args.env, episodes, per_episode),
        batch_size=args.episodes_per_batch,
        num_workers=args.num_workers,
        collate_fn=collate,
    )
    world, action_stats, proprio_stats = load_world_model(
        args.env, args.model, args.seed, args.device
    )
    model = Level1Model(world)
    settings = planner_settings(args.env, args.model)
    pixel_mean = torch.tensor(IMAGENET_MEAN, device=args.device)
    pixel_std = torch.tensor(IMAGENET_STD, device=args.device)

    def normalize(x, stats):
        return torch.nan_to_num((x.to(args.device).float() - stats[0]) / stats[1])

    seed = 12345 + args.shard + 1000 * (args.split == 'val')
    generator = torch.Generator(args.device).manual_seed(seed)
    chunks, start = [], time.time()
    for i, batch in enumerate(loader):
        n = len(batch['episode'])
        frames = batch['frames'].to(args.device).flatten(0, 1)
        frames = frames.permute(0, 3, 1, 2).float().div(255.0)
        frames = (frames - pixel_mean.view(1, 3, 1, 1)) / pixel_std.view(
            1, 3, 1, 1
        )
        proprio = None
        if proprio_stats is not None:
            proprio = normalize(batch['proprio'].flatten(0, 1), proprio_stats)
        plans = corrupt(
            normalize(batch['actions'], action_stats),
            normalize(batch['shifted_actions'], action_stats),
            generator,
        ).flatten(1)
        with torch.no_grad():
            z, z_target = model.encode(frames, proprio).view(n, 2, -1).unbind(1)
            target = model.to_level2(z_target)
            z_end = model.predict(z, plans)
            example = {
                'episode': batch['episode'],
                'z_now': model.to_level2(z),
                'target': target,
                'z_end': model.to_level2(z_end),
                'plan': plans,
                'keep_cost': model.cost(z_end, target),
            }
        label_generator = torch.Generator(args.device)
        label_generator.manual_seed(31 * i + args.shard)
        example['costs'], example['iterations'] = revise_all(
            model, z, target, plans, label_generator, **settings
        )
        chunks.append({k: v.cpu() for k, v in example.items()})
        rate = sum(len(c['plan']) for c in chunks) / (time.time() - start)
        print(f'batch {i + 1}/{len(loader)}: {rate:.1f} situations/s', flush=True)

    out = data_dir(args.env, args.model, args.seed)
    out.mkdir(parents=True, exist_ok=True)
    name = f'{args.split}_{args.shard}of{args.num_shards}.pt'
    data = {k: torch.cat([c[k] for c in chunks]) for k in chunks[0]}
    torch.save({**data, 'settings': settings}, out / name)
    print(f'saved {len(data["plan"])} situations to {out / name}')


if __name__ == '__main__':
    main()
