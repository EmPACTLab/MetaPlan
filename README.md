<h1 align="center">
  Worth a Second Thought?<br>
  Metacognitive Planning with Hierarchical Latent World Models
</h1>

<p align="center">
  Pham Tien Du, Zinan Liu, Addison Lin Wang<br>
  EmPACT Lab, Nanyang Technological University
</p>

<p align="center">
  Paper (coming soon) |
  Project page (coming soon) |
  <a href="#data-and-checkpoints">Data and checkpoints</a>
</p>

<p align="center">
  <img src="assets/metaplan_teaser.png" alt="MetaPlan keeps plans that are on track and decides how much to revise when they are not" width="100%">
</p>

Hierarchical planners re-solve their plans at fixed intervals, whether or not the current plan is still on track.
**MetaPlan** decides during execution *when* to revise a hierarchical plan and *how much* of it to revise:

- **Plan Progress Acceptability (PPA)** monitors whether the committed plan still delivers the progress it promised.
- The **Metacognitive Value Model (MVM)** predicts the benefit of each candidate revision, from a small repair to a full replan, before computing it.

MVM is trained only on revisions imagined by the world model: no extra environment interaction, no reward and no change to the world model.
MetaPlan plugs into the planners of [H-JEPA](https://github.com/kevinghst/H-JEPA) and HWM and comes in two variants:

- **MetaPlan-H** revises the low-level plan and keeps the original high-level schedule.
- **MetaPlan-E** skips high-level replans that are not needed.

## Progress

- [X] Planning code and configs for the main table
- [X] MVM data generation and training code
- [X] Trained MVMs
- [ ] Paper and project page

## Installation

```bash
git clone https://github.com/EmPACTLab/MetaPlan.git && cd MetaPlan
conda create -n metaplan python=3.11.13 && conda activate metaplan
pip install -e ".[train,env]" --extra-index-url https://download.pytorch.org/whl/cu128
export HJEPA_HOME=/path/to/data   # datasets and checkpoints live here
```

Use a separate environment from H-JEPA: both repositories install a package called `stable_worldmodel`, and MetaPlan needs its own version.

## Data and checkpoints

Run these commands from `h_jepa/`.

**1. Evaluation tasks** (50 fixed tasks per environment) and **world models**, both released by H-JEPA:

```bash
hf download jepa-world-models/h-jepa --repo-type dataset --local-dir assets --include "eval_trajs/*"
hf download jepa-world-models/h-jepa --local-dir $HJEPA_HOME/ckpts \
  --include "*/*_hjepa_l2/*" --include "*/*_hjepa_l3/*" --include "*/*_hwm_l2/*" --exclude "droid/*"
```

**2. Trained MVMs** (143 MB, one per world model), from this repository's [releases](https://github.com/EmPACTLab/MetaPlan/releases):

```bash
wget https://github.com/EmPACTLab/MetaPlan/releases/download/v1.0/metaplan_mvm.tar
tar -xf metaplan_mvm.tar -C $HJEPA_HOME/ckpts
```

You can also [train them yourself](#training-mvm).
Each MVM is a file `mvm.pt` beside its world model:

```
$HJEPA_HOME/ckpts/<env>/<env>_<model>/seed<seed>/
├── <env>_<model>_object.ckpt
├── normalizer.pt
└── mvm.pt
```

Evaluation needs nothing else. The training datasets are only needed to [train MVMs](#training-mvm).

## Evaluation

Evaluate one planner on one world model, from `h_jepa/`:

```bash
python eval.py --config-name metaplan/pusht_hjepa_l2_h seed=42 output.dir=metaplan_h \
  policy="$HJEPA_HOME/ckpts/pusht/pusht_hjepa_l2/seed42/pusht_hjepa_l2_object.ckpt"
```

Configs are named `metaplan/<env>_<model>_<planner>`:

|               | Options                                              |
| ------------- | ---------------------------------------------------- |
| `<env>`     | `pusht`, `cube`, `fourroom`, `ant`           |
| `<model>`   | `hjepa_l2`, `hjepa_l3`, `hwm_l2`               |
| `<planner>` | `original`, `h` (MetaPlan-H), `e` (MetaPlan-E) |

Each eval writes to `<output.dir>/` beside the checkpoint: `metrics.yaml` (success), `planning_compute.json` (solver computation) and `metaplan_records.json` (every plan check and revision).

## Training MVM

MVM learns from situations sampled in the world model's own training data. You need the [world model](#data-and-checkpoints) and the training dataset of its environment:

| `<env>`    | Training dataset in `$HJEPA_HOME`               | Download | Released by |
| ---------- | ----------------------------------------------- | -------- | ----------- |
| `pusht`    | `pusht_expert_train.h5`                         | 13 GB    | LeWM        |
| `cube`     | `cube_single_expert_train.h5`                   | 46 GB    | LeWM        |
| `fourroom` | `fourroom_tp35_d1.h5`                           | 4 GB     | H-JEPA      |
| `ant`      | `visual_antmaze_medium_explore_stitch_train.h5` | 22 GB    | H-JEPA      |

Download only the environments you need, from the repository root. Push-T and Cube are compressed: they need `zstd` and more disk space than the download.

```bash
# Push-T
hf download quentinll/lewm-pusht pusht_expert_train.h5.zst --repo-type dataset --local-dir $HJEPA_HOME
unzstd $HJEPA_HOME/pusht_expert_train.h5.zst

# Cube; the split keeps the validation episodes out of the training file
hf download quentinll/lewm-cube cube_single_expert.tar.zst --repo-type dataset --local-dir $HJEPA_HOME
tar -I unzstd -xf $HJEPA_HOME/cube_single_expert.tar.zst -C $HJEPA_HOME
python scripts/data/split_cube.py

# FourRoom
hf download jepa-world-models/h-jepa fourroom_tp35_d1.h5 --repo-type dataset --local-dir $HJEPA_HOME

# AntMaze
hf download jepa-world-models/h-jepa visual_antmaze_medium_explore_stitch_train.h5 --repo-type dataset --local-dir $HJEPA_HOME
```

Then, from `h_jepa/`:

```bash
# 1. label situations with the planner's solver; writes to $HJEPA_HOME/mvm_data
python -m metaplan.data --env cube --model hjepa_l2 --seed 42 --split val
for shard in 0 1 2 3; do   # or one GPU per shard, in parallel
  python -m metaplan.data --env cube --model hjepa_l2 --seed 42 --split train --shard $shard --num_shards 4
done

# 2. train, once all shards are done
python -m metaplan.train --env cube --model hjepa_l2 --seed 42
```

Training writes `mvm.pt` beside the world model and **overwrites a downloaded MVM**; use `--output` to save it elsewhere. It uses every `train_*.pt` file it finds, so delete the old ones before changing `--num_shards`.

## License

MIT, see [LICENSE](LICENSE). The datasets and world models have their own licenses.

## Acknowledgements

This repository is built on [H-JEPA](https://github.com/kevinghst/H-JEPA), which builds on [LeWM](https://github.com/lucas-maes/le-wm) and [stable-worldmodel](https://github.com/galilai-group/stable-worldmodel). MetaPlan's code is in [`h_jepa/metaplan/`](h_jepa/metaplan), with small additions to the solvers.

## Citation

```bibtex
@misc{pham2026metaplan,
  title  = {Worth a Second Thought? Metacognitive Planning with Hierarchical Latent World Models},
  author = {Pham, Tien Du and Liu, Zinan and Wang, Addison Lin},
  year   = {2026}
}
```
