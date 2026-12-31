#!/usr/bin/env bash
# Main table of the MetaPlan paper: the original planner, MetaPlan-H and MetaPlan-E on
# 4 environments x 3 world models x 3 seeds. Needs the world model checkpoints and, for
# MetaPlan, the MVM (mvm.pt) beside each of them. Filter with ENVS, MODELS, PLANNERS, SEEDS.
# Results go beside each checkpoint, in metaplan_<planner>/.
set -e
cd "$(dirname "$0")/.."

ENVS=${ENVS:-"pusht cube fourroom ant"}
MODELS=${MODELS:-"hjepa_l2 hjepa_l3 hwm_l2"}
PLANNERS=${PLANNERS:-"original h e"}
SEEDS=${SEEDS:-"42 43 44"}

for env in $ENVS; do
  for model in $MODELS; do
    for planner in $PLANNERS; do
      for seed in $SEEDS; do
        run="$HJEPA_HOME/ckpts/${env}/${env}_${model}/seed${seed}"
        python eval.py --config-name "metaplan/${env}_${model}_${planner}" seed="$seed" \
          policy="$run/${env}_${model}_object.ckpt" output.dir="metaplan_${planner}"
      done
    done
  done
done
