"""MetaPlan: decide when to revise a hierarchical plan, and by how much.

The hierarchical planner commits to a plan at every level. MetaPlan monitors
those commitments with the Plan Progress Acceptability (PPA): the fraction of
the planned progress that the rest of the plan still delivers from the current
observation.

- Level 1, halfway through the executed actions: if the PPA is at least
  ``tau1``, keep the plan. Otherwise the Metacognitive Value Model (MVM)
  predicts the value of revising the next p actions and either keeps the plan
  or revises the best p.
- Level 2, after each subgoal: if the PPA is at least ``tau2``, continue to the
  next subgoal of the same plan, without a new level-2 plan.

MetaPlan-H uses the level-1 control and replans the upper levels at every
planning call (``tau2=None``). MetaPlan-E also controls level 2.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

import stable_worldmodel as swm
from stable_worldmodel.solver.solver import planning_call_index
from metaplan.mvm import MVM

EPS = 1e-8


@dataclass
class CommittedPlan:
    """A level-1 plan being executed, with the objective it was made for."""

    step: int
    info: dict
    actions: torch.Tensor  # (1, horizon, block_dim)
    states: torch.Tensor  # (1, horizon + 1, latent_dim), imagined


@dataclass
class SubgoalPlan:
    """A level-2 plan: one subgoal and one macro-action per step."""

    start: torch.Tensor  # (1, latent_dim), observation it was made from
    subgoals: torch.Tensor  # (1, horizon, latent_dim)
    macro_actions: torch.Tensor  # (1, horizon, macro_dim)
    index: int = 0  # current subgoal

    @property
    def remaining(self) -> torch.Tensor:
        """Macro-actions after the current subgoal."""
        return self.macro_actions[:, self.index + 1 :]


class MetaPlanPolicy(swm.policy.WorldModelPolicy):
    """Hierarchical planning with metacognitive control of plan revisions.

    Args:
        solver: The ``HierarchicalSolver`` of a model with at least 2 levels.
        config: The planner's ``HierarchicalPlanConfig``.
        tau1: Level-1 PPA threshold; None turns the level-1 control off.
        lam: Weight of computation in the MVM's decision.
        mvm: The trained MVM, required with ``tau1``.
        tau2: Level-2 PPA threshold; None replans level 2 at every call.
        warm_start: ``{'num_samples': N, 'n_steps': K}`` starts level-2
            replans from the rest of the previous plan with this solver
            budget; None solves them from scratch.
    """

    def __init__(
        self,
        solver: Any,
        config: Any,
        tau1: float | None = None,
        lam: float | None = None,
        mvm: MVM | None = None,
        tau2: float | None = None,
        warm_start: dict | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(solver=solver, config=config, **kwargs)
        if len(solver.level_models) < 2:
            raise ValueError('MetaPlan needs a model with at least 2 levels.')
        if tau1 is not None and (mvm is None or lam is None):
            raise ValueError('The level-1 control (tau1) needs mvm and lam.')
        self.tau1, self.lam, self.mvm = tau1, lam, mvm
        self.tau2 = tau2
        self.warm_start = warm_start

    def reset(self) -> None:
        super().reset()
        self._plan: CommittedPlan | None = None
        self._subgoal_plan: SubgoalPlan | None = None
        self.records: list[dict] = []

    # ------------------------------------------------------------- main loop

    def get_action(self, info_dict: dict, **kwargs: Any) -> np.ndarray:
        assert hasattr(self, 'env'), 'Environment not set for the policy'
        assert 'pixels' in info_dict, "'pixels' must be provided in info_dict"
        assert 'goal' in info_dict, "'goal' must be provided in info_dict"
        assert self.env.num_envs == 1, (
            'MetaPlan controls one environment at a time (eval.chunk_size=1)'
        )

        info_dict = self._prepare_info(info_dict)
        self._control_level1(info_dict)

        if len(self._action_buffer) == 0:
            remaining_steps = self._remaining_eval_steps()
            if remaining_steps is not None and remaining_steps <= 0:
                raise RuntimeError('Evaluation step budget exhausted.')
            self._policy_call_count += 1
            if self.tau2 is None:
                actions = self._plan_all_levels(info_dict)
            else:
                actions = self._plan_with_level2_control(info_dict)
            self._execute(actions[:, : int(self.cfg.receding_horizon)])

        action = self._action_buffer.popleft()
        action = action.reshape(*self.env.action_space.shape).numpy()
        if 'action' in self.process:
            action = self.process['action'].inverse_transform(action)
        self._steps_taken += 1
        return action

    def _execute(self, actions: torch.Tensor) -> None:
        """Replace the pending actions by these blocks, one entry per step."""
        self._action_buffer.clear()
        steps = actions.reshape(
            self.env.num_envs,
            actions.shape[1] * self.execution_plan_config.action_block,
            -1,
        )
        self._action_buffer.extend(steps.transpose(0, 1))

    # -------------------------------------------------------------- planning

    def _plan_all_levels(self, info_dict: dict) -> torch.Tensor:
        """Plan every level, as the hierarchical planner does."""
        with self._warm_level2() as init_actions:
            out = self.solver.solve(
                info_dict=info_dict,
                steps_taken=self._steps_taken,
                eval_budget=self.eval_budget,
                init_actions=init_actions,
            )
        self._set_subgoal_plan(out)
        self._commit(out['level_infos'][1], out['level_results'][1])
        return out['actions']

    def _plan_with_level2_control(self, info_dict: dict) -> torch.Tensor:
        """Plan level 1; replan the upper levels only if their plan fails."""
        obs = self.solver._encode_all_levels(info_dict=info_dict, key='pixels')
        if not self._next_subgoal(info_dict, obs['embed_2']):
            if self._horizon(2) == 1:
                self._subgoal_plan = None
                return self._plan_to_goal(info_dict, obs)
            with self._warm_level2() as init_actions:
                out = self.solver.solve(
                    info_dict=info_dict,
                    steps_taken=self._steps_taken,
                    eval_budget=self.eval_budget,
                    lowest_level=2,
                    init_actions=init_actions,
                )
            self._set_subgoal_plan(out)
        return self._plan_to_subgoal(info_dict, obs)

    def _plan_to_subgoal(self, info_dict: dict, obs: dict) -> torch.Tensor:
        """Plan level 1 toward the current subgoal."""
        plan = self._subgoal_plan
        current = slice(plan.index, plan.index + 1)
        horizon = self._horizon(1)
        level_info = {
            **info_dict,
            'embed_0': obs['embed_1'],
            'goal_embed_0': plan.subgoals[:, current].clone(),
            'goal_action': plan.macro_actions[:, current].clone(),
            'goal_embed_0_in_upper_space': True,
            'action_cost_weight': self._level1_config().action_cost_weight,
        }
        if horizon < self.solver.level_models[1].temporal_stride:
            level_info = self._one_step_objective(level_info)
        return self._solve_level1(level_info, horizon)

    def _plan_to_goal(self, info_dict: dict, obs: dict) -> torch.Tensor:
        """Plan level 1 toward the real goal, once level 2 is skipped."""
        goal = self.solver._encode_all_levels(info_dict=info_dict, key='goal')
        level2_config = self.solver._level_plan_config(2)
        upper = level2_config.horizon_one_goal_cost_space == 'upper'
        level_info = {
            **info_dict,
            'embed_0': obs['embed_1'],
            'goal_embed_0': goal['embed_2' if upper else 'embed_1'],
            'goal_embed_0_level': 2 if upper else 1,
            'goal_embed_0_in_upper_space': upper,
            'dense_upper_goal_projection': upper,
            'action_cost_weight': self._level1_config().action_cost_weight,
        }
        if upper:
            # This is a raw action of the dataset, not a macro-action.
            level_info.pop('goal_action', None)
        return self._solve_level1(level_info, self._horizon(1))

    def _solve_level1(self, level_info: dict, horizon: int) -> torch.Tensor:
        result = self._solve(level_info, horizon)
        self._commit(level_info, result)
        return result['actions']

    def _solve(self, level_info: dict, horizon: int, **kwargs: Any) -> dict:
        return self.solver.level_solvers[1].solve(
            info_dict=level_info,
            planning_horizon=horizon,
            steps_taken=self._steps_taken,
            eval_budget=self.eval_budget,
            **kwargs,
        )

    def _horizon(self, level: int) -> int:
        """Planning horizon of a level at the current step."""
        schedules = self.solver._horizon_schedules(
            eval_budget=self.eval_budget
        )
        call = planning_call_index(
            replanning_interval=self.solver._replanning_interval(),
            steps_taken=self._steps_taken,
        )
        return schedules[level][call]

    def _level1_config(self) -> Any:
        return self.solver._level_plan_config(1)

    # --------------------------------------------------------------- level 2

    def _set_subgoal_plan(self, out: dict) -> None:
        """Keep the level-2 plan of a top-down solve, if level 2 planned."""
        self._subgoal_plan = None
        if 2 in out['level_results']:
            result = out['level_results'][2]
            self._subgoal_plan = SubgoalPlan(
                start=out['level_infos'][2]['embed_0'][:, -1],
                subgoals=result['predictions']['predicted_embed_0'][:, 1:],
                macro_actions=result['actions'],
            )

    def _next_subgoal(self, info_dict: dict, z_now: torch.Tensor) -> bool:
        """Move to the next subgoal if the rest of the plan is acceptable."""
        plan = self._subgoal_plan
        if plan is None or plan.remaining.shape[1] == 0:
            return False
        progress = self._level2_progress(info_dict, z_now)
        keep = not progress < self.tau2
        self.records.append(
            {
                'step': self._steps_taken,
                'level': 2,
                'progress': progress,
                'replanned': not keep,
            }
        )
        if keep:
            plan.index += 1
        return keep

    @torch.no_grad()
    def _level2_progress(self, info_dict: dict, z_now: torch.Tensor) -> float:
        """PPA of the remaining subgoals.

        Rolls the remaining macro-actions out from the observation and returns
        the fraction of the way to the last subgoal that they still cover.
        """
        plan = self._subgoal_plan
        solver = self.solver.level_solvers[2]
        info = solver._expand_info_dict_for_samples(
            {**info_dict, 'embed_0': z_now}, 0, z_now.shape[0], num_samples=1
        )
        macro_actions = plan.remaining.unsqueeze(1).to(z_now.device)
        rollout = solver.model.rollout(info, macro_actions)
        end = rollout['predicted_embed_0'][:, 0, -1]
        target = plan.subgoals[:, -1].to(z_now.device)
        planned = _sq_dist(plan.start.to(z_now.device), target)
        return 1.0 - _sq_dist(end, target) / max(planned, EPS)

    @contextmanager
    def _warm_level2(self):
        """Yield the initial level-2 plan and set its solver budget."""
        plan = self._subgoal_plan
        if (
            self.warm_start is None
            or plan is None
            or plan.remaining.shape[1] == 0
        ):
            yield None
            return
        n_steps = int(self.warm_start['n_steps'])
        with _solver_settings(
            self.solver.level_solvers[2],
            num_samples=int(self.warm_start['num_samples']),
            n_steps=n_steps,
            min_its=n_steps,
            early_stop_patience=0,
        ):
            yield {2: plan.remaining}

    # --------------------------------------------------------------- level 1

    def _commit(self, level_info: dict, result: dict) -> None:
        """Remember a level-1 plan so that it can be checked midway."""
        self._plan = None
        if self.tau1 is None or result['actions'].shape[1] < 2:
            return
        self._plan = CommittedPlan(
            step=self._steps_taken,
            info={
                k: v.detach().clone() if torch.is_tensor(v) else v
                for k, v in level_info.items()
            },
            actions=result['actions'].detach().clone(),
            states=result['predictions']['predicted_embed_0'].detach().clone(),
        )

    def _control_level1(self, info_dict: dict) -> None:
        """After the first action block, keep or revise the second one."""
        plan = self._plan
        block = int(self.execution_plan_config.action_block)
        if plan is None or self._steps_taken != plan.step + block:
            return
        self._plan = None
        if len(self._action_buffer) != block:
            return

        z_now = self.solver._encode_all_levels(
            info_dict=info_dict, key='pixels'
        )['embed_1']
        actions = plan.actions[:, 1:2]
        progress = self._level1_progress(plan, z_now, actions)
        record = {
            'step': self._steps_taken,
            'level': 1,
            'progress': progress,
            'revised_actions': 0,
        }
        self.records.append(record)
        # The MVM is trained in the level-2 space. Plans whose cost is measured
        # in the level-1 space (toward the real goal) are always kept.
        in_level2_space = plan.info.get('goal_embed_0_in_upper_space', False)
        if progress >= self.tau1 or not in_level2_space:
            return
        info = {**self._one_step_objective(plan.info), 'embed_0': z_now}
        target = self._level2_target(info, info_dict)
        p = self._choose_revision(z_now, target, actions)
        record['revised_actions'] = p
        if p > 0:
            self._execute(self._revise(info, actions, p))

    @torch.no_grad()
    def _level1_progress(
        self, plan: CommittedPlan, z_now: torch.Tensor, actions: torch.Tensor
    ) -> float:
        """PPA of the remaining actions.

        Progress they still deliver from the observation, relative to the
        progress that the plan promised.
        """
        z_imagined = plan.states[:, 1:2].to(z_now.device)
        start = self._distance_to_target(plan.info['embed_0'], plan.info)
        promised = self._remaining_cost(plan.info, z_imagined, actions)
        actual = self._remaining_cost(plan.info, z_now, actions)
        return (start - actual) / max(start - promised, EPS)

    def _distance_to_target(self, z: torch.Tensor, info: dict) -> float:
        """Squared distance of a level-1 state to the plan's target."""
        upper = bool(info.get('goal_embed_0_in_upper_space', False))
        dense = bool(info.get('dense_upper_goal_projection', False))
        model = self.solver.level_solvers[1].model
        projected, _ = model._project_to_goal_space(
            z.unsqueeze(1),
            None,
            use_upper_space=upper,
            dense=upper or dense,
            goal_level=int(info.get('goal_embed_0_level', 2)),
        )
        target = info['goal_embed_0'][:, -1].to(projected.device)
        return _sq_dist(projected[:, 0, -1], target)

    def _remaining_cost(
        self, info: dict, z: torch.Tensor, actions: torch.Tensor
    ) -> float:
        """Planning cost of the remaining actions from a level-1 state."""
        solver = self.solver.level_solvers[1]
        info = {**self._one_step_objective(info), 'embed_0': z}
        info = solver._expand_info_dict_for_samples(info, 0, 1, num_samples=1)
        cost = solver.model.get_cost(info, actions[None].to(solver.device))
        return float(cost[0, 0])

    def _one_step_objective(self, info: dict) -> dict:
        """The same objective for a plan of one action block.

        One block is shorter than a level-2 step, so its predicted state is
        encoded directly (stride 1), without a macro-action to compare with.
        """
        info = dict(info)
        if (
            info.get('goal_embed_0_in_upper_space', False)
            and self.solver.level_models[1].temporal_stride > 1
        ):
            info['goal_embed_0_level'] = int(info.get('goal_embed_0_level', 2))
            info['dense_upper_goal_projection'] = True
            info['action_cost_weight'] = 0.0
        return info

    def _level2_target(self, info: dict, info_dict: dict) -> torch.Tensor:
        """The plan's target in the level-2 space, where the MVM works.

        Near the end of an episode, models with more levels skip the upper
        plans and measure the real goal at a higher level.
        """
        if int(info.get('goal_embed_0_level', 2)) == 2:
            return info['goal_embed_0']
        goal = self.solver._encode_all_levels(info_dict=info_dict, key='goal')
        return goal['embed_2']

    @torch.no_grad()
    def _choose_revision(
        self, z_now: torch.Tensor, target: torch.Tensor, actions: torch.Tensor
    ) -> int:
        """Ask the MVM how many of the remaining actions to revise."""
        level1, level2 = self.solver.level_models[:2]

        def to_level2(z):
            z = {'embed_1': z.unsqueeze(1)}
            return level2.encode(z, key='embed_1')['embed_0'][:, 0]

        z = z_now.reshape(1, -1).float()
        plan = actions.reshape(1, -1).to(z.device).float()
        action_emb = level1.action_embed(plan.unsqueeze(1))
        z_end = level1.predict(z.unsqueeze(1), action_emb)[:, -1]
        target = target.reshape(-1, target.shape[-1])[:1].to(z.device).float()
        keep_cost, costs = self.mvm.predict(
            to_level2(z), target, to_level2(z_end), plan
        )
        return self.mvm.choose(keep_cost, costs, self.lam)

    def _revise(
        self, info: dict, actions: torch.Tensor, p: int
    ) -> torch.Tensor:
        """Re-optimize the next p actions and keep the later ones."""
        solver = self.solver.level_solvers[1]
        mask = torch.zeros_like(actions, dtype=torch.bool)
        mask[..., : p * int(solver._action_dim)] = True
        num_samples = self.mvm.num_candidates(p)
        with _solver_settings(solver, num_samples=num_samples):
            result = self._solve(
                info, 1, init_action=actions, action_opt_mask=mask
            )
        return result['actions'][:, :1]


def _sq_dist(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(((a - b) ** 2).sum())


@contextmanager
def _solver_settings(solver: Any, **settings: Any):
    """Temporarily change attributes of a solver."""
    saved = {name: getattr(solver, name) for name in settings}
    try:
        for name, value in settings.items():
            setattr(solver, name, value)
        yield
    finally:
        for name, value in saved.items():
            setattr(solver, name, value)
