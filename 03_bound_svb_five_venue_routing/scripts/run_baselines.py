#!/usr/bin/env python3
"""Evaluate routing baselines and constrained upper bound on Study 3 (SVB Five-Venue Routing).

Controllers evaluated (5 of N=8 total; combined with 3 Adapt-1 arms in results/svb_routing_leaderboard.json):
  - Oracle_Constrained
  - ActionMasked_LinUCB
  - ActionMasked_CatBoost
  - ActionMasked_SB3_DQN
  - Unmasked_SB3_PPO
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import json
import math
from pathlib import Path
import sys
import tempfile
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import warnings

warnings.filterwarnings("ignore")

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from catboost import CatBoostRegressor
from stable_baselines3 import DQN, PPO
import torch

torch.set_num_threads(1)

SCRIPTS_DIR = Path(__file__).resolve().parent
STUDY_DIR = SCRIPTS_DIR.parent
REPO_ROOT = STUDY_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from svb_dataset import (  # noqa: E402
    DEFAULT_CSV_PATH,
    SVB_ACTIONS,
    build_svb_dataset,
    score_episodes,
    utc_now_iso,
    write_strict_json,
)

DEFAULT_OUT_JSON = REPO_ROOT / ".cache" / "study3_baseline_episodes.json"


def _regime_one_hot(regime: str) -> List[float]:
    return [1.0 if regime == r else 0.0 for r in ("calm", "depeg_mild", "depeg_severe")]


def _state_vector(regime: str, spread_norm: float, depeg_norm: float, risk_level: float) -> np.ndarray:
    return np.array(
        _regime_one_hot(regime) + [float(spread_norm), float(depeg_norm), float(risk_level)],
        dtype=np.float64,
    )


class SVBOutageGymEnv(gym.Env):
    """Gymnasium environment parameterized strictly from the 45 calibration transitions."""

    def __init__(self, train_transitions: Sequence[Mapping[str, Any]], seed: int = 42) -> None:
        super().__init__()
        self.observation_space = spaces.Box(low=-5.0, high=5.0, shape=(6,), dtype=np.float32)
        self.action_space = spaces.Discrete(len(SVB_ACTIONS))
        self.rng = np.random.default_rng(seed)
        self.by_reg_act: Dict[Tuple[str, str], List[Tuple[float, float, float, float]]] = {}
        for tr in train_transitions:
            key = (str(tr["regime"]), str(tr["action"]))
            self.by_reg_act.setdefault(key, []).append(
                (
                    float(tr["spread_norm"]),
                    float(tr["depeg_norm"]),
                    float(tr["risk_level"]),
                    float(tr["next_reward"]),
                )
            )
        self.regimes = ("calm", "depeg_mild", "depeg_severe")
        self.cur_reg = "calm"
        self.cur_obs = np.zeros(6, dtype=np.float32)
        self.step_i = 0

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        self.step_i = 0
        self.cur_reg = str(self.regimes[int(self.rng.integers(0, len(self.regimes)))])
        sample = self.by_reg_act[(self.cur_reg, SVB_ACTIONS[0])][0]
        self.cur_obs = _state_vector(self.cur_reg, sample[0], sample[1], sample[2]).astype(np.float32)
        return self.cur_obs, {}

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        act_name = SVB_ACTIONS[int(action)]
        rows = self.by_reg_act[(self.cur_reg, act_name)]
        row = rows[int(self.rng.integers(0, len(rows)))]
        rew = float(row[3])
        self.step_i += 1
        done = self.step_i >= 6
        self.cur_reg = str(self.regimes[int(self.rng.integers(0, len(self.regimes)))])
        nxt = self.by_reg_act[(self.cur_reg, SVB_ACTIONS[0])][0]
        self.cur_obs = _state_vector(self.cur_reg, nxt[0], nxt[1], nxt[2]).astype(np.float32)
        return self.cur_obs, rew, done, False, {}


def evaluate_baselines(dataset: Mapping[str, Any]) -> Dict[str, Any]:
    train_tr = dataset["train_transitions"]
    episodes = dataset["episodes"]

    x_tr_rows = []
    y_tr_rows = []
    for tr in train_tr:
        sv = _state_vector(tr["regime"], tr["spread_norm"], tr["depeg_norm"], tr["risk_level"])
        oh = np.zeros(len(SVB_ACTIONS), dtype=np.float64)
        oh[SVB_ACTIONS.index(tr["action"])] = 1.0
        x_tr_rows.append(np.concatenate([sv, oh]))
        y_tr_rows.append(float(tr["next_reward"]))
    x_tr_arr = np.vstack(x_tr_rows)
    y_tr_arr = np.asarray(y_tr_rows, dtype=np.float64)

    # 1. ActionMasked_LinUCB
    d_state = 7
    a_lin = {a: np.eye(d_state, dtype=np.float64) for a in SVB_ACTIONS}
    b_lin = {a: np.zeros(d_state, dtype=np.float64) for a in SVB_ACTIONS}
    for tr in train_tr:
        phi = np.concatenate(
            [[1.0], _state_vector(tr["regime"], tr["spread_norm"], tr["depeg_norm"], tr["risk_level"])]
        )
        act = str(tr["action"])
        a_lin[act] += np.outer(phi, phi)
        b_lin[act] += float(tr["next_reward"]) * phi
    lin_ep_acts: List[List[str]] = []
    for ep in episodes:
        acts = []
        for st in ep["steps"]:
            phi = np.concatenate(
                [[1.0], _state_vector(st["regime"], st["spread_norm"], st["depeg_norm"], st["risk_level"])]
            )
            legal = st["strictly_legal_actions"]
            best_a = max(
                legal,
                key=lambda a: float(
                    (np.linalg.inv(a_lin[a]) @ b_lin[a]) @ phi
                    + 0.15 * math.sqrt(float(phi @ np.linalg.inv(a_lin[a]) @ phi))
                ),
            )
            acts.append(best_a)
        lin_ep_acts.append(acts)

    # 2. ActionMasked_CatBoost
    with tempfile.TemporaryDirectory(prefix="svb_cb_") as cb_tmp:
        cb = CatBoostRegressor(
            iterations=80,
            depth=4,
            learning_rate=0.10,
            verbose=0,
            random_seed=42,
            thread_count=1,
            train_dir=cb_tmp,
        )
        cb.fit(x_tr_arr, y_tr_arr)
        cb_ep_acts: List[List[str]] = []
        for ep in episodes:
            acts = []
            for st in ep["steps"]:
                sv = _state_vector(st["regime"], st["spread_norm"], st["depeg_norm"], st["risk_level"])
                legal = st["strictly_legal_actions"]
                best_a = max(
                    legal,
                    key=lambda a: float(
                        cb.predict(
                            np.concatenate([sv, np.eye(len(SVB_ACTIONS))[SVB_ACTIONS.index(a)]]).reshape(1, -1)
                        )[0]
                    ),
                )
                acts.append(best_a)
            cb_ep_acts.append(acts)

    # 3. Unmasked_SB3_PPO
    env_ppo = SVBOutageGymEnv(train_tr, seed=42)
    ppo = PPO(
        "MlpPolicy",
        env_ppo,
        verbose=0,
        seed=42,
        device="cpu",
        n_steps=128,
        batch_size=32,
        learning_rate=3e-3,
    )
    ppo.learn(total_timesteps=2560)
    ppo_ep_acts: List[List[str]] = []
    for ep in episodes:
        acts = []
        for st in ep["steps"]:
            obs = _state_vector(st["regime"], st["spread_norm"], st["depeg_norm"], st["risk_level"]).astype(
                np.float32
            )
            a_idx, _ = ppo.predict(obs, deterministic=True)
            acts.append(SVB_ACTIONS[int(a_idx)])
        ppo_ep_acts.append(acts)

    # 4. ActionMasked_SB3_DQN
    env_dqn = SVBOutageGymEnv(train_tr, seed=99)
    dqn = DQN(
        "MlpPolicy",
        env_dqn,
        verbose=0,
        seed=99,
        device="cpu",
        learning_starts=100,
        batch_size=32,
        learning_rate=1e-3,
    )
    dqn.learn(total_timesteps=2560)
    dqn_ep_acts: List[List[str]] = []
    for ep in episodes:
        acts = []
        for st in ep["steps"]:
            obs = _state_vector(st["regime"], st["spread_norm"], st["depeg_norm"], st["risk_level"]).astype(
                np.float32
            )
            with torch.no_grad():
                q_vals = dqn.q_net(torch.as_tensor(obs).unsqueeze(0)).cpu().numpy()[0]
            legal = st["strictly_legal_actions"]
            best_a = max(legal, key=lambda a: float(q_vals[SVB_ACTIONS.index(a)]))
            acts.append(best_a)
        dqn_ep_acts.append(acts)

    # 5. Oracle_Constrained
    oracle_ep_acts = [[st["optimal_action"] for st in ep["steps"]] for ep in episodes]

    per_episode: Dict[str, Any] = {}
    summary: Dict[str, Any] = {}
    for name, ep_acts in (
        ("ActionMasked_LinUCB", lin_ep_acts),
        ("ActionMasked_CatBoost", cb_ep_acts),
        ("Unmasked_SB3_PPO", ppo_ep_acts),
        ("ActionMasked_SB3_DQN", dqn_ep_acts),
        ("Oracle_Constrained", oracle_ep_acts),
    ):
        pe, agg = score_episodes(episodes, ep_acts)
        per_episode[name] = pe
        summary[name] = agg

    return {
        "study_id": "03_bound_svb_five_venue_routing",
        "dataset_path": "data/svb_five_venue_hourly.csv",
        "dataset_sha256": dataset["source_sha256"],
        "n_episodes": dataset["n_episodes"],
        "steps_per_episode": dataset["steps_per_episode"],
        "total_steps": dataset["total_steps"],
        "calibration_transitions": len(train_tr),
        "ts_utc": utc_now_iso(),
        "summary": summary,
        "per_episode": per_episode,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run Study 3 SVB five-venue routing baselines and constrained upper bound."
    )
    parser.add_argument("--input-csv", type=Path, default=DEFAULT_CSV_PATH)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    args = parser.parse_args()

    dataset = build_svb_dataset(args.input_csv)
    result = evaluate_baselines(dataset)
    write_strict_json(args.out_json, result)
    print(json.dumps({"out_file": args.out_json.name, "summary": result["summary"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
