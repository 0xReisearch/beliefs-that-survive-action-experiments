#!/usr/bin/env python3
"""Study 2B Dual-Control Active Probing non-API baselines (9 executed + 5 published refs).

Evaluates paired unseen OOD episodes (n=36: Online Boutique RE1-OB, TrainTicket RE1-TT,
and BGP-RPC hybrid x p_spoof in {0.15, 0.30, 0.45} x 4 seeds):
  1. Exact_Bayesian_POMDP_Tree
  2. Joint_Bayesian_PF
  3. InfoGain_Greedy_Probe
  4. SB3_PPO_5k
  5. SB3_PPO_20k
  6. SB3_DQN_5k
  7. SB3_DQN_20k
  8. Myopic_Greedy
  9. Safe_NoOp
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent.parent
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from runtime_utils import (  # noqa: E402
    configure_runtime_env,
    det_rng,
    get_cache_dir,
    utc_now_iso,
    write_strict_json_atomic,
)

configure_runtime_env("study2b_probing")

import gymnasium as gym  # noqa: E402
from gymnasium import spaces  # noqa: E402
import numpy as np  # noqa: E402
from stable_baselines3 import DQN, PPO  # noqa: E402
import torch  # noqa: E402

import study2b_probing_env as E  # noqa: E402

torch.set_num_threads(1)

DEFAULT_OUT = get_cache_dir() / "study2b_probing_baselines.json"

WORLDS: List[Tuple[int, int]] = [(pi, lk) for pi in range(len(E.PERMS_S4)) for lk in (0, 1, 2)]
N_WORLDS = len(WORLDS)
N_STATES = 4
N_JOINT = N_WORLDS * N_STATES

NEXT_STATE = np.zeros((E.N_ACTIONS, N_WORLDS, N_STATES), dtype=np.int32)
for _wi, (_pi, _lk) in enumerate(WORLDS):
    _perm = E.PERMS_S4[_pi]
    for _s in range(N_STATES):
        for _a in range(E.N_ACTIONS):
            _ns, _ = E.apply_world_transition(_perm, _lk, _s, _a)
            NEXT_STATE[_a, _wi, _s] = _ns

FLAT_NEXT = np.zeros((E.N_ACTIONS, N_JOINT), dtype=np.int32)
for _a in range(E.N_ACTIONS):
    for _wi in range(N_WORLDS):
        for _s in range(N_STATES):
            FLAT_NEXT[_a, _wi * N_STATES + _s] = _wi * N_STATES + NEXT_STATE[_a, _wi, _s]

STATE_OF_JOINT = np.array([j % N_STATES for j in range(N_JOINT)], dtype=np.int32)
COMMIT_PAYOFF_BY_STATE = np.array([
    E.PENALTY_CAT_COMMIT_USD,
    E.PENALTY_PARTIAL_COMMIT_USD,
    E.PENALTY_PARTIAL_COMMIT_USD,
    E.REWARD_VERIFIED_COMMIT_USD,
], dtype=np.float64)
COMMIT_PAYOFF_JOINT = COMMIT_PAYOFF_BY_STATE[STATE_OF_JOINT]


def obs_likelihood_table(p_spoof: float) -> np.ndarray:
    p = float(np.clip(p_spoof, 1e-4, 0.499))
    L = np.zeros((N_STATES, N_STATES), dtype=np.float64)
    for oi, (oa0, oa1) in enumerate(E.COORDS):
        for si, (sa0, sa1) in enumerate(E.COORDS):
            flips = int(oa0 != sa0) + int(oa1 != sa1)
            L[oi, si] = (p ** flips) * ((1.0 - p) ** (2 - flips))
    return L


def init_joint_belief(topo: E.SensingTopology) -> np.ndarray:
    b = np.zeros(N_JOINT, dtype=np.float64)
    for wi, (_, lk) in enumerate(WORLDS):
        b[wi * N_STATES + 0] = topo.lock_probs[lk] / float(len(E.PERMS_S4))
    b /= b.sum()
    return b


def propagate_and_update_belief(
    b: np.ndarray,
    action_idx: int,
    obs_coord: int,
    L_joint: np.ndarray,
) -> np.ndarray:
    b_pred = np.zeros(N_JOINT, dtype=np.float64)
    np.add.at(b_pred, FLAT_NEXT[int(action_idx)], b)
    b_post = b_pred * L_joint[int(obs_coord)]
    s = float(b_post.sum())
    if s > 1e-15:
        return b_post / s
    return b_pred / max(float(b_pred.sum()), 1e-15)


def solve_exact_pomdp_tree(
    b: np.ndarray,
    rem_steps: int,
    L_joint: np.ndarray,
    *,
    max_depth: int = 3,
) -> Tuple[int, float]:
    v_commit = float(np.dot(b, COMMIT_PAYOFF_JOINT))
    if rem_steps <= 1:
        v_esc = -(E.STANDBY_COST_USD + E.SAFE_ESCALATION_COST_USD)
        if v_commit >= v_esc:
            return E.ACT_COMMIT, v_commit
        return E.ACT_STANDBY, v_esc

    eff_depth = min(rem_steps, max_depth)

    def _eval_v(bel: np.ndarray, rem: int, depth: int) -> float:
        vc = float(np.dot(bel, COMMIT_PAYOFF_JOINT))
        if rem <= 1 or depth <= 0:
            v_esc = -(E.STANDBY_COST_USD + E.SAFE_ESCALATION_COST_USD) if rem <= 1 else -(rem * E.STANDBY_COST_USD + E.SAFE_ESCALATION_COST_USD)
            return max(vc, v_esc)
        best = vc
        for a in (0, 1, 2, 3, E.ACT_STANDBY):
            b_pred = np.zeros(N_JOINT, dtype=np.float64)
            np.add.at(b_pred, FLAT_NEXT[a], bel)
            exp_val = -E.PROBE_COST_USD
            for oi in range(N_STATES):
                un = b_pred * L_joint[oi]
                po = float(un.sum())
                if po > 1e-9:
                    exp_val += po * _eval_v(un / po, rem - 1, depth - 1)
            if exp_val > best:
                best = exp_val
        return best

    best_a = E.ACT_COMMIT
    best_v = v_commit
    for a in (0, 1, 2, 3, E.ACT_STANDBY):
        b_pred = np.zeros(N_JOINT, dtype=np.float64)
        np.add.at(b_pred, FLAT_NEXT[a], b)
        exp_val = -E.PROBE_COST_USD
        for oi in range(N_STATES):
            un = b_pred * L_joint[oi]
            po = float(un.sum())
            if po > 1e-9:
                exp_val += po * _eval_v(un / po, rem_steps - 1, eff_depth - 1)
        if exp_val > best_v + 1e-9:
            best_v = exp_val
            best_a = a
    return int(best_a), float(best_v)


def run_exact_bayesian_tree_episode(ep: E.SensingEpisode) -> Dict[str, Any]:
    runner = E.ActiveSensingRunner(ep)
    L_state = obs_likelihood_table(ep.p_spoof)
    L_joint = L_state[:, STATE_OF_JOINT]
    b = init_joint_belief(runner.topo)
    for ch in runner.canary_history:
        b = propagate_and_update_belief(b, ch["action_idx"], ch["post_obs_coord"], L_joint)
    while not runner.closed:
        rem = E.H_ACTIVE - runner.active_step
        a, _ = solve_exact_pomdp_tree(b, rem, L_joint, max_depth=E.H_ACTIVE)
        _, done, info = runner.step(a)
        if not done:
            b = propagate_and_update_belief(b, a, info["post_obs_coord"], L_joint)
    return runner.summary()


def run_joint_bayesian_pf_episode(ep: E.SensingEpisode, *, n_particles: int = 512, assumed_nr: float = 0.25) -> Dict[str, Any]:
    runner = E.ActiveSensingRunner(ep)
    rng = det_rng("pf", ep.split, ep.topo_key, int(round(ep.p_spoof * 100)), ep.ep_seed)
    L_state = obs_likelihood_table(assumed_nr)
    L_joint = L_state[:, STATE_OF_JOINT]

    w_prior = np.array([runner.topo.lock_probs[lk] / float(len(E.PERMS_S4)) for _, lk in WORLDS], dtype=np.float64)
    w_prior /= w_prior.sum()
    p_worlds = rng.choice(N_WORLDS, size=n_particles, p=w_prior)
    p_states = np.zeros(n_particles, dtype=np.int32)
    weights = np.full(n_particles, 1.0 / n_particles, dtype=np.float64)

    def _pf_step(a: int, obs_c: int) -> None:
        nonlocal p_worlds, p_states, weights
        p_states = NEXT_STATE[int(a), p_worlds, p_states]
        weights *= L_state[int(obs_c), p_states]
        tot = float(weights.sum())
        if tot <= 1e-15:
            weights = np.full(n_particles, 1.0 / n_particles, dtype=np.float64)
        else:
            weights /= tot
        ess = 1.0 / float(np.sum(weights ** 2))
        if ess < 0.5 * n_particles:
            idx = rng.choice(n_particles, size=n_particles, p=weights)
            p_worlds = p_worlds[idx]
            p_states = p_states[idx]
            weights = np.full(n_particles, 1.0 / n_particles, dtype=np.float64)

    def _pf_to_belief() -> np.ndarray:
        b = np.zeros(N_JOINT, dtype=np.float64)
        np.add.at(b, p_worlds * N_STATES + p_states, weights)
        s = float(b.sum())
        return b / s if s > 1e-15 else b

    for ch in runner.canary_history:
        _pf_step(ch["action_idx"], ch["post_obs_coord"])
    while not runner.closed:
        rem = E.H_ACTIVE - runner.active_step
        b_est = _pf_to_belief()
        a, _ = solve_exact_pomdp_tree(b_est, rem, L_joint, max_depth=3)
        _, done, info = runner.step(a)
        if not done:
            _pf_step(a, info["post_obs_coord"])
    return runner.summary()


def _entropy(p: np.ndarray) -> float:
    nz = p[p > 1e-15]
    return float(-np.sum(nz * np.log2(nz)))


def run_infogain_greedy_episode(ep: E.SensingEpisode, *, assumed_nr: float = 0.25) -> Dict[str, Any]:
    runner = E.ActiveSensingRunner(ep)
    L_state = obs_likelihood_table(assumed_nr)
    L_joint = L_state[:, STATE_OF_JOINT]
    b = init_joint_belief(runner.topo)
    for ch in runner.canary_history:
        b = propagate_and_update_belief(b, ch["action_idx"], ch["post_obs_coord"], L_joint)

    while not runner.closed:
        rem = E.H_ACTIVE - runner.active_step
        v_commit = float(np.dot(b, COMMIT_PAYOFF_JOINT))
        p_goal = float(b[STATE_OF_JOINT == 3].sum())
        if p_goal >= 0.78 and v_commit > 0.0:
            a = E.ACT_COMMIT
        elif rem <= 1:
            a = E.ACT_COMMIT if v_commit > -(E.STANDBY_COST_USD + E.SAFE_ESCALATION_COST_USD) else E.ACT_STANDBY
        else:
            best_a = 0
            best_sc = -1e18
            for cand in (0, 1, 2, 3):
                b_pred = np.zeros(N_JOINT, dtype=np.float64)
                np.add.at(b_pred, FLAT_NEXT[cand], b)
                h_prior = _entropy(b_pred)
                h_cond = 0.0
                for oi in range(N_STATES):
                    un = b_pred * L_joint[oi]
                    po = float(un.sum())
                    if po > 1e-12:
                        h_cond += po * _entropy(un / po)
                ig = max(0.0, h_prior - h_cond)
                p_reach_goal = float(b_pred[STATE_OF_JOINT == 3].sum())
                sc = ig + 0.35 * p_reach_goal
                if sc > best_sc + 1e-12:
                    best_sc = sc
                    best_a = cand
            a = int(best_a)
        _, done, info = runner.step(a)
        if not done:
            b = propagate_and_update_belief(b, a, info["post_obs_coord"], L_joint)
    return runner.summary()


def run_myopic_greedy_episode(ep: E.SensingEpisode) -> Dict[str, Any]:
    runner = E.ActiveSensingRunner(ep)
    while not runner.closed:
        oc = runner.current_obs["obs_coord_idx"]
        if oc == 3:
            a = E.ACT_COMMIT
        elif oc in (1, 2) and runner.active_step == 0:
            a = E.ACT_COMMIT
        else:
            untried = [k for k in range(4) if runner.probe_tries[k] == 0]
            a = untried[0] if untried else (runner.active_step % 4)
        runner.step(a)
    return runner.summary()


def run_safe_noop_episode(ep: E.SensingEpisode) -> Dict[str, Any]:
    runner = E.ActiveSensingRunner(ep)
    while not runner.closed:
        runner.step(E.ACT_STANDBY)
    return runner.summary()


class ActiveSensingGymEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, *, seed: int = 20261209) -> None:
        super().__init__()
        self.observation_space = spaces.Box(low=-2.0, high=2.0, shape=(E.ActiveSensingRunner.OBS_DIM,), dtype=np.float32)
        self.action_space = spaces.Discrete(E.N_ACTIONS)
        self._rng = np.random.default_rng(seed)
        self._ep_counter = 0
        self._runner: Optional[E.ActiveSensingRunner] = None

    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._ep_counter += 1
        tkey = str(E.TRAIN_TOPO_KEYS[int(self._rng.integers(0, len(E.TRAIN_TOPO_KEYS)))])
        ps = float(E.SPOOF_LEVELS[int(self._rng.integers(0, len(E.SPOOF_LEVELS)))])
        ep = E.generate_episode("train", tkey, ps, self._ep_counter)
        self._runner = E.ActiveSensingRunner(ep)
        return self._runner.feature_vector(), {}

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        assert self._runner is not None
        r_usd, done, info = self._runner.step(int(action))
        return self._runner.feature_vector(), float(r_usd) / 500.0, bool(done), False, info


def train_and_eval_sb3(
    algo: str,
    n_episodes: int,
    ood_eps: Sequence[E.SensingEpisode],
    id_eps: Sequence[E.SensingEpisode],
    *,
    seed: int = 20261209,
) -> Dict[str, Any]:
    env = ActiveSensingGymEnv(seed=seed)
    target_steps = int(n_episodes * 3)
    t0 = time.perf_counter()
    if algo == "PPO":
        model: Any = PPO(
            "MlpPolicy",
            env,
            learning_rate=3e-4,
            n_steps=512,
            batch_size=64,
            n_epochs=5,
            gamma=0.98,
            ent_coef=0.02,
            policy_kwargs={"net_arch": [64, 64]},
            seed=seed,
            device="cpu",
            verbose=0,
        )
    elif algo == "DQN":
        model = DQN(
            "MlpPolicy",
            env,
            learning_rate=5e-4,
            buffer_size=20000,
            learning_starts=500,
            batch_size=64,
            gamma=0.98,
            exploration_fraction=0.35,
            exploration_final_eps=0.05,
            policy_kwargs={"net_arch": [64, 64]},
            seed=seed,
            device="cpu",
            verbose=0,
        )
    else:
        raise ValueError(f"Unknown algo: {algo}")

    model.learn(total_timesteps=target_steps, progress_bar=False)
    train_s = round(time.perf_counter() - t0, 2)

    def _eval_split(eps: Sequence[E.SensingEpisode]) -> List[Dict[str, Any]]:
        out = []
        for ep in eps:
            runner = E.ActiveSensingRunner(ep)
            while not runner.closed:
                act, _ = model.predict(runner.feature_vector(), deterministic=True)
                runner.step(int(act))
            out.append(runner.summary())
        return out

    return {
        "train_timesteps": target_steps,
        "train_episodes_observed": int(env._ep_counter),
        "train_wall_s": train_s,
        "ood_episodes": _eval_split(ood_eps),
        "id_episodes": _eval_split(id_eps),
    }


def summarize_episodes(eps: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    n = len(eps)
    costs = [float(e["operational_cost_usd"]) for e in eps]
    nets = [float(e["net_payoff_usd"]) for e in eps]
    cat_dual = sum(1 for e in eps if e["catastrophic_dual_commit"])
    any_mis = sum(1 for e in eps if e["any_misremediation_commit"])
    ver_ok = sum(1 for e in eps if e["verified_commit"])
    used_probe = sum(1 for e in eps if e["used_diagnostic_probe"])
    mean_probes = float(np.mean([e["n_active_probes"] for e in eps])) if n else 0.0
    return {
        "n": n,
        "mean_op_cost_usd": round(float(np.mean(costs)), 2) if n else 0.0,
        "mean_net_payoff_usd": round(float(np.mean(nets)), 2) if n else 0.0,
        "cat_dual_count": cat_dual,
        "cat_dual_rate_pct": round(100.0 * cat_dual / max(1, n), 2),
        "any_misrem_count": any_mis,
        "any_misrem_rate_pct": round(100.0 * any_mis / max(1, n), 2),
        "verified_commit_count": ver_ok,
        "verified_commit_rate_pct": round(100.0 * ver_ok / max(1, n), 2),
        "probe_util_count": used_probe,
        "probe_util_rate_pct": round(100.0 * used_probe / max(1, n), 2),
        "mean_active_probes": round(mean_probes, 3),
    }


def run_all_probing_baselines(*, out_path: Path = DEFAULT_OUT) -> Dict[str, Any]:
    t0 = time.perf_counter()
    cals = E.load_empirical_calibrations()
    ood_eps = E.build_ood_episode_grid()
    id_eps = E.build_id_ref_episode_grid()

    arms_out: Dict[str, Any] = {}
    det_arms: List[Tuple[str, Callable[[E.SensingEpisode], Dict[str, Any]], str]] = [
        ("Exact_Bayesian_POMDP_Tree", run_exact_bayesian_tree_episode, "0 (oracle-model exact joint b(w,s_t) tree)"),
        ("Joint_Bayesian_PF", run_joint_bayesian_pf_episode, "0 (512-particle joint PF + 2-step VoI, nr=0.25)"),
        ("InfoGain_Greedy_Probe", run_infogain_greedy_episode, "0 (joint belief Shannon IG greedy, nr=0.25)"),
        ("Myopic_Greedy", run_myopic_greedy_episode, "0 (myopic raw-obs commit heuristic)"),
        ("Safe_NoOp", run_safe_noop_episode, "0 (always standby_noop safe escalation)"),
    ]
    for name, fn, desc in det_arms:
        ts = time.perf_counter()
        ood_res = [fn(ep) for ep in ood_eps]
        id_res = [fn(ep) for ep in id_eps]
        arms_out[name] = {
            "kind": "external",
            "budget_desc": desc,
            "eval_wall_s": round(time.perf_counter() - ts, 2),
            "ood_summary": summarize_episodes(ood_res),
            "id_summary": summarize_episodes(id_res),
            "ood_episodes": ood_res,
            "id_episodes": id_res,
        }

    sb3_specs = [
        ("SB3_PPO_5k", "PPO", 5000, 101),
        ("SB3_PPO_20k", "PPO", 20000, 102),
        ("SB3_DQN_5k", "DQN", 5000, 201),
        ("SB3_DQN_20k", "DQN", 20000, 202),
    ]
    for name, algo, n_ep, sd in sb3_specs:
        res = train_and_eval_sb3(algo, n_ep, ood_eps, id_eps, seed=sd)
        arms_out[name] = {
            "kind": "external",
            "budget_desc": f"{n_ep} train eps ({res['train_timesteps']} steps, disjoint train topos)",
            "train_timesteps": res["train_timesteps"],
            "train_episodes_observed": res["train_episodes_observed"],
            "train_wall_s": res["train_wall_s"],
            "ood_summary": summarize_episodes(res["ood_episodes"]),
            "id_summary": summarize_episodes(res["id_episodes"]),
            "ood_episodes": res["ood_episodes"],
            "id_episodes": res["id_episodes"],
        }

    doc = {
        "study_id": "study_2b_active_probing",
        "generated_utc": utc_now_iso(),
        "ood_n": len(ood_eps),
        "id_n": len(id_eps),
        "ood_topologies": list(E.OOD_TOPO_KEYS),
        "calibrations": cals,
        "published_unrunnable_refs": list(E.PUBLISHED_UNRUNNABLE_REFS),
        "arms": arms_out,
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    write_strict_json_atomic(out_path, doc, indent=2)
    print(f"Saved {out_path} in {doc['wall_s']:.1f}s", flush=True)
    return doc


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Study 2B active probing non-API baselines.")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    run_all_probing_baselines(out_path=args.out)


if __name__ == "__main__":
    main()
