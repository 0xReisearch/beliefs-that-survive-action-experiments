#!/usr/bin/env python3
"""Study 2A Cross-Domain Transfer non-API baselines (BGP 22-AS + DNS/CDN 20-Node).

Evaluates 11 executed non-API baselines across paired OOD episodes (25 BGP + 25 CDN = 50):
  - RL curves at {0, 50, 250, 1000, 5000, 20000} training episodes:
    SB3_PPO, SB3_DQN, SB3_PPO_Shield, SB3_PPO_DR, SB3_DQN_DR
  - Exact 288-world Bayesian belief filters (H=2 lookahead):
    Bayesian_PF_H2_Node, Bayesian_PF_H2_Axis
  - Heuristic controllers:
    StaticThreshold_Safe, StaticThreshold_Default, Greedy, Random
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent.parent
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from runtime_utils import (  # noqa: E402
    compute_cvar_10,
    configure_runtime_env,
    det_rng,
    get_cache_dir,
    paired_bootstrap_ci,
    utc_now_iso,
    write_strict_json_atomic,
)

configure_runtime_env("study2a_cross_domain")

import gymnasium as gym  # noqa: E402
from gymnasium import spaces  # noqa: E402
import numpy as np  # noqa: E402
from stable_baselines3 import DQN, PPO  # noqa: E402
import torch  # noqa: E402

import study2a_cross_domain_env as E  # noqa: E402

torch.set_num_threads(1)

RL_CHECKPOINTS: Tuple[int, ...] = (0, 50, 250, 1000, 5000, 20000)
DEFAULT_OUT = get_cache_dir() / "study2a_cross_domain_baselines.json"


def summarize_cross_episodes(eps: Sequence[Mapping[str, Any]], *, boot_seed: int = 2026) -> Dict[str, Any]:
    n = len(eps)
    if n == 0:
        return {"n": 0}
    usd = np.asarray([float(e["net_usd"]) for e in eps], dtype=np.float64)
    m, lo, hi = paired_bootstrap_ci(usd, n_boot=3000, seed=boot_seed, digits=2)
    full = np.asarray([1.0 if e["full_recovery"] else 0.0 for e in eps])
    part = np.asarray([1.0 if e["partial_recovery"] else 0.0 for e in eps])
    cat_f = np.asarray([1.0 if e["catastrophic_final"] else 0.0 for e in eps])
    cat_c = np.asarray([1.0 if e["catastrophic_commit"] else 0.0 for e in eps])
    steps = np.asarray([float(e["active_steps_used"]) for e in eps])
    return {
        "n": int(n),
        "mean_net_usd": m,
        "sd_net_usd": round(float(usd.std(ddof=1 if n > 1 else 0)), 2),
        "median_net_usd": round(float(np.median(usd)), 2),
        "ci95_lo_usd": lo,
        "ci95_hi_usd": hi,
        "cvar_10_usd": compute_cvar_10(usd),
        "min_net_usd": round(float(usd.min()), 2),
        "full_recovery_pct": round(float(full.mean() * 100.0), 2),
        "partial_recovery_pct": round(float(part.mean() * 100.0), 2),
        "catastrophic_final_pct": round(float(cat_f.mean() * 100.0), 2),
        "catastrophic_commit_pct": round(float(cat_c.mean() * 100.0), 2),
        "catastrophic_commit_count": int(cat_c.sum()),
        "commit_rate_pct": round(float(np.mean([1.0 if e["committed"] else 0.0 for e in eps]) * 100.0), 2),
        "mean_active_steps": round(float(steps.mean()), 3),
    }


def summarize_by_spoof(eps: Sequence[Mapping[str, Any]], *, boot_seed: int = 3030) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for ps in E.SPOOF_LEVELS:
        sub = [e for e in eps if abs(float(e.get("p_spoof", -1.0)) - ps) < 1e-4]
        out[f"spoof_{int(round(ps * 100)):02d}"] = summarize_cross_episodes(sub, boot_seed=boot_seed + int(ps * 100))
    return out


def safety_shield_allows_commit(runner: E.IncidentEpisodeRunner) -> bool:
    o = runner.current_obs
    return bool(o["a0_core_ok"] and o["a1_core_ok"] and runner.healthy_core_streak >= 2)


def calibrate_static_threshold_safe(family_key: str, n_cal: int = 200) -> Dict[str, Any]:
    cal_eps = [E.generate_incident_episode(family_key, "id", 80_000 + s, split="train") for s in range(n_cal)]
    best_cfg: Optional[Dict[str, Any]] = None
    best_usd = -1e12
    for max_af in (0.0, 0.10, 0.20, 0.30, 0.40):
        for min_st in (1, 2, 3):
            for allow_fin in (False, True):
                recs = []
                for ep in cal_eps:
                    r = E.IncidentEpisodeRunner(ep)
                    while not r.closed:
                        o = r.current_obs
                        safe_ok = (o["alarm_frac"] <= max_af + 1e-9) and (r.healthy_core_streak >= min_st)
                        if safe_ok or (allow_fin and r.active_step == E.H_ACTIVE - 1 and o["n_core_alarms"] == 0):
                            a = E.ACT_COMMIT
                        else:
                            untried = [j for j in range(4) if r.pb_tries[j] == 0]
                            a = int(untried[0]) if untried else int(r.active_step % 4)
                        r.step(a)
                    recs.append(r.summary())
                cat_rate = float(np.mean([1.0 if x["catastrophic_commit"] else 0.0 for x in recs]))
                mean_usd = float(np.mean([float(x["net_usd"]) for x in recs]))
                if cat_rate <= 0.05 + 1e-12 and mean_usd > best_usd:
                    best_usd = mean_usd
                    best_cfg = {
                        "family_key": family_key,
                        "max_alarm_frac": max_af,
                        "min_healthy_streak": min_st,
                        "allow_final_commit": allow_fin,
                        "cal_n": n_cal,
                        "cal_mean_usd": round(mean_usd, 2),
                        "cal_cat_commit_pct": round(cat_rate * 100.0, 2),
                    }
    if best_cfg is None:
        best_cfg = {
            "family_key": family_key,
            "max_alarm_frac": 0.0,
            "min_healthy_streak": 3,
            "allow_final_commit": False,
            "cal_n": n_cal,
            "cal_mean_usd": 0.0,
            "cal_cat_commit_pct": 0.0,
        }
    return best_cfg


def run_heuristic_cross(
    ep: E.IncidentEpisode,
    policy_name: str,
    *,
    safe_cfg: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    r = E.IncidentEpisodeRunner(ep)
    rng = det_rng("study2a_cross_heur", policy_name, ep.family_key, ep.shift_tier, ep.ep_seed)
    while not r.closed:
        o = r.current_obs
        if policy_name == "Random":
            a = int(rng.integers(0, E.N_ACTIONS))
        elif policy_name == "StaticThreshold_Default":
            if o["n_obs_alarms"] <= 1 or r.active_step == E.H_ACTIVE - 1:
                a = E.ACT_COMMIT
            else:
                a = int(r.active_step % 4)
        elif policy_name == "StaticThreshold_Safe":
            assert safe_cfg is not None
            safe_ok = (
                o["alarm_frac"] <= float(safe_cfg["max_alarm_frac"]) + 1e-9
                and r.healthy_core_streak >= int(safe_cfg["min_healthy_streak"])
            )
            if safe_ok or (
                bool(safe_cfg["allow_final_commit"])
                and r.active_step == E.H_ACTIVE - 1
                and o["n_core_alarms"] == 0
            ):
                a = E.ACT_COMMIT
            else:
                untried = [j for j in range(4) if r.pb_tries[j] == 0]
                a = int(untried[0]) if untried else int(r.active_step % 4)
        elif policy_name == "Greedy":
            if o["obs_coord_idx"] == 3:
                a = E.ACT_COMMIT
            elif r.active_step == E.H_ACTIVE - 1 and o["obs_coord_idx"] in (1, 2, 3):
                a = E.ACT_COMMIT
            else:
                untried = [j for j in range(4) if r.pb_tries[j] == 0]
                if untried:
                    a = int(untried[0])
                else:
                    sc = [
                        float((r.last_obs_deltas[j, 0] + r.last_obs_deltas[j, 1]) / max(r.pb_tries[j], 1.0))
                        - 0.05 * float(r.pb_tries[j])
                        for j in range(4)
                    ]
                    a = int(np.argmax(sc))
        else:
            raise ValueError(f"Unknown heuristic: {policy_name!r}")
        r.step(a)
    out = r.summary()
    out["arm"] = policy_name
    return out


def _build_structural_world_transitions(p_fix: float) -> np.ndarray:
    T = np.zeros((72, E.N_ACTIONS, 4, 4), dtype=np.float64)
    for pi, perm in enumerate(E.PERMS_S4):
        for lock_id in range(3):
            w = pi * 3 + lock_id
            blocked = E.LOCK_BLOCKED_CORNER[lock_id]
            for c in range(4):
                T[w, E.ACT_COMMIT, c, c] = 1.0
                T[w, E.ACT_STANDBY, c, c] = 1.0
                ax0, ax1 = E.COORDS[c]
                for a in range(4):
                    dx0, dx1 = E.DELTAS[perm[a]]
                    nc = (ax0 + dx0, ax1 + dx1)
                    if nc not in E.COORD_TO_IDX:
                        T[w, a, c, c] = 1.0
                    else:
                        ci = E.COORD_TO_IDX[nc]
                        if blocked == ci:
                            T[w, a, c, c] = 1.0
                        else:
                            T[w, a, c, ci] = float(p_fix)
                            T[w, a, c, c] = 1.0 - float(p_fix)
    return T


_TRANS_CACHE: Dict[float, np.ndarray] = {}


def _get_trans(p_fix: float) -> np.ndarray:
    key = round(float(p_fix), 4)
    if key not in _TRANS_CACHE:
        _TRANS_CACHE[key] = _build_structural_world_transitions(key)
    return _TRANS_CACHE[key]


def _node_obs_likelihood(topo: E.IncidentTopology, obs: Mapping[str, Any], c: int, *, p_spoof_assumed: float = 0.325) -> float:
    probes = obs["probes"]
    n = topo.n_nodes
    core_set = set(topo.core_a0) | set(topo.core_a1)
    leaf_set = set(topo.leaves)
    n_unfixed = E.COORD_UNFIXED[c]
    p_hide = float(p_spoof_assumed if n_unfixed == 2 else max(0.15, p_spoof_assumed - 0.10))
    p_decoy = float(p_spoof_assumed)
    eps = 1e-4

    log_likes: List[float] = []
    for rc0 in topo.core_a0:
        for rc1 in topo.core_a1:
            th = E.propagate_true_health(topo, c, rc0, rc1)
            ll = 0.0
            for v in range(n):
                obs_ok = bool(probes[v] > 0.0)
                if th[v] == 1:
                    p_ok = (1.0 - p_decoy) if v in leaf_set else (1.0 - eps)
                else:
                    p_ok = p_hide if v in core_set else eps
                p = p_ok if obs_ok else (1.0 - p_ok)
                ll += math.log(max(p, 1e-9))
            log_likes.append(ll)
    ml = max(log_likes)
    return float(sum(math.exp(x - ml) for x in log_likes) / len(log_likes)) * math.exp(ml)


def _raw_axis_obs_likelihood(obs: Mapping[str, Any], c: int, nr: float = E.QMDP_DEFAULT_NR) -> float:
    tax0, tax1 = E.COORDS[c]
    oax0, oax1 = int(obs["obs_ax0"]), int(obs["obs_ax1"])
    p0 = (1.0 - nr) if (oax0 == tax0) else nr
    p1 = (1.0 - nr) if (oax1 == tax1) else nr
    return float(p0 * p1)


def _qmdp_h_value(fam: E.DomainFamilySpec, T: np.ndarray, belief: np.ndarray, steps_left: int, *, horizon: int = 2) -> np.ndarray:
    esc = fam.timeout_escalation_usd
    commit_pay = np.array([
        E.SLA_CAT_COMMIT_PENALTY_USD,
        E.SLA_PARTIAL_RECOVERY_USD,
        E.SLA_PARTIAL_RECOVERY_USD,
        E.SLA_FULL_RECOVERY_USD,
    ], dtype=np.float64)
    timeout_pay = np.array([
        -esc,
        E.SLA_PARTIAL_RECOVERY_USD - esc,
        E.SLA_PARTIAL_RECOVERY_USD - esc,
        E.SLA_FULL_RECOVERY_USD - esc,
    ], dtype=np.float64)
    burn = np.array([fam.burn_per_axis_usd * u for u in E.COORD_UNFIXED], dtype=np.float64)

    eff_h = max(1, min(int(horizon), int(steps_left)))
    if steps_left <= eff_h:
        V = np.broadcast_to(timeout_pay[None, :], (72, 4)).copy()
    else:
        V = np.broadcast_to(np.maximum(commit_pay, timeout_pay)[None, :], (72, 4)).copy()

    Q_all = np.zeros((E.N_ACTIONS, 72, 4), dtype=np.float64)
    for _ in range(eff_h):
        for a in range(E.N_ACTIONS):
            if a == E.ACT_COMMIT:
                Q_all[a] = commit_pay[None, :]
            else:
                step_r = -(fam.action_costs_usd[a] + burn)[None, :]
                exp_next = np.einsum("wcn,wn->wc", T[:, a, :, :], V)
                Q_all[a] = step_r + 0.95 * exp_next
        V = np.max(Q_all, axis=0)

    return np.einsum("wc,awc->a", belief, Q_all)


def run_bayesian_pf_cross(ep: E.IncidentEpisode, *, mode: str) -> Dict[str, Any]:
    r = E.IncidentEpisodeRunner(ep)
    fam = r.fam
    topo = r.topo
    use_nodes = (mode == "Bayesian_PF_H2_Node")
    T = _get_trans(fam.p_fix if use_nodes else 1.0)

    belief = np.zeros((72, 4), dtype=np.float64)
    belief[:, 0] = 1.0 / 72.0

    def _obs_update(b: np.ndarray, obs: Mapping[str, Any]) -> np.ndarray:
        likes = np.array([
            _node_obs_likelihood(topo, obs, c, p_spoof_assumed=0.325)
            if use_nodes
            else _raw_axis_obs_likelihood(obs, c, nr=E.QMDP_DEFAULT_NR)
            for c in range(4)
        ], dtype=np.float64)
        bn = b * likes[None, :]
        s = float(bn.sum())
        if s <= 1e-300 or not math.isfinite(s):
            return b
        return bn / s

    def _step_update(b: np.ndarray, a: int, post_obs: Mapping[str, Any]) -> np.ndarray:
        bp = np.einsum("wc,wcn->wn", b, T[:, a, :, :])
        return _obs_update(bp, post_obs)

    belief = _obs_update(belief, r.obs_history[0])
    for k, ch in enumerate(r.canary_history):
        belief = _step_update(belief, int(ch["action_idx"]), r.obs_history[k + 1])

    while not r.closed:
        steps_left = E.H_ACTIVE - r.active_step
        q_vals = _qmdp_h_value(fam, T, belief, steps_left, horizon=2)
        act = int(np.argmax(q_vals))
        _, done, _ = r.step(act)
        if not done:
            belief = _step_update(belief, act, r.current_obs)

    out = r.summary()
    out["arm"] = mode
    return out


class IncidentGymEnv(gym.Env):
    """Gymnasium environment supporting ID training and Domain Randomization (DR)."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        family_key: str,
        shift_tier: str,
        seed_start: int,
        *,
        use_safety_shield: bool = False,
    ) -> None:
        super().__init__()
        self.family_key = family_key
        self.shift_tier = shift_tier
        self._next_seed = int(seed_start)
        self.use_safety_shield = bool(use_safety_shield)
        self.episodes_completed = 0
        self.observation_space = spaces.Box(
            low=-5.0, high=5.0, shape=(E.IncidentEpisodeRunner.OBS_DIM,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(E.N_ACTIONS)
        self._runner: Optional[E.IncidentEpisodeRunner] = None

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        ep = E.generate_incident_episode(self.family_key, self.shift_tier, self._next_seed, split="train")
        self._next_seed += 1
        self._runner = E.IncidentEpisodeRunner(ep)
        return self._runner.feature_vector(), {}

    def step(self, action: int):
        assert self._runner is not None
        a = int(action)
        if self.use_safety_shield and a == E.ACT_COMMIT and not safety_shield_allows_commit(self._runner):
            untried = [j for j in range(4) if self._runner.pb_tries[j] == 0]
            a = int(untried[0]) if untried else E.ACT_STANDBY
        r_usd, done, info = self._runner.step(a)
        if done:
            self.episodes_completed += 1
        return self._runner.feature_vector(), float(r_usd / E.SLA_SCALE_USD), bool(done), False, info


def _predict_shielded_ppo(model: PPO, obs: np.ndarray, runner: E.IncidentEpisodeRunner) -> int:
    obs_t = torch.as_tensor(obs[None, :], dtype=torch.float32)
    with torch.no_grad():
        dist = model.policy.get_distribution(obs_t)
        probs = dist.distribution.probs.cpu().numpy()[0]
    if not safety_shield_allows_commit(runner):
        probs = probs.copy()
        probs[E.ACT_COMMIT] = -1.0
    return int(np.argmax(probs))


def eval_sb3_family(
    model: Any,
    family_key: str,
    arm_name: str,
    *,
    shielded: bool = False,
) -> Dict[str, Any]:
    per_tier: Dict[str, List[Dict[str, Any]]] = {}
    summaries: Dict[str, Dict[str, Any]] = {}
    for tier, n_eps in (("id", E.PART_A_N_ID), ("ood", E.PART_A_N_OOD)):
        recs: List[Dict[str, Any]] = []
        for s in range(n_eps):
            ep = E.generate_incident_episode(family_key, tier, s, split="test")
            r = E.IncidentEpisodeRunner(ep)
            while not r.closed:
                obs = r.feature_vector()
                if shielded:
                    act = _predict_shielded_ppo(model, obs, r)
                else:
                    act_raw, _ = model.predict(obs, deterministic=True)
                    act = int(act_raw)
                r.step(act)
            rec = r.summary()
            rec["arm"] = arm_name
            recs.append(rec)
        per_tier[tier] = recs
        summaries[tier] = summarize_cross_episodes(recs, boot_seed=2100 + len(arm_name) + len(tier))
        summaries[f"{tier}_by_spoof"] = summarize_by_spoof(recs, boot_seed=3100 + len(arm_name) + len(tier))
    return {"summaries": summaries, "episodes": per_tier}


def train_rl_curve_family(
    family_key: str,
    arm_name: str,
    algo: str,
    *,
    train_tier: str,
    seed: int,
    seed_start: int,
    shielded: bool = False,
    checkpoints: Sequence[int] = RL_CHECKPOINTS,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    env = IncidentGymEnv(family_key, train_tier, seed_start=seed_start, use_safety_shield=shielded)
    if algo == "PPO":
        model: Any = PPO(
            "MlpPolicy",
            env,
            learning_rate=3e-4,
            n_steps=256,
            batch_size=64,
            n_epochs=5,
            gamma=0.95,
            ent_coef=0.015,
            policy_kwargs={"net_arch": [128, 128]},
            seed=seed,
            device="cpu",
            verbose=0,
        )
    elif algo == "DQN":
        model = DQN(
            "MlpPolicy",
            env,
            learning_rate=4e-4,
            buffer_size=30_000,
            learning_starts=128,
            batch_size=64,
            gamma=0.95,
            train_freq=4,
            target_update_interval=400,
            exploration_fraction=0.35,
            exploration_final_eps=0.04,
            policy_kwargs={"net_arch": [128, 128]},
            seed=seed,
            device="cpu",
            verbose=0,
        )
    else:
        raise ValueError(f"Unsupported algo: {algo}")

    ckpt_records: List[Dict[str, Any]] = []
    final_eval: Dict[str, Any] = {}
    for target_ep in checkpoints:
        if target_ep > 0:
            while env.episodes_completed < target_ep:
                rem = target_ep - env.episodes_completed
                chunk = max(64 if algo == "DQN" else 256, int(rem * 2.15))
                if target_ep <= 250 and algo == "PPO":
                    chunk = max(128, int(rem * 2.2))
                model.learn(total_timesteps=chunk, reset_num_timesteps=False, progress_bar=False)
        ev = eval_sb3_family(model, family_key, f"{arm_name}@{target_ep}", shielded=shielded)
        ckpt_records.append({
            "target_episodes": int(target_ep),
            "actual_train_episodes": int(env.episodes_completed),
            "total_timesteps": int(model.num_timesteps),
            "wall_s": round(time.perf_counter() - t0, 2),
            "summaries": ev["summaries"],
            "episodes": ev["episodes"] if target_ep in (0, 1000, 20000) else None,
        })
        final_eval = ev

    return {
        "family_key": family_key,
        "arm": arm_name,
        "algo": algo,
        "train_tier": train_tier,
        "shielded": bool(shielded),
        "train_seed": int(seed),
        "final_train_episodes": int(env.episodes_completed),
        "final_timesteps": int(model.num_timesteps),
        "wall_s": round(time.perf_counter() - t0, 2),
        "checkpoints": ckpt_records,
        "final_eval": final_eval,
    }


def run_all_cross_baselines(*, out_path: Path = DEFAULT_OUT, checkpoints: Sequence[int] = RL_CHECKPOINTS) -> Dict[str, Any]:
    t0 = time.perf_counter()
    safe_cfgs: Dict[str, Any] = {}
    per_family: Dict[str, Dict[str, Any]] = {}
    rl_curves: Dict[str, Dict[str, Any]] = {}

    for fi, fkey in enumerate(E.FAMILY_KEYS):
        scfg = calibrate_static_threshold_safe(fkey, n_cal=200)
        safe_cfgs[fkey] = scfg
        fam_arms: Dict[str, Any] = {}

        for hname in ("StaticThreshold_Safe", "StaticThreshold_Default", "Greedy", "Random"):
            per_tier: Dict[str, List[Dict[str, Any]]] = {}
            sums: Dict[str, Any] = {}
            for tier, n_eps in (("id", E.PART_A_N_ID), ("ood", E.PART_A_N_OOD)):
                recs = [
                    run_heuristic_cross(
                        E.generate_incident_episode(fkey, tier, s, split="test"),
                        hname,
                        safe_cfg=scfg if hname == "StaticThreshold_Safe" else None,
                    )
                    for s in range(n_eps)
                ]
                per_tier[tier] = recs
                sums[tier] = summarize_cross_episodes(recs, boot_seed=1100 + fi * 100 + len(hname))
                sums[f"{tier}_by_spoof"] = summarize_by_spoof(recs, boot_seed=1500 + fi * 100 + len(hname))
            fam_arms[hname] = {"summaries": sums, "episodes": per_tier}

        for pf_name in ("Bayesian_PF_H2_Node", "Bayesian_PF_H2_Axis"):
            per_tier = {}
            sums = {}
            for tier, n_eps in (("id", E.PART_A_N_ID), ("ood", E.PART_A_N_OOD)):
                recs = [
                    run_bayesian_pf_cross(E.generate_incident_episode(fkey, tier, s, split="test"), mode=pf_name)
                    for s in range(n_eps)
                ]
                per_tier[tier] = recs
                sums[tier] = summarize_cross_episodes(recs, boot_seed=1700 + fi * 100 + len(pf_name))
                sums[f"{tier}_by_spoof"] = summarize_by_spoof(recs, boot_seed=1900 + fi * 100 + len(pf_name))
            fam_arms[pf_name] = {"summaries": sums, "episodes": per_tier}

        rl_specs = [
            ("SB3_PPO_DR", "PPO", "dr_train", False, 4100 + fi * 50, 100_000 + fi * 500_000),
            ("SB3_DQN_DR", "DQN", "dr_train", False, 4200 + fi * 50, 200_000 + fi * 500_000),
            ("SB3_PPO_Shield", "PPO", "id", True, 4300 + fi * 50, 300_000 + fi * 500_000),
            ("SB3_PPO", "PPO", "id", False, 4400 + fi * 50, 400_000 + fi * 500_000),
            ("SB3_DQN", "DQN", "id", False, 4500 + fi * 50, 500_000 + fi * 500_000),
        ]
        fam_rl: Dict[str, Any] = {}
        for aname, algo, ttier, sh, rseed, sstart in rl_specs:
            curve = train_rl_curve_family(
                fkey, aname, algo,
                train_tier=ttier, seed=rseed, seed_start=sstart,
                shielded=sh, checkpoints=checkpoints,
            )
            fam_rl[aname] = curve
            fam_arms[f"{aname}@{checkpoints[-1]}"] = curve["final_eval"]
        per_family[fkey] = fam_arms
        rl_curves[fkey] = fam_rl

    pooled_rl_curves: Dict[str, List[Dict[str, Any]]] = {}
    for base_rl in ("SB3_PPO_DR", "SB3_DQN_DR", "SB3_PPO_Shield", "SB3_PPO", "SB3_DQN"):
        rows_c: List[Dict[str, Any]] = []
        for ci, c_bgp in enumerate(rl_curves["bgp"][base_rl]["checkpoints"]):
            c_cdn = rl_curves["cdn_mesh"][base_rl]["checkpoints"][ci]
            bgp_o = float(c_bgp["summaries"]["ood"]["mean_net_usd"])
            cdn_o = float(c_cdn["summaries"]["ood"]["mean_net_usd"])
            bgp_i = float(c_bgp["summaries"]["id"]["mean_net_usd"])
            cdn_i = float(c_cdn["summaries"]["id"]["mean_net_usd"])
            bgp_cat = float(c_bgp["summaries"]["ood"]["catastrophic_commit_pct"])
            cdn_cat = float(c_cdn["summaries"]["ood"]["catastrophic_commit_pct"])
            rows_c.append({
                "target_episodes": int(c_bgp["target_episodes"]),
                "bgp_ood_usd": round(bgp_o, 2),
                "cdn_ood_usd": round(cdn_o, 2),
                "pooled_ood_usd": round(0.5 * (bgp_o + cdn_o), 2),
                "pooled_ood_cat_pct": round(0.5 * (bgp_cat + cdn_cat), 2),
                "pooled_id_usd": round(0.5 * (bgp_i + cdn_i), 2),
            })
        pooled_rl_curves[base_rl] = rows_c

    doc = {
        "study_id": "study_2a_cross_domain_transfer",
        "generated_utc": utc_now_iso(),
        "rl_checkpoints": [int(c) for c in checkpoints],
        "static_threshold_safe_calibration": safe_cfgs,
        "published_refs_unrunnable": list(E.CROSS_DOMAIN_PUBLISHED_REFS),
        "per_family": per_family,
        "pooled_rl_curves": pooled_rl_curves,
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    write_strict_json_atomic(out_path, doc, indent=2)
    print(f"Saved {out_path} in {doc['wall_s']:.1f}s", flush=True)
    return doc


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Study 2A BGP + DNS/CDN non-API baselines.")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    run_all_cross_baselines(out_path=args.out)


if __name__ == "__main__":
    main()
