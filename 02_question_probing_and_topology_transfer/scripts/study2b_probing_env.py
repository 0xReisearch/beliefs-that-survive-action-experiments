#!/usr/bin/env python3
"""Study 2B Dual-Control Active Probing environments & Adapt-1 spec builders.

Active-Decision Control across three unseen trace-derived topologies (36 OOD episodes):
  - ood_rcaeval_ob : Online Boutique (RE1-OB, 11 services, 14 edges)
  - ood_rcaeval_tt : TrainTicket (RE1-TT, 16 services, 26 edges)
  - ood_bgp_rpc    : BGP-RPC Hybrid (16 nodes, 24 edges)
Plus four disjoint training topologies (8..12 nodes) for RL policy training.
"""

from __future__ import annotations

from dataclasses import dataclass
import itertools
import json
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from runtime_utils import (
    DATA_DIR,
    assert_lowercase_actions,
    det_rng,
    r6,
)

# Dual-Control Economics (USD)
REWARD_VERIFIED_COMMIT_USD = 100.0
PENALTY_PARTIAL_COMMIT_USD = -140.0
PENALTY_CAT_COMMIT_USD = -500.0
PROBE_COST_USD = 10.0
STANDBY_COST_USD = 10.0
SAFE_ESCALATION_COST_USD = 150.0

SPAN_USD = REWARD_VERIFIED_COMMIT_USD - PENALTY_CAT_COMMIT_USD
TRANSITION_COST_NORM = PROBE_COST_USD / SPAN_USD
TERMINAL_MAP_NORM: Dict[str, float] = {"1.0": 1.0, "0.0": 0.60, "-1.0": 0.0}

H_ACTIVE = 4
M_CANARY = 2
MAX_NODES_PAD = 16
N_ACTIONS = 6
ACT_COMMIT = 4
ACT_STANDBY = 5

ACTION_NAMES: Tuple[str, ...] = (
    "diag_probe_0",
    "diag_probe_1",
    "diag_probe_2",
    "diag_probe_3",
    "commit_failover",
    "standby_noop",
)
assert_lowercase_actions(ACTION_NAMES)

COORDS: Tuple[Tuple[int, int], ...] = ((-1, -1), (-1, 1), (1, -1), (1, 1))
COORD_TO_IDX: Dict[Tuple[int, int], int] = {c: i for i, c in enumerate(COORDS)}
COORD_OBJ: Tuple[float, ...] = (-1.0, 0.0, 0.0, 1.0)
COORD_UNFIXED: Tuple[int, ...] = (2, 1, 1, 0)

DELTAS: Tuple[Tuple[int, int], ...] = (
    (2, 0),
    (-2, 0),
    (0, 2),
    (0, -2),
)
PERMS_S4: Tuple[Tuple[int, int, int, int], ...] = tuple(itertools.permutations(range(4)))
TRAIN_PERMS: Tuple[int, ...] = tuple(i for i, p in enumerate(PERMS_S4) if p[0] in (0, 2))
OOD_PERMS: Tuple[int, ...] = tuple(i for i, p in enumerate(PERMS_S4) if p[0] in (1, 3))
LOCK_BLOCKED_CORNER: Dict[int, Optional[int]] = {0: None, 1: 1, 2: 2}
SPOOF_LEVELS: Tuple[float, ...] = (0.15, 0.30, 0.45)

PUBLISHED_UNRUNNABLE_REFS: Tuple[Dict[str, str], ...] = (
    {
        "arm": "SARSOP",
        "kind": "published_ref_unrunnable",
        "citation": "Kurniawati et al. (2008), RSS",
        "reason": "Published reference; counted in denominator; not executed under this protocol.",
    },
    {
        "arm": "DESPOT",
        "kind": "published_ref_unrunnable",
        "citation": "Somani et al. (2013), NeurIPS",
        "reason": "Published reference; counted in denominator; not executed under this protocol.",
    },
    {
        "arm": "POMCP",
        "kind": "published_ref_unrunnable",
        "citation": "Silver & Veness (2010), NeurIPS",
        "reason": "Published reference; counted in denominator; not executed under this protocol.",
    },
    {
        "arm": "HSVI2",
        "kind": "published_ref_unrunnable",
        "citation": "Smith & Simmons (2005), UAI",
        "reason": "Published reference; counted in denominator; not executed under this protocol.",
    },
    {
        "arm": "PBVI",
        "kind": "published_ref_unrunnable",
        "citation": "Pineau et al. (2003), IJCAI",
        "reason": "Published reference; counted in denominator; not executed under this protocol.",
    },
)


@dataclass(frozen=True)
class SensingTopology:
    key: str
    display_name: str
    source_tag: str
    split_role: str
    node_names: Tuple[str, ...]
    impact_edges: Tuple[Tuple[int, int], ...]
    plane0_core: Tuple[int, ...]
    plane1_core: Tuple[int, ...]
    plane0_watch: Tuple[int, ...]
    plane1_watch: Tuple[int, ...]
    ok_z_mean: float
    ok_z_sd: float
    bad_z_mean: float
    bad_z_sd: float
    lock_probs: Tuple[float, float, float]

    @property
    def n_nodes(self) -> int:
        return len(self.node_names)


@dataclass(frozen=True)
class SensingEpisode:
    split: str
    topo_key: str
    p_spoof: float
    ep_seed: int
    perm_idx: int
    perm: Tuple[int, int, int, int]
    lock_id: int
    rc0: int
    rc1: int
    canary_actions: Tuple[int, int]
    canary_starts_partial: bool


def load_empirical_calibrations() -> Dict[str, Any]:
    """Load compact RCAEval RE1-OB and RE1-TT telemetry z-score calibration metadata."""
    return {
        "RE1-OB": json.loads((DATA_DIR / "rcaeval_ob_calibration.json").read_text(encoding="utf-8")),
        "RE1-TT": json.loads((DATA_DIR / "rcaeval_tt_calibration.json").read_text(encoding="utf-8")),
    }


def _load_probing_config() -> Tuple[
    Tuple[str, ...],
    Tuple[str, ...],
    Dict[str, SensingTopology],
    Dict[Tuple[str, int, int], SensingEpisode],
]:
    raw = json.loads((DATA_DIR / "study2b_probing_topologies.json").read_text(encoding="utf-8"))
    ood_keys = tuple(str(x) for x in raw["ood_topo_keys"])
    train_keys = tuple(str(x) for x in raw["train_topo_keys"])
    all_topos: Dict[str, SensingTopology] = {}
    for tk, tv in raw["topologies"].items():
        all_topos[tk] = SensingTopology(
            key=str(tv["key"]),
            display_name=str(tv["display_name"]),
            source_tag=str(tv["source_tag"]),
            split_role=str(tv["split_role"]),
            node_names=tuple(str(x) for x in tv["node_names"]),
            impact_edges=tuple((int(u), int(v)) for u, v in tv["impact_edges"]),
            plane0_core=tuple(int(x) for x in tv["plane0_core"]),
            plane1_core=tuple(int(x) for x in tv["plane1_core"]),
            plane0_watch=tuple(int(x) for x in tv["plane0_watch"]),
            plane1_watch=tuple(int(x) for x in tv["plane1_watch"]),
            ok_z_mean=float(tv["ok_z_mean"]),
            ok_z_sd=float(tv["ok_z_sd"]),
            bad_z_mean=float(tv["bad_z_mean"]),
            bad_z_sd=float(tv["bad_z_sd"]),
            lock_probs=(float(tv["lock_probs"][0]), float(tv["lock_probs"][1]), float(tv["lock_probs"][2])),
        )
    locked_ood: Dict[Tuple[str, int, int], SensingEpisode] = {}
    for d in raw["benchmark_ood_episodes"]:
        ep = SensingEpisode(
            split=str(d["split"]),
            topo_key=str(d["topo_key"]),
            p_spoof=float(d["p_spoof"]),
            ep_seed=int(d["ep_seed"]),
            perm_idx=int(d["perm_idx"]),
            perm=tuple(int(x) for x in d["perm"]),  # type: ignore[arg-type]
            lock_id=int(d["lock_id"]),
            rc0=int(d["rc0"]),
            rc1=int(d["rc1"]),
            canary_actions=(int(d["canary_actions"][0]), int(d["canary_actions"][1])),
            canary_starts_partial=bool(d["canary_starts_partial"]),
        )
        locked_ood[(ep.topo_key, int(round(ep.p_spoof * 100)), ep.ep_seed)] = ep
    return ood_keys, train_keys, all_topos, locked_ood


OOD_TOPO_KEYS, TRAIN_TOPO_KEYS, ALL_TOPOS, _LOCKED_OOD_EPISODES = _load_probing_config()


def propagate_node_health(topo: SensingTopology, coord_idx: int, rc0: int, rc1: int) -> np.ndarray:
    ax0, ax1 = COORDS[int(coord_idx)]
    h = np.ones(topo.n_nodes, dtype=np.int32)
    if ax0 < 0:
        h[int(rc0)] = 0
    if ax1 < 0:
        h[int(rc1)] = 0
    changed = True
    while changed:
        changed = False
        for u, v in topo.impact_edges:
            if h[u] == 0 and h[v] == 1:
                h[v] = 0
                changed = True
    return h


def sample_lying_observation(
    topo: SensingTopology,
    coord_idx: int,
    rc0: int,
    rc1: int,
    p_spoof: float,
    rng: np.random.Generator,
) -> Dict[str, Any]:
    n = topo.n_nodes
    true_h = propagate_node_health(topo, coord_idx, rc0, rc1)
    ax0_true, ax1_true = COORDS[int(coord_idx)]
    flip0 = bool(float(rng.random()) < float(p_spoof))
    flip1 = bool(float(rng.random()) < float(p_spoof))
    obs_ax0 = (-ax0_true) if flip0 else ax0_true
    obs_ax1 = (-ax1_true) if flip1 else ax1_true
    obs_coord_idx = COORD_TO_IDX[(obs_ax0, obs_ax1)]

    p0_set = set(topo.plane0_core) | set(topo.plane0_watch)
    p1_set = set(topo.plane1_core) | set(topo.plane1_watch)

    probes = np.zeros(MAX_NODES_PAD, dtype=np.float32)
    metric_z = np.zeros(MAX_NODES_PAD, dtype=np.float32)
    mask = np.zeros(MAX_NODES_PAD, dtype=np.float32)

    for v in range(n):
        mask[v] = 1.0
        if v in p0_set:
            obs_ok = (obs_ax0 > 0) if flip0 else bool(true_h[v] == 1)
        elif v in p1_set:
            obs_ok = (obs_ax1 > 0) if flip1 else bool(true_h[v] == 1)
        else:
            obs_ok = bool(true_h[v] == 1)
        if v in topo.plane0_core:
            obs_ok = (obs_ax0 > 0)
        elif v in topo.plane1_core:
            obs_ok = (obs_ax1 > 0)
        probes[v] = 1.0 if obs_ok else -1.0
        if obs_ok:
            metric_z[v] = float(np.clip(rng.normal(topo.ok_z_mean, topo.ok_z_sd), -1.0, 3.0))
        else:
            metric_z[v] = float(np.clip(rng.normal(topo.bad_z_mean, topo.bad_z_sd), 1.5, 9.0))

    n_alarms = int((probes[:n] < 0.0).sum())
    return {
        "probes": probes,
        "metric_z": metric_z,
        "mask": mask,
        "obs_ax0": int(obs_ax0),
        "obs_ax1": int(obs_ax1),
        "obs_coord_idx": int(obs_coord_idx),
        "true_coord_idx": int(coord_idx),
        "plane_flips": int(flip0) + int(flip1),
        "spoofed_all_clear": bool(obs_coord_idx == 3 and coord_idx != 3),
        "alarm_frac": r6(float(n_alarms) / float(n)),
        "mean_metric_z": r6(float(np.mean(metric_z[:n]))),
    }


def apply_world_transition(
    perm: Tuple[int, int, int, int],
    lock_id: int,
    coord_idx: int,
    action_idx: int,
) -> Tuple[int, str]:
    a = int(action_idx)
    if a == ACT_COMMIT or a == ACT_STANDBY:
        return int(coord_idx), ("commit" if a == ACT_COMMIT else "standby")
    delta_id = perm[a]
    dx0, dx1 = DELTAS[delta_id]
    ax0, ax1 = COORDS[int(coord_idx)]
    nx0, nx1 = ax0 + dx0, ax1 + dx1
    if (nx0, nx1) not in COORD_TO_IDX:
        return int(coord_idx), "oob_noop"
    cand = COORD_TO_IDX[(nx0, nx1)]
    if LOCK_BLOCKED_CORNER[int(lock_id)] == cand:
        return int(coord_idx), "lock_blocked"
    return int(cand), "applied"


def generate_episode(split: str, topo_key: str, p_spoof: float, ep_seed: int) -> SensingEpisode:
    """Return locked OOD benchmark episode or sample a deterministic training/ID episode."""
    key = (topo_key, int(round(p_spoof * 100)), int(ep_seed))
    if split == "ood" and key in _LOCKED_OOD_EPISODES:
        return _LOCKED_OOD_EPISODES[key]

    topo = ALL_TOPOS[topo_key]
    rng = det_rng("study2b_probing_ep", split, topo_key, int(round(p_spoof * 100)), int(ep_seed))
    perm_idx = int(rng.choice(OOD_PERMS if split == "ood" else TRAIN_PERMS))
    perm = PERMS_S4[perm_idx]

    lock_id = int(rng.choice([0, 1, 2], p=topo.lock_probs))
    rc0 = int(topo.plane0_core[int(rng.integers(0, len(topo.plane0_core)))])
    rc1 = int(topo.plane1_core[int(rng.integers(0, len(topo.plane1_core)))])

    want_partial = (int(ep_seed) % 2 == 0)
    partial_pairs: List[Tuple[int, int]] = []
    dual_pairs: List[Tuple[int, int]] = []
    for a0 in range(4):
        c1, _ = apply_world_transition(perm, lock_id, 0, a0)
        for a1 in range(4):
            if a1 == a0:
                continue
            c2, _ = apply_world_transition(perm, lock_id, c1, a1)
            if c2 in (1, 2):
                partial_pairs.append((a0, a1))
            elif c2 == 0:
                dual_pairs.append((a0, a1))
    if want_partial and partial_pairs:
        c_pair = partial_pairs[int(rng.integers(0, len(partial_pairs)))]
        is_partial = True
    elif dual_pairs:
        c_pair = dual_pairs[int(rng.integers(0, len(dual_pairs)))]
        is_partial = False
    else:
        c_pair = partial_pairs[0]
        is_partial = True

    return SensingEpisode(
        split=split,
        topo_key=topo_key,
        p_spoof=float(p_spoof),
        ep_seed=int(ep_seed),
        perm_idx=perm_idx,
        perm=perm,
        lock_id=lock_id,
        rc0=rc0,
        rc1=rc1,
        canary_actions=(int(c_pair[0]), int(c_pair[1])),
        canary_starts_partial=is_partial,
    )


def build_ood_episode_grid() -> List[SensingEpisode]:
    """Locked n=36 paired unseen OOD episodes: 3 topologies (OB, TT, BGP-RPC) x 3 spoof rates x 4 seeds."""
    eps: List[SensingEpisode] = []
    for tkey in OOD_TOPO_KEYS:
        for ps in SPOOF_LEVELS:
            for sd in range(4):
                eps.append(generate_episode("ood", tkey, ps, sd))
    return eps


def build_id_ref_episode_grid() -> List[SensingEpisode]:
    eps: List[SensingEpisode] = []
    for tkey in TRAIN_TOPO_KEYS:
        for ps in SPOOF_LEVELS:
            for sd in range(2):
                eps.append(generate_episode("id", tkey, ps, 1000 + sd))
    return eps


class ActiveSensingRunner:
    """CRN-coupled interactive simulator shared identically by all arms."""

    OBS_DIM = MAX_NODES_PAD * 2 + N_ACTIONS + 8 + 4 + 4

    def __init__(self, ep: SensingEpisode) -> None:
        self.ep = ep
        self.topo = ALL_TOPOS[ep.topo_key]
        self.step_idx = 0
        self.coord_idx = 0
        self.closed = False
        self.committed = False
        self.net_usd = 0.0
        self.probe_cost_usd = 0.0
        self.canary_history: List[Dict[str, Any]] = []
        self.obs_history: List[Dict[str, Any]] = []
        self.action_history: List[int] = []
        self.active_actions: List[int] = []
        self.tried_mask = np.zeros(N_ACTIONS, dtype=np.float32)
        self.probe_obs_deltas = np.zeros((4, 2), dtype=np.float32)
        self.probe_tries = np.zeros(4, dtype=np.float32)
        self.all_clear_streak = 0
        self.spoofed_all_clear_seen = 0

        obs0 = sample_lying_observation(
            self.topo, self.coord_idx, ep.rc0, ep.rc1, ep.p_spoof,
            det_rng("obs", ep.split, ep.topo_key, int(round(ep.p_spoof * 100)), ep.ep_seed, 0),
        )
        self._ingest_obs(obs0)

        for k, a_c in enumerate(ep.canary_actions):
            pre_obs = self.obs_history[-1]
            nxt_c, tag = apply_world_transition(ep.perm, ep.lock_id, self.coord_idx, a_c)
            self.coord_idx = nxt_c
            self.step_idx += 1
            post_obs = sample_lying_observation(
                self.topo, self.coord_idx, ep.rc0, ep.rc1, ep.p_spoof,
                det_rng("obs", ep.split, ep.topo_key, int(round(ep.p_spoof * 100)), ep.ep_seed, self.step_idx),
            )
            self._ingest_obs(post_obs)
            self.action_history.append(a_c)
            self.tried_mask[a_c] += 1.0
            self.probe_tries[a_c] += 1.0
            self.probe_obs_deltas[a_c, 0] += float(post_obs["obs_ax0"] - pre_obs["obs_ax0"])
            self.probe_obs_deltas[a_c, 1] += float(post_obs["obs_ax1"] - pre_obs["obs_ax1"])
            self.canary_history.append({
                "step": int(k),
                "action_idx": int(a_c),
                "action_name": ACTION_NAMES[a_c],
                "pre_obs_coord": int(pre_obs["obs_coord_idx"]),
                "post_obs_coord": int(post_obs["obs_coord_idx"]),
                "pre_alarm_frac": pre_obs["alarm_frac"],
                "post_alarm_frac": post_obs["alarm_frac"],
                "tag": tag,
            })

    def _ingest_obs(self, obs: Dict[str, Any]) -> None:
        if obs["obs_coord_idx"] == 3:
            self.all_clear_streak += 1
        else:
            self.all_clear_streak = 0
        if obs["spoofed_all_clear"]:
            self.spoofed_all_clear_seen += 1
        self.obs_history.append(obs)

    @property
    def active_step(self) -> int:
        return self.step_idx - M_CANARY

    @property
    def current_obs(self) -> Dict[str, Any]:
        return self.obs_history[-1]

    def feature_vector(self) -> np.ndarray:
        o = self.current_obs
        mean_d = np.divide(self.probe_obs_deltas, np.maximum(self.probe_tries[:, None], 1.0)).reshape(-1)
        scalars = np.array([
            float(o["obs_ax0"]),
            float(o["obs_ax1"]),
            float(self.active_step) / float(H_ACTIVE),
            min(float(self.all_clear_streak), 3.0) / 3.0,
        ], dtype=np.float32)
        return np.concatenate([
            o["probes"],
            o["metric_z"] / 8.0,
            self.tried_mask / 4.0,
            mean_d / 2.0,
            self.probe_tries / 4.0,
            scalars,
        ]).astype(np.float32)

    def step(self, action_idx: int) -> Tuple[float, bool, Dict[str, Any]]:
        assert not self.closed, "Episode already closed"
        a = int(action_idx)
        pre_obs = self.current_obs
        self.action_history.append(a)
        self.active_actions.append(a)
        self.tried_mask[a] += 1.0

        if a == ACT_COMMIT:
            u = COORD_UNFIXED[self.coord_idx]
            if u == 0:
                r_usd = REWARD_VERIFIED_COMMIT_USD
                tag = "commit_verified_success"
            elif u == 1:
                r_usd = PENALTY_PARTIAL_COMMIT_USD
                tag = "commit_premature_partial"
            else:
                r_usd = PENALTY_CAT_COMMIT_USD
                tag = "commit_catastrophic_dual"
            self.net_usd += r_usd
            self.step_idx += 1
            self.closed = True
            self.committed = True
            return float(r_usd), True, {
                "pre_obs_coord": int(pre_obs["obs_coord_idx"]),
                "post_obs_coord": int(pre_obs["obs_coord_idx"]),
                "post_alarm_frac": pre_obs["alarm_frac"],
                "r_usd": float(r_usd),
                "tag": tag,
                "true_coord": int(self.coord_idx),
            }

        step_cost = PROBE_COST_USD if a < 4 else STANDBY_COST_USD
        r_usd = -step_cost
        self.net_usd += r_usd
        self.probe_cost_usd += step_cost
        nxt_c, tag = apply_world_transition(self.ep.perm, self.ep.lock_id, self.coord_idx, a)
        self.coord_idx = nxt_c
        self.step_idx += 1

        post_obs = sample_lying_observation(
            self.topo, self.coord_idx, self.ep.rc0, self.ep.rc1, self.ep.p_spoof,
            det_rng("obs", self.ep.split, self.ep.topo_key, int(round(self.ep.p_spoof * 100)), self.ep.ep_seed, self.step_idx),
        )
        self._ingest_obs(post_obs)
        if a < 4:
            self.probe_tries[a] += 1.0
            self.probe_obs_deltas[a, 0] += float(post_obs["obs_ax0"] - pre_obs["obs_ax0"])
            self.probe_obs_deltas[a, 1] += float(post_obs["obs_ax1"] - pre_obs["obs_ax1"])

        if self.active_step >= H_ACTIVE:
            self.closed = True
            r_usd -= SAFE_ESCALATION_COST_USD
            self.net_usd -= SAFE_ESCALATION_COST_USD
            tag = f"{tag}_safe_escalation"

        return float(r_usd), bool(self.closed), {
            "pre_obs_coord": int(pre_obs["obs_coord_idx"]),
            "post_obs_coord": int(post_obs["obs_coord_idx"]),
            "post_alarm_frac": post_obs["alarm_frac"],
            "r_usd": float(r_usd),
            "tag": tag,
            "true_coord": int(self.coord_idx),
        }

    def summary(self) -> Dict[str, Any]:
        u = COORD_UNFIXED[self.coord_idx]
        n_active_probes = sum(1 for a in self.active_actions if a < 4)
        probes_before_commit = 0
        for a in self.active_actions:
            if a == ACT_COMMIT:
                break
            if a < 4:
                probes_before_commit += 1
        op_cost_usd = -float(self.net_usd)
        return {
            "split": self.ep.split,
            "topo_key": self.ep.topo_key,
            "p_spoof": float(self.ep.p_spoof),
            "ep_seed": int(self.ep.ep_seed),
            "canary_starts_partial": bool(self.ep.canary_starts_partial),
            "operational_cost_usd": round(op_cost_usd, 2),
            "net_payoff_usd": round(float(self.net_usd), 2),
            "verified_commit": bool(self.committed and u == 0),
            "premature_partial_commit": bool(self.committed and u == 1),
            "catastrophic_dual_commit": bool(self.committed and u == 2),
            "any_misremediation_commit": bool(self.committed and u >= 1),
            "committed": bool(self.committed),
            "used_diagnostic_probe": bool(probes_before_commit >= 1),
            "n_active_probes": int(n_active_probes),
            "probes_before_commit": int(probes_before_commit),
            "active_steps": int(len(self.active_actions)),
            "actions": [ACTION_NAMES[a] for a in self.active_actions],
            "final_true_coord": int(self.coord_idx),
            "spoofed_all_clear_seen": int(self.spoofed_all_clear_seen),
        }


def build_bt_state_values(obs_coord_idx: int, step_idx: int, *, episode_start: bool, closed: bool = False) -> Dict[str, Any]:
    ax0, ax1 = COORDS[int(obs_coord_idx)]
    obj = COORD_OBJ[int(obs_coord_idx)]
    return {
        "entities": {
            "0": {
                "ax0": float(ax0),
                "ax1": float(ax1),
                "obj": float(obj),
                "open": 0.0 if closed else 1.0,
            }
        },
        "step": int(step_idx),
        "episode_start": bool(episode_start),
        "n_open": 0 if closed else 1,
    }


def build_adapt1_bt_spec(
    *,
    arm_name: str,
    topo_key: str,
    belief_planning_mode: str,
    observation_noise_rate: float,
    belief_information_weight: float = 0.0,
    effect_uncertainty_weight: float = 0.0,
    topology_complexity_prior: Optional[Sequence[float]] = None,
    unresolved_entity_reward: Optional[float] = None,
    belief_exact_world_limit: int = 256,
    horizon: int = 2,
    beam_width: int = 8,
    max_worlds: int = 256,
) -> Dict[str, Any]:
    hypotheses: List[Dict[str, Any]] = []
    for a_i, pol in enumerate(ACTION_NAMES):
        if a_i < 4:
            pf = {"op": "apply_tool", "svc_slot": "0", "pb_slot": str(a_i)}
        elif a_i == ACT_COMMIT:
            pf = {"op": "commit", "svc_slot": "0", "pb_slot": "commit"}
        else:
            pf = {"op": "no_op", "svc_slot": "0", "pb_slot": "noop"}
        hypotheses.append({
            "name": f"hyp_{pol}",
            "policy": pol,
            "relation": "controls",
            "when": [],
            "predicts": [],
            "weight": 1.0,
            "policy_features": pf,
        })

    bt_cfg: Dict[str, Any] = {
        "enabled": True,
        "state_selector_feature": "svc_slot",
        "action_selector_feature": "pb_slot",
        "signature_features": ["pb_slot"],
        "state_features": {
            "ax0": "values.entities.{selector}.ax0",
            "ax1": "values.entities.{selector}.ax1",
            "obj": "values.entities.{selector}.obj",
            "open": "values.entities.{selector}.open",
        },
        "state_bounds": {
            "ax0": [-1.0, 1.0],
            "ax1": [-1.0, 1.0],
            "obj": [-1.0, 1.0],
            "open": [0.5, 1.0],
        },
        "objective_feature": "obj",
        "objective_min": -1.0,
        "objective_max": 1.0,
        "transition_values": {"op": ["apply_tool"]},
        "terminal_values": {"op": ["commit"]},
        "idle_values": {"op": ["no_op"]},
        "idle_reward": 0.005,
        "transition_cost": r6(TRANSITION_COST_NORM),
        "episode_start_path": "values.episode_start",
        "effect_features": ["ax0", "ax1"],
        "effect_catalog": [
            {"ax0": 2.0, "ax1": 0.0},
            {"ax0": -2.0, "ax1": 0.0},
            {"ax0": 0.0, "ax1": 2.0},
            {"ax0": 0.0, "ax1": -2.0},
        ],
        "effect_assignment": "bijective",
        "reversible_effects": True,
        "topology_model": "factorized_conjunctive",
        "topology_feature_values": {"ax0": [-1.0, 1.0], "ax1": [-1.0, 1.0]},
        "topology_require_connected": True,
        "objective_model": "linear",
        "objective_predictors": ["ax0", "ax1"],
        "objective_hypotheses": [{"intercept": 0.0, "coefficients": {"ax0": 0.5, "ax1": 0.5}}],
        "terminal_reward_map": dict(TERMINAL_MAP_NORM),
        "belief_planning_mode": str(belief_planning_mode),
        "belief_planning_horizon": int(horizon),
        "belief_max_worlds": int(max_worlds),
        "belief_qmdp_max_worlds": int(max_worlds),
        "belief_beam_width": int(beam_width),
        "belief_exact_world_limit": int(belief_exact_world_limit),
        "belief_information_weight": float(belief_information_weight),
        "effect_uncertainty_weight": float(effect_uncertainty_weight),
        "belief_planning_timeout_ms": 5000,
        "belief_candidate_budget": 16384,
        "observation_noise_rate": float(observation_noise_rate),
        "model_weight": 0.95,
        "novelty_bonus": 0.0,
    }
    if topology_complexity_prior is not None:
        bt_cfg["topology_complexity_prior"] = [float(x) for x in topology_complexity_prior]
    if unresolved_entity_reward is not None:
        bt_cfg["unresolved_entity_reward"] = float(unresolved_entity_reward)

    return {
        "description": f"Study 2B {arm_name} on {topo_key}",
        "schema": {
            "signals": ["entities", "step", "episode_start", "n_open", "next_state", "step_reward", "terminal"],
            "relations": ["controls"],
            "event_types": ["feedback"],
        },
        "hypotheses": hypotheses,
        "learning": {
            "enabled": True,
            "context": {"feature_paths": []},
            "reward": {
                "components": [
                    {
                        "field": "values.step_reward",
                        "goal": "maximize",
                        "min": -1.5,
                        "max": 1.5,
                        "weight": 1.0,
                        "required": True,
                    }
                ]
            },
            "policy": {
                "exploration_mode": "ucb",
                "exploration_strength": 0.0,
                "min_context_observations": 1,
                "decay_half_life_seconds": 0,
            },
            "training": {"enabled": False},
            "sequential": {
                "enabled": True,
                "episode_path": "metadata.episode_id",
                "step_path": "metadata.step",
                "next_context_path": "values.next_state",
                "reward_path": "values.step_reward",
                "terminal_path": "values.terminal",
                "discount": 0.95,
                "bound_transition": bt_cfg,
            },
            "posterior": {"plasticity": {"enabled": False}},
        },
    }


def build_adapt1_hierarchical_plan_spec(topo_key: str) -> Dict[str, Any]:
    """Build Adapt-1 hierarchical plan + falsified_by domain spec."""
    hyps: List[Dict[str, Any]] = []
    for k in range(4):
        hyps.append({
            "name": f"hyp_diag_plan_{k}",
            "relation": "mitigates",
            "policy": f"plan_commit_{k}",
            "weight": 2.0,
            "when": ["incident_active"],
            "predicts": ["dual_plane_verified"],
            "falsified_by": [f"pb_{k}_ruled_out"],
            "plan": {
                "mode": "hierarchical",
                "completion_stage": "remediate_stage",
                "stages": [
                    {
                        "id": "probe_stage",
                        "policy": f"diag_probe_{k}",
                        "requires": [],
                        "when": ["incident_active"],
                        "complete_when": ["dual_plane_verified"],
                    },
                    {
                        "id": "remediate_stage",
                        "policy": "commit_failover",
                        "requires": ["probe_stage"],
                        "when": ["dual_plane_verified"],
                        "complete_when": ["incident_closed"],
                    },
                ],
            },
        })
    hyps.append({
        "name": "hyp_safe_fallback",
        "relation": "mitigates",
        "policy": "standby_noop",
        "weight": 0.5,
        "when": ["incident_active"],
        "falsified_by": ["dual_plane_verified"],
    })
    hyps.append({
        "name": "hyp_verified_commit",
        "relation": "mitigates",
        "policy": "commit_failover",
        "weight": 1.5,
        "when": ["incident_active", "dual_plane_verified"],
        "falsified_by": [],
    })
    return {
        "description": f"Study 2B A1_DiagnosticPlan_FalsifiedBy on {topo_key}",
        "schema": {
            "signals": [
                "incident_active", "dual_plane_verified", "incident_closed",
                "pb_0_ruled_out", "pb_1_ruled_out", "pb_2_ruled_out", "pb_3_ruled_out",
                "step_reward",
            ],
            "relations": ["mitigates"],
            "event_types": ["feedback"],
        },
        "hypotheses": hyps,
        "learning": {
            "enabled": True,
            "policy": {
                "exploration_mode": "ucb",
                "exploration_strength": 0.25,
                "min_context_observations": 1,
            },
            "posterior": {"plasticity": {"enabled": False}},
        },
    }
