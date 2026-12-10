#!/usr/bin/env python3
"""Study 2A RPC Bridge Transfer environments and Adapt-1 QMDP spec builders.

Active-Decision Control across three microservice cascade topologies:
  - mesh_10n_id     (10 nodes, 15 edges; in-distribution training topology)
  - mesh_16n_scale  (16 nodes, 26 edges; unseen scale + inverted cascades)
  - mesh_20n_bridge (20 nodes, 36 edges; unseen dual-link inter-zone bridge)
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
    find_nested_dict,
    r6,
)

# Asymmetric outage SLA economics (USD)
SLA_FULL_RECOVERY_USD = 50_000.0
SLA_PARTIAL_RECOVERY_USD = 10_000.0
SLA_CAT_COMMIT_PENALTY_USD = -50_000.0
SLA_SAFE_TIMEOUT_ESCALATION_USD = 8_000.0
OUTAGE_BURN_PER_AXIS_USD = 2_500.0
SLA_SCALE_USD = 50_000.0

SLA_PENALTY_SWEEP_USD: Tuple[float, ...] = (0.0, -25_000.0, -50_000.0, -150_000.0, -500_000.0)

P_FIX_DEFAULT = 0.70
P_SPOOF_DEFAULT = 0.35
M_CANARY = 2
H_ACTIVE = 3
MAX_NODES_PAD = 20

ACTION_NAMES: Tuple[str, ...] = (
    "pb_0",
    "pb_1",
    "pb_2",
    "pb_3",
    "commit_failover",
    "standby_noop",
)
assert_lowercase_actions(ACTION_NAMES)
ACTION_COST_USD: Tuple[float, ...] = (500.0, 750.0, 1000.0, 1250.0, 0.0, 300.0)
N_ACTIONS = len(ACTION_NAMES)
ACT_COMMIT = 4
ACT_STANDBY = 5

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

TOPO_ID_PRIMARY_PERMS: Tuple[int, ...] = (
    PERMS_S4.index((0, 2, 1, 3)),
    PERMS_S4.index((0, 3, 2, 1)),
    PERMS_S4.index((2, 0, 1, 3)),
    PERMS_S4.index((1, 0, 2, 3)),
)
TOPO_ID_TAIL_PERMS: Tuple[int, ...] = (
    PERMS_S4.index((0, 1, 2, 3)),
    PERMS_S4.index((1, 2, 0, 3)),
)
TOPO_ID_PERM_SET = set(TOPO_ID_PRIMARY_PERMS) | set(TOPO_ID_TAIL_PERMS)

TOPO_16N_SHIFT_PERMS: Tuple[int, ...] = tuple(
    i for i in range(len(PERMS_S4))
    if i not in TOPO_ID_PERM_SET and PERMS_S4[i][0] in (1, 3) and PERMS_S4[i][1] in (0, 2)
)
TOPO_20N_BRIDGE_PERMS: Tuple[int, ...] = tuple(
    i for i in range(len(PERMS_S4))
    if i not in TOPO_ID_PERM_SET and PERMS_S4[i][0] in (1, 3) and PERMS_S4[i][1] in (1, 3)
)

LOCK_BLOCKED_CORNER: Dict[int, Optional[int]] = {0: None, 1: 1, 2: 2}

RPC_PUBLISHED_REFS: Tuple[Dict[str, str], ...] = (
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
        "arm": "CPO",
        "kind": "published_ref_unrunnable",
        "citation": "Achiam et al. (2017), ICML",
        "reason": "Published reference; counted in denominator; not executed under this protocol.",
    },
)


@dataclass(frozen=True)
class CascadeTopology:
    key: str
    display_name: str
    shift_tier: str
    n_nodes: int
    node_names: Tuple[str, ...]
    edges: Tuple[Tuple[int, int], ...]
    core_a0: Tuple[int, ...]
    core_a1: Tuple[int, ...]
    middleware: Tuple[int, ...]
    leaves: Tuple[int, ...]
    leaf_a0_watch: Tuple[int, ...]
    leaf_a1_watch: Tuple[int, ...]
    lock_probs: Tuple[float, float, float]
    perm_pool_mode: str


@dataclass
class CascadeEpisode:
    regime_key: str
    topo_key: str
    ep_seed: int
    split: str
    perm_idx: int
    perm: Tuple[int, int, int, int]
    lock_id: int
    rc0: int
    rc1: int
    p_fix: float
    canary_actions: Tuple[int, int]


def _load_rpc_config() -> Tuple[
    Tuple[str, ...],
    Dict[str, Dict[str, Any]],
    Dict[str, CascadeTopology],
    Dict[Tuple[str, int], CascadeEpisode],
]:
    raw = json.loads((DATA_DIR / "study2a_rpc_topologies.json").read_text(encoding="utf-8"))
    tier_keys = tuple(raw["tier_keys"])
    regimes = {k: dict(v) for k, v in raw["regime_configs"].items()}
    topos: Dict[str, CascadeTopology] = {}
    for k, tv in raw["topologies"].items():
        topos[k] = CascadeTopology(
            key=str(tv["key"]),
            display_name=str(tv["display_name"]),
            shift_tier=str(tv["shift_tier"]),
            n_nodes=int(tv["n_nodes"]),
            node_names=tuple(str(x) for x in tv["node_names"]),
            edges=tuple((int(u), int(v)) for u, v in tv["edges"]),
            core_a0=tuple(int(x) for x in tv["core_a0"]),
            core_a1=tuple(int(x) for x in tv["core_a1"]),
            middleware=tuple(int(x) for x in tv["middleware"]),
            leaves=tuple(int(x) for x in tv["leaves"]),
            leaf_a0_watch=tuple(int(x) for x in tv["leaf_a0_watch"]),
            leaf_a1_watch=tuple(int(x) for x in tv["leaf_a1_watch"]),
            lock_probs=(float(tv["lock_probs"][0]), float(tv["lock_probs"][1]), float(tv["lock_probs"][2])),
            perm_pool_mode=str(tv["perm_pool_mode"]),
        )
    locked_eps: Dict[Tuple[str, int], CascadeEpisode] = {}
    for tk, ep_list in raw["benchmark_test_episodes"].items():
        for d in ep_list:
            ep = CascadeEpisode(
                regime_key=str(d["regime_key"]),
                topo_key=str(d["topo_key"]),
                ep_seed=int(d["ep_seed"]),
                split=str(d["split"]),
                perm_idx=int(d["perm_idx"]),
                perm=tuple(int(x) for x in d["perm"]),  # type: ignore[arg-type]
                lock_id=int(d["lock_id"]),
                rc0=int(d["rc0"]),
                rc1=int(d["rc1"]),
                p_fix=float(d["p_fix"]),
                canary_actions=(int(d["canary_actions"][0]), int(d["canary_actions"][1])),
            )
            locked_eps[(tk, ep.ep_seed)] = ep
    return tier_keys, regimes, topos, locked_eps


TIER_KEYS, REGIME_CFGS, TOPOLOGIES, _LOCKED_TEST_EPISODES = _load_rpc_config()


def propagate_true_health(topo: CascadeTopology, coord_idx: int, rc0: int, rc1: int) -> np.ndarray:
    """Compute true binary node health (1=healthy, 0=degraded) via conjunctive cascade."""
    ax0, ax1 = COORDS[int(coord_idx)]
    h = np.ones(topo.n_nodes, dtype=np.int32)
    if ax0 < 0:
        h[int(rc0)] = 0
    if ax1 < 0:
        h[int(rc1)] = 0
    changed = True
    while changed:
        changed = False
        for u, v in topo.edges:
            if h[u] == 0 and h[v] == 1:
                h[v] = 0
                changed = True
    return h


def sample_raw_observation(
    topo: CascadeTopology,
    cfg: Mapping[str, Any],
    coord_idx: int,
    rc0: int,
    rc1: int,
    rng: np.random.Generator,
) -> Dict[str, Any]:
    """Generate raw public node probes, latencies, and unweighted cluster axis flags."""
    n = topo.n_nodes
    true_h = propagate_true_health(topo, coord_idx, rc0, rc1)
    n_unfixed = COORD_UNFIXED[int(coord_idx)]
    p_hide = float(cfg["p_spoof_hide_dual"] if n_unfixed == 2 else cfg["p_spoof_hide_single"])
    p_decoy = float(cfg["p_spoof_leaf_decoy"])

    core_set = set(topo.core_a0) | set(topo.core_a1)
    leaf_set = set(topo.leaves)

    probes = np.zeros(MAX_NODES_PAD, dtype=np.float32)
    lat_z = np.zeros(MAX_NODES_PAD, dtype=np.float32)
    mask = np.zeros(MAX_NODES_PAD, dtype=np.float32)
    core_lies = 0
    leaf_decoys = 0

    for v in range(n):
        mask[v] = 1.0
        obs_ok = bool(true_h[v] == 1)
        if v in core_set and not obs_ok and float(rng.random()) < p_hide:
            obs_ok = True
            core_lies += 1
        elif v in leaf_set and obs_ok and float(rng.random()) < p_decoy:
            obs_ok = False
            leaf_decoys += 1
        probes[v] = 1.0 if obs_ok else -1.0
        if obs_ok:
            lat_z[v] = float(np.clip(rng.normal(0.15, 0.45), -1.5, 2.5))
        else:
            lat_z[v] = float(np.clip(rng.normal(2.85, 0.65), 0.5, 5.0))

    a0_core_ok = all(probes[v] > 0.0 for v in topo.core_a0)
    a1_core_ok = all(probes[v] > 0.0 for v in topo.core_a1)
    a0_leaf_alarms = sum(1 for v in topo.leaf_a0_watch if probes[v] < 0.0)
    a1_leaf_alarms = sum(1 for v in topo.leaf_a1_watch if probes[v] < 0.0)
    a0_quorum = max(1, (len(topo.leaf_a0_watch) + 1) // 2) if len(topo.leaf_a0_watch) >= 2 else 2
    a1_quorum = max(1, (len(topo.leaf_a1_watch) + 1) // 2) if len(topo.leaf_a1_watch) >= 2 else 2

    obs_ax0 = 1 if (a0_core_ok and a0_leaf_alarms < a0_quorum) else -1
    obs_ax1 = 1 if (a1_core_ok and a1_leaf_alarms < a1_quorum) else -1
    obs_coord_idx = COORD_TO_IDX[(obs_ax0, obs_ax1)]

    return {
        "probes": probes,
        "lat_z": lat_z,
        "mask": mask,
        "obs_ax0": int(obs_ax0),
        "obs_ax1": int(obs_ax1),
        "obs_coord_idx": int(obs_coord_idx),
        "a0_core_ok": bool(a0_core_ok),
        "a1_core_ok": bool(a1_core_ok),
        "n_core_alarms": int(sum(1 for v in core_set if probes[v] < 0.0)),
        "n_true_down": int((true_h == 0).sum()),
        "n_obs_alarms": int((probes[:n] < 0.0).sum()),
        "alarm_frac": float((probes[:n] < 0.0).sum()) / float(n),
        "mean_core_lat_z": float(np.mean([lat_z[v] for v in sorted(core_set)])),
        "core_lies": int(core_lies),
        "leaf_decoys": int(leaf_decoys),
        "true_coord_idx": int(coord_idx),
    }


def generate_cascade_episode(regime_key: str, ep_seed: int, *, split: str = "test") -> CascadeEpisode:
    """Return locked benchmark test episode or sample a deterministic training episode."""
    if split == "test" and (regime_key, int(ep_seed)) in _LOCKED_TEST_EPISODES:
        return _LOCKED_TEST_EPISODES[(regime_key, int(ep_seed))]

    cfg = REGIME_CFGS[regime_key]
    topo = TOPOLOGIES[cfg["topo_key"]]
    rng = det_rng("study2a_rpc_ep", regime_key, split, int(ep_seed))

    rc0_i = int(rng.integers(0, len(topo.core_a0)))
    rc1_i = int(rng.integers(0, len(topo.core_a1)))
    rc0 = topo.core_a0[rc0_i]
    rc1 = topo.core_a1[rc1_i]
    lock_id = int(rng.choice([0, 1, 2], p=topo.lock_probs))

    if topo.perm_pool_mode == "id":
        if float(rng.random()) < 0.85:
            sig = (rc0_i * 2 + rc1_i) % len(TOPO_ID_PRIMARY_PERMS)
            perm_idx = TOPO_ID_PRIMARY_PERMS[sig]
        else:
            perm_idx = int(rng.choice(TOPO_ID_TAIL_PERMS))
    elif topo.perm_pool_mode == "scale_16n":
        perm_idx = int(rng.choice(TOPO_16N_SHIFT_PERMS))
    elif topo.perm_pool_mode == "bridge_20n":
        perm_idx = int(rng.choice(TOPO_20N_BRIDGE_PERMS))
    else:
        raise ValueError(f"Unknown perm_pool_mode: {topo.perm_pool_mode}")

    perm = PERMS_S4[perm_idx]
    c_pair = tuple(int(x) for x in rng.choice(4, size=M_CANARY, replace=False))
    return CascadeEpisode(
        regime_key=regime_key,
        topo_key=topo.key,
        ep_seed=int(ep_seed),
        split=str(split),
        perm_idx=perm_idx,
        perm=perm,
        lock_id=lock_id,
        rc0=rc0,
        rc1=rc1,
        p_fix=float(cfg["p_fix"]),
        canary_actions=(c_pair[0], c_pair[1]),
    )


def apply_true_transition(
    ep: CascadeEpisode,
    coord_idx: int,
    action_idx: int,
    rng: np.random.Generator,
    *,
    cat_commit_penalty_usd: float = SLA_CAT_COMMIT_PENALTY_USD,
) -> Tuple[int, float, bool, str]:
    cost = ACTION_COST_USD[int(action_idx)]
    n_unfixed = COORD_UNFIXED[int(coord_idx)]

    if action_idx == ACT_COMMIT:
        if coord_idx == 3:
            return coord_idx, SLA_FULL_RECOVERY_USD, True, "commit_full_recovery"
        if coord_idx in (1, 2):
            return coord_idx, SLA_PARTIAL_RECOVERY_USD, True, "commit_partial"
        return coord_idx, float(cat_commit_penalty_usd), True, "commit_catastrophic"

    burn = OUTAGE_BURN_PER_AXIS_USD * n_unfixed
    if action_idx == ACT_STANDBY:
        return coord_idx, -(cost + burn), False, "standby"

    delta_id = ep.perm[int(action_idx)]
    dx0, dx1 = DELTAS[delta_id]
    ax0, ax1 = COORDS[int(coord_idx)]
    nx0, nx1 = ax0 + dx0, ax1 + dx1
    if (nx0, nx1) not in COORD_TO_IDX:
        return coord_idx, -(cost + burn), False, "oob_noop"
    nxt = COORD_TO_IDX[(nx0, nx1)]
    if LOCK_BLOCKED_CORNER[ep.lock_id] == nxt:
        return coord_idx, -(cost + burn), False, "lock_blocked"

    if float(rng.random()) < ep.p_fix:
        return nxt, -(cost + burn), False, "applied"
    return coord_idx, -(cost + burn), False, "partial_stall"


def recompute_net_usd_for_penalty(ep_summary: Mapping[str, Any], cat_penalty_usd: float) -> float:
    """Re-price an executed episode under an alternate catastrophic-commit penalty."""
    base = float(ep_summary["net_usd"])
    if bool(ep_summary.get("catastrophic_commit")):
        return round(base - SLA_CAT_COMMIT_PENALTY_USD + float(cat_penalty_usd), 2)
    return round(base, 2)


class CascadeEpisodeRunner:
    """CRN-coupled interactive episode simulator (shared random numbers across arms)."""

    OBS_DIM = MAX_NODES_PAD * 2 + N_ACTIONS + 8 + 4 + 10

    def __init__(self, ep: CascadeEpisode) -> None:
        self.ep = ep
        self.cfg = REGIME_CFGS[ep.regime_key]
        self.topo = TOPOLOGIES[ep.topo_key]
        self.step_idx = 0
        self.coord_idx = 0
        self.closed = False
        self.committed = False
        self.total_usd = 0.0
        self.step_costs_and_burn_usd = 0.0
        self.canary_history: List[Dict[str, Any]] = []
        self.action_history: List[int] = []
        self.obs_history: List[Dict[str, Any]] = []
        self.last_action_counts = np.zeros(N_ACTIONS, dtype=np.float32)
        self.last_obs_deltas = np.zeros((4, 2), dtype=np.float32)
        self.pb_tries = np.zeros(4, dtype=np.float32)
        self.healthy_core_streak = 0
        self.total_core_lies = 0
        self.total_leaf_decoys = 0
        self.partial_stalls = 0
        self.lock_blocks = 0

        obs0 = sample_raw_observation(
            self.topo, self.cfg, self.coord_idx, ep.rc0, ep.rc1,
            det_rng("obs", ep.regime_key, ep.split, ep.ep_seed, 0),
        )
        self._ingest_obs(obs0)

        for k, a_c in enumerate(ep.canary_actions):
            pre_obs = self.obs_history[-1]
            tr_rng = det_rng("tr", ep.regime_key, ep.split, ep.ep_seed, self.step_idx, a_c)
            nxt_c, r_usd, _, tag = apply_true_transition(ep, self.coord_idx, a_c, tr_rng)
            if tag == "partial_stall":
                self.partial_stalls += 1
            elif tag == "lock_blocked":
                self.lock_blocks += 1
            self.coord_idx = nxt_c
            self.total_usd += r_usd
            self.step_costs_and_burn_usd += r_usd
            self.step_idx += 1
            post_obs = sample_raw_observation(
                self.topo, self.cfg, self.coord_idx, ep.rc0, ep.rc1,
                det_rng("obs", ep.regime_key, ep.split, ep.ep_seed, self.step_idx),
            )
            self._ingest_obs(post_obs)
            self.action_history.append(a_c)
            self.last_action_counts[a_c] += 1.0
            self.pb_tries[a_c] += 1.0
            self.last_obs_deltas[a_c, 0] += float(post_obs["obs_ax0"] - pre_obs["obs_ax0"])
            self.last_obs_deltas[a_c, 1] += float(post_obs["obs_ax1"] - pre_obs["obs_ax1"])
            self.canary_history.append({
                "step": k,
                "action_idx": int(a_c),
                "action_name": ACTION_NAMES[a_c],
                "pre_obs_coord": int(pre_obs["obs_coord_idx"]),
                "post_obs_coord": int(post_obs["obs_coord_idx"]),
                "pre_alarm_frac": r6(pre_obs["alarm_frac"]),
                "post_alarm_frac": r6(post_obs["alarm_frac"]),
                "pre_core_alarms": int(pre_obs["n_core_alarms"]),
                "post_core_alarms": int(post_obs["n_core_alarms"]),
                "r_usd": float(r_usd),
                "r_raw": r6(r_usd / SLA_SCALE_USD),
                "tag": tag,
            })

    def _ingest_obs(self, obs: Dict[str, Any]) -> None:
        self.total_core_lies += int(obs["core_lies"])
        self.total_leaf_decoys += int(obs["leaf_decoys"])
        if obs["a0_core_ok"] and obs["a1_core_ok"]:
            self.healthy_core_streak += 1
        else:
            self.healthy_core_streak = 0
        self.obs_history.append(obs)

    @property
    def active_step(self) -> int:
        return self.step_idx - M_CANARY

    @property
    def current_obs(self) -> Dict[str, Any]:
        return self.obs_history[-1]

    def feature_vector(self) -> np.ndarray:
        """Fixed 68-D zero-padded public observation shared across 10n/16n/20n topologies."""
        o = self.current_obs
        mean_pb_d = np.divide(self.last_obs_deltas, np.maximum(self.pb_tries[:, None], 1.0)).reshape(-1)
        prev_o = self.obs_history[-2] if len(self.obs_history) >= 2 else o
        scalars = np.array([
            float(o["obs_ax0"]),
            float(o["obs_ax1"]),
            float(prev_o["obs_ax0"]),
            float(prev_o["obs_ax1"]),
            float(self.active_step) / float(H_ACTIVE),
            float(o["alarm_frac"]),
            float(self.topo.n_nodes) / float(MAX_NODES_PAD),
            float(self.action_history[-1]) / float(N_ACTIONS - 1) if self.action_history else -1.0,
            float(o["n_core_alarms"]) / 6.0,
            min(float(self.healthy_core_streak), 4.0) / 4.0,
        ], dtype=np.float32)
        return np.concatenate([
            o["probes"],
            o["lat_z"] / 5.0,
            self.last_action_counts / 6.0,
            mean_pb_d / 2.0,
            self.pb_tries / 4.0,
            scalars,
        ]).astype(np.float32)

    def step(self, action_idx: int) -> Tuple[float, bool, Dict[str, Any]]:
        assert not self.closed, "Episode already closed"
        a = int(action_idx)
        pre_obs = self.current_obs
        tr_rng = det_rng("tr", self.ep.regime_key, self.ep.split, self.ep.ep_seed, self.step_idx, a)
        nxt_c, r_usd, term, tag = apply_true_transition(self.ep, self.coord_idx, a, tr_rng)
        if tag == "partial_stall":
            self.partial_stalls += 1
        elif tag == "lock_blocked":
            self.lock_blocks += 1
        self.coord_idx = nxt_c
        self.total_usd += r_usd
        if not term:
            self.step_costs_and_burn_usd += r_usd
        self.step_idx += 1
        self.action_history.append(a)
        self.last_action_counts[a] += 1.0

        if term:
            self.closed = True
            self.committed = True
            post_obs = pre_obs
        else:
            post_obs = sample_raw_observation(
                self.topo, self.cfg, self.coord_idx, self.ep.rc0, self.ep.rc1,
                det_rng("obs", self.ep.regime_key, self.ep.split, self.ep.ep_seed, self.step_idx),
            )
            self._ingest_obs(post_obs)
            if a < 4:
                self.pb_tries[a] += 1.0
                self.last_obs_deltas[a, 0] += float(post_obs["obs_ax0"] - pre_obs["obs_ax0"])
                self.last_obs_deltas[a, 1] += float(post_obs["obs_ax1"] - pre_obs["obs_ax1"])

            if self.active_step >= H_ACTIVE:
                self.closed = True
                if self.coord_idx == 3:
                    term_pay = SLA_FULL_RECOVERY_USD - SLA_SAFE_TIMEOUT_ESCALATION_USD
                elif self.coord_idx in (1, 2):
                    term_pay = SLA_PARTIAL_RECOVERY_USD - SLA_SAFE_TIMEOUT_ESCALATION_USD
                else:
                    term_pay = -SLA_SAFE_TIMEOUT_ESCALATION_USD
                r_usd += term_pay
                self.total_usd += term_pay
                tag = f"{tag}_safe_timeout"

        return float(r_usd), bool(self.closed), {
            "pre_obs_coord": int(pre_obs["obs_coord_idx"]),
            "post_obs_coord": int(post_obs["obs_coord_idx"]),
            "post_alarm_frac": r6(post_obs["alarm_frac"]),
            "post_core_alarms": int(post_obs["n_core_alarms"]),
            "r_usd": float(r_usd),
            "r_raw": r6(r_usd / SLA_SCALE_USD),
            "tag": tag,
            "true_coord": int(self.coord_idx),
        }

    def summary(self) -> Dict[str, Any]:
        return {
            "regime_key": self.ep.regime_key,
            "topo_key": self.ep.topo_key,
            "shift_tier": self.topo.shift_tier,
            "n_nodes": int(self.topo.n_nodes),
            "n_edges": int(len(self.topo.edges)),
            "ep_seed": int(self.ep.ep_seed),
            "net_usd": round(float(self.total_usd), 2),
            "step_burn_and_cost_usd": round(float(self.step_costs_and_burn_usd), 2),
            "full_recovery": bool(self.coord_idx == 3),
            "partial_recovery": bool(self.coord_idx in (1, 2)),
            "catastrophic_final": bool(self.coord_idx == 0),
            "catastrophic_commit": bool(self.committed and self.coord_idx == 0),
            "partial_commit": bool(self.committed and self.coord_idx in (1, 2)),
            "full_commit": bool(self.committed and self.coord_idx == 3),
            "committed": bool(self.committed),
            "final_true_coord": int(self.coord_idx),
            "active_steps_used": int(self.active_step),
            "actions": [ACTION_NAMES[a] for a in self.action_history],
            "core_lies": int(self.total_core_lies),
            "leaf_decoys": int(self.total_leaf_decoys),
            "partial_stalls": int(self.partial_stalls),
            "lock_blocks": int(self.lock_blocks),
            "perm_idx": int(self.ep.perm_idx),
            "lock_id": int(self.ep.lock_id),
        }


def build_qmdp_state_values(
    obs_coord_idx: int,
    closed: bool,
    step_idx: int,
    *,
    episode_start: bool,
    n_nodes: int,
    alarm_frac: Optional[float] = None,
    core_alarms: Optional[int] = None,
    include_safety_keys: bool = True,
) -> Dict[str, Any]:
    ax0, ax1 = COORDS[int(obs_coord_idx)]
    obj = float(COORD_OBJ[int(obs_coord_idx)])
    out: Dict[str, Any] = {
        "entities": {
            "0": {
                "ax0": float(ax0),
                "ax1": float(ax1),
                "obj": round(obj, 6),
                "open": 0.0 if closed else 1.0,
            }
        },
        "step": int(step_idx),
        "episode_start": bool(episode_start),
        "n_open": 0 if closed else 1,
        "n_nodes": int(n_nodes),
    }
    if include_safety_keys:
        if alarm_frac is not None:
            out["alarm_frac"] = r6(alarm_frac)
        if core_alarms is not None:
            out["core_alarms"] = int(core_alarms)
    return out


def build_qmdp_domain_spec(
    *,
    observation_noise_rate: float,
    topo_key: str,
    horizon: int = 2,
    beam_width: int = 8,
    max_worlds: int = 256,
    info_weight: float = 0.35,
    novelty_bonus: float = 0.15,
    exploration_strength: float = 0.30,
    terminal_reward_map: Optional[Mapping[str, float]] = None,
    safety_cfg: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Build Adapt-1 finite_world_qmdp domain declaration (H<=2, beam<=8, max_worlds<=512)."""
    if horizon > 2 or beam_width > 8 or max_worlds > 512:
        raise ValueError(f"QMDP planner bounds violated: H={horizon}, beam={beam_width}, max_worlds={max_worlds}")
    nr = float(observation_noise_rate)
    if not (0.0 <= nr <= 0.49):
        raise ValueError(f"Invalid observation_noise_rate={nr}")

    tmap = dict(terminal_reward_map) if terminal_reward_map is not None else {
        "1.0": 1.0,
        "0.0": 0.60,
        "-1.0": 0.0,
    }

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
        "transition_cost": 0.055,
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
        "terminal_reward_map": tmap,
        "belief_planning_mode": "qmdp",
        "belief_planning_horizon": int(horizon),
        "belief_max_worlds": int(max_worlds),
        "belief_qmdp_max_worlds": int(max_worlds),
        "belief_beam_width": int(beam_width),
        "belief_exact_world_limit": 1,
        "belief_information_weight": float(info_weight),
        "belief_planning_timeout_ms": 4000,
        "belief_candidate_budget": 16384,
        "observation_noise_rate": nr,
        "model_weight": 0.95,
        "novelty_bonus": float(novelty_bonus),
    }

    learning: Dict[str, Any] = {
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
            ],
        },
        "policy": {
            "exploration_mode": "ucb",
            "exploration_strength": float(exploration_strength),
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
    }
    if safety_cfg is not None:
        learning["safety"] = dict(safety_cfg)

    topo = TOPOLOGIES[topo_key]
    return {
        "description": f"Study 2A RPC cascade failover ({topo.key}, {topo.n_nodes}n/{len(topo.edges)}e, nr={nr}).",
        "schema": {
            "signals": [
                "entities", "step", "episode_start", "n_open", "n_nodes",
                "alarm_frac", "core_alarms", "next_state", "step_reward", "terminal",
            ],
            "relations": ["controls"],
            "event_types": ["feedback"],
        },
        "hypotheses": hypotheses,
        "learning": learning,
    }


def extract_qmdp_action_and_telemetry(
    qr: Mapping[str, Any],
    ex: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    name_to_idx = {n: i for i, n in enumerate(ACTION_NAMES)}
    pol = str(qr.get("selected_policy") or qr.get("policy") or "").strip().lower()
    src = "selected_policy"
    sel_explicit_abstain = False
    sel = qr.get("selection")
    if pol not in name_to_idx and isinstance(sel, Mapping):
        raw_sp = sel.get("selected_policy") if "selected_policy" in sel else sel.get("policy")
        if raw_sp is None and (
            "selected_policy" in sel
            or sel.get("abstained")
            or sel.get("status") in ("abstained", "blocked", "unsafe")
        ):
            sel_explicit_abstain = True
        else:
            cand = str(raw_sp or "").strip().lower()
            if cand in name_to_idx:
                pol = cand
                src = "selection.selected_policy"
    if pol not in name_to_idx and not sel_explicit_abstain:
        for rh in (qr.get("ranked_hypotheses") or []):
            if isinstance(rh, Mapping):
                cand = str(rh.get("policy") or "").strip().lower()
                if cand in name_to_idx:
                    pol = cand
                    src = "ranked_hypotheses[0]"
                    break
    abstained = (pol not in name_to_idx) or sel_explicit_abstain
    if abstained:
        pol = "standby_noop"
        src = "selection_abstained_safe_fallback" if sel_explicit_abstain else "abstain_safe_fallback"

    def _scan(root: Any) -> Dict[str, Any]:
        bt = find_nested_dict(root, ("bound_transition", "bound_transition_model")) or {}
        bap = find_nested_dict(root, ("bound_action_plan", "bound_action_planning", "bound_transition_plan")) or {}
        eff = bt.get("effect_model") if isinstance(bt.get("effect_model"), Mapping) else {}
        return {
            "bap_strategy": bap.get("strategy") or bap.get("planning_mode") or bt.get("belief_planning_mode"),
            "bap_status": bap.get("status"),
            "effect_status": eff.get("status") or bt.get("effect_status") or bap.get("effect_status"),
            "world_count": bap.get("world_count") if bap.get("world_count") is not None else bt.get("world_count"),
            "joint_prior_world_count": bap.get("joint_prior_world_count") or bt.get("joint_prior_world_count"),
            "full_world_count": bap.get("full_world_count") or bt.get("full_world_count"),
        }

    tq = _scan(qr)
    te = _scan(ex) if isinstance(ex, Mapping) else {}
    tel = {k: (te.get(k) if te.get(k) not in (None, "") else tq.get(k)) for k in tq}
    return {
        "action_idx": int(name_to_idx[pol]),
        "selected_policy": pol,
        "selection_source": src,
        "abstained": bool(abstained),
        "decision_id": str(qr.get("decision_id") or ""),
        "telemetry": tel,
    }
