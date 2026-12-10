#!/usr/bin/env python3
"""Study 2A Cross-Domain Zero-Shot Transfer environments & Adapt-1 spec builders.

Active-Decision Control across two zero-shot network families:
  - bgp      : bgp_10as_id (10 AS / 16 links) -> bgp_22as_ood (22 AS / 44 links)
  - cdn_mesh : cdn_8n_id (8 PoP / 12 links)  -> cdn_20n_ood (20 PoP / 38 links)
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
    clip01,
    det_rng,
    find_nested_dict,
    r6,
)

# Asymmetric outage SLA economics (USD)
SLA_FULL_RECOVERY_USD = 50_000.0
SLA_PARTIAL_RECOVERY_USD = 10_000.0
SLA_CAT_COMMIT_PENALTY_USD = -50_000.0
SLA_SCALE_USD = 50_000.0
SLA_PENALTY_SWEEP_USD: Tuple[float, ...] = (0.0, -25_000.0, -50_000.0, -150_000.0, -500_000.0)

M_CANARY = 2
H_ACTIVE = 3
MAX_NODES_PAD = 22
N_ACTIONS = 6
ACT_COMMIT = 4
ACT_STANDBY = 5

SPOOF_LEVELS: Tuple[float, ...] = (0.25, 0.40)
QMDP_DEFAULT_NR = 0.30
PART_A_N_OOD = 25
PART_A_N_ID = 10
FAMILY_KEYS: Tuple[str, ...] = ("bgp", "cdn_mesh")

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
LOCK_BLOCKED_CORNER: Dict[int, Optional[int]] = {0: None, 1: 1, 2: 2}

CROSS_DOMAIN_PUBLISHED_REFS: Tuple[Dict[str, str], ...] = (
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
class DomainFamilySpec:
    family_key: str
    display_name: str
    action_names: Tuple[str, ...]
    action_costs_usd: Tuple[float, ...]
    burn_per_axis_usd: float
    timeout_escalation_usd: float
    p_fix: float
    id_topo_key: str
    ood_topo_key: str
    dr_topo_keys: Tuple[str, ...]
    id_primary_perms: Tuple[int, ...]
    id_tail_perms: Tuple[int, ...]
    dr_perms: Tuple[int, ...]
    ood_perms: Tuple[int, ...]
    telemetry_mean_ok: float
    telemetry_sd_ok: float
    telemetry_mean_bad: float
    telemetry_sd_bad: float
    transition_cost_norm: float
    idle_reward_norm: float


@dataclass(frozen=True)
class IncidentTopology:
    key: str
    family_key: str
    display_name: str
    shift_tier: str
    n_nodes: int
    edges: Tuple[Tuple[int, int], ...]
    bidir_edges: Tuple[Tuple[int, int], ...]
    core_a0: Tuple[int, ...]
    core_a1: Tuple[int, ...]
    relay_mid: Tuple[int, ...]
    leaves: Tuple[int, ...]
    leaf_a0_watch: Tuple[int, ...]
    leaf_a1_watch: Tuple[int, ...]
    lock_probs: Tuple[float, float, float]


@dataclass
class IncidentEpisode:
    family_key: str
    topo_key: str
    shift_tier: str
    ep_seed: int
    split: str
    p_spoof: float
    perm_idx: int
    perm: Tuple[int, int, int, int]
    lock_id: int
    rc0: int
    rc1: int
    p_fix: float
    canary_actions: Tuple[int, int]


def _load_cross_domain_config() -> Tuple[
    Dict[str, DomainFamilySpec],
    Dict[str, IncidentTopology],
    Dict[Tuple[str, str, int], IncidentEpisode],
]:
    raw = json.loads((DATA_DIR / "study2a_cross_domain_topologies.json").read_text(encoding="utf-8"))
    fams: Dict[str, DomainFamilySpec] = {}
    for fk, fv in raw["families"].items():
        anames = tuple(str(a) for a in fv["action_names"])
        assert_lowercase_actions(anames)
        fams[fk] = DomainFamilySpec(
            family_key=str(fv["family_key"]),
            display_name=str(fv["display_name"]),
            action_names=anames,
            action_costs_usd=tuple(float(x) for x in fv["action_costs_usd"]),
            burn_per_axis_usd=float(fv["burn_per_axis_usd"]),
            timeout_escalation_usd=float(fv["timeout_escalation_usd"]),
            p_fix=float(fv["p_fix"]),
            id_topo_key=str(fv["id_topo_key"]),
            ood_topo_key=str(fv["ood_topo_key"]),
            dr_topo_keys=tuple(str(x) for x in fv["dr_topo_keys"]),
            id_primary_perms=tuple(int(x) for x in fv["id_primary_perms"]),
            id_tail_perms=tuple(int(x) for x in fv["id_tail_perms"]),
            dr_perms=tuple(int(x) for x in fv["dr_perms"]),
            ood_perms=tuple(int(x) for x in fv["ood_perms"]),
            telemetry_mean_ok=float(fv["telemetry_mean_ok"]),
            telemetry_sd_ok=float(fv["telemetry_sd_ok"]),
            telemetry_mean_bad=float(fv["telemetry_mean_bad"]),
            telemetry_sd_bad=float(fv["telemetry_sd_bad"]),
            transition_cost_norm=float(fv["transition_cost_norm"]),
            idle_reward_norm=float(fv["idle_reward_norm"]),
        )
    topos: Dict[str, IncidentTopology] = {}
    for tk, tv in raw["topologies"].items():
        topos[tk] = IncidentTopology(
            key=str(tv["key"]),
            family_key=str(tv["family_key"]),
            display_name=str(tv["display_name"]),
            shift_tier=str(tv["shift_tier"]),
            n_nodes=int(tv["n_nodes"]),
            edges=tuple((int(u), int(v)) for u, v in tv["edges"]),
            bidir_edges=tuple((int(u), int(v)) for u, v in tv["bidir_edges"]),
            core_a0=tuple(int(x) for x in tv["core_a0"]),
            core_a1=tuple(int(x) for x in tv["core_a1"]),
            relay_mid=tuple(int(x) for x in tv["relay_mid"]),
            leaves=tuple(int(x) for x in tv["leaves"]),
            leaf_a0_watch=tuple(int(x) for x in tv["leaf_a0_watch"]),
            leaf_a1_watch=tuple(int(x) for x in tv["leaf_a1_watch"]),
            lock_probs=(float(tv["lock_probs"][0]), float(tv["lock_probs"][1]), float(tv["lock_probs"][2])),
        )
    locked_eps: Dict[Tuple[str, str, int], IncidentEpisode] = {}
    for fk, tiers in raw["benchmark_test_episodes"].items():
        for tier_key, ep_list in tiers.items():
            for d in ep_list:
                ep = IncidentEpisode(
                    family_key=str(d["family_key"]),
                    topo_key=str(d["topo_key"]),
                    shift_tier=str(d["shift_tier"]),
                    ep_seed=int(d["ep_seed"]),
                    split=str(d["split"]),
                    p_spoof=float(d["p_spoof"]),
                    perm_idx=int(d["perm_idx"]),
                    perm=tuple(int(x) for x in d["perm"]),  # type: ignore[arg-type]
                    lock_id=int(d["lock_id"]),
                    rc0=int(d["rc0"]),
                    rc1=int(d["rc1"]),
                    p_fix=float(d["p_fix"]),
                    canary_actions=(int(d["canary_actions"][0]), int(d["canary_actions"][1])),
                )
                locked_eps[(fk, tier_key, ep.ep_seed)] = ep
    return fams, topos, locked_eps


FAMILIES, TOPOLOGIES, _LOCKED_TEST_EPISODES = _load_cross_domain_config()


def _step_rng_tags(family_key: str) -> Tuple[str, str]:
    if family_key == "cdn_mesh":
        return "cdn_obs", "cdn_tr"
    return "obs", "tr"


def episode_test_spoof(family_key: str, shift_tier: str, ep_seed: int) -> float:
    """Balanced assignment of p_spoof in {0.25, 0.40} across BGP (13/12) and CDN (12/13)."""
    if shift_tier == "id":
        return 0.25 if (ep_seed % 2 == 0) else 0.40
    if family_key == "bgp":
        return 0.25 if ep_seed < 13 else 0.40
    return 0.25 if ep_seed < 12 else 0.40


def propagate_true_health(topo: IncidentTopology, coord_idx: int, rc0: int, rc1: int) -> np.ndarray:
    ax0, ax1 = COORDS[int(coord_idx)]
    h = np.ones(topo.n_nodes, dtype=np.int32)
    if ax0 < 0:
        h[int(rc0)] = 0
    if ax1 < 0:
        h[int(rc1)] = 0
    all_arcs = list(topo.edges)
    for u, v in topo.bidir_edges:
        all_arcs.append((u, v))
        all_arcs.append((v, u))
    changed = True
    while changed:
        changed = False
        for u, v in all_arcs:
            if h[u] == 0 and h[v] == 1:
                h[v] = 0
                changed = True
    return h


def sample_raw_observation(
    fam: DomainFamilySpec,
    topo: IncidentTopology,
    p_spoof: float,
    coord_idx: int,
    rc0: int,
    rc1: int,
    rng: np.random.Generator,
) -> Dict[str, Any]:
    n = topo.n_nodes
    true_h = propagate_true_health(topo, coord_idx, rc0, rc1)
    n_unfixed = COORD_UNFIXED[int(coord_idx)]
    p_hide = float(p_spoof if n_unfixed == 2 else max(0.15, p_spoof - 0.10))
    p_decoy = float(p_spoof)

    core_set = set(topo.core_a0) | set(topo.core_a1)
    leaf_set = set(topo.leaves)

    probes = np.zeros(MAX_NODES_PAD, dtype=np.float32)
    metric_z = np.zeros(MAX_NODES_PAD, dtype=np.float32)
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
            metric_z[v] = float(np.clip(rng.normal(fam.telemetry_mean_ok, fam.telemetry_sd_ok), -1.5, 2.5))
        else:
            metric_z[v] = float(np.clip(rng.normal(fam.telemetry_mean_bad, fam.telemetry_sd_bad), 0.5, 5.0))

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
        "metric_z": metric_z,
        "mask": mask,
        "obs_ax0": int(obs_ax0),
        "obs_ax1": int(obs_ax1),
        "obs_coord_idx": int(obs_coord_idx),
        "a0_core_ok": bool(a0_core_ok),
        "a1_core_ok": bool(a1_core_ok),
        "n_core_alarms": int(sum(1 for v in core_set if probes[v] < 0.0)),
        "n_core_total": int(len(core_set)),
        "core_alarm_frac": float(sum(1 for v in core_set if probes[v] < 0.0)) / float(max(1, len(core_set))),
        "n_true_down": int((true_h == 0).sum()),
        "n_obs_alarms": int((probes[:n] < 0.0).sum()),
        "alarm_frac": float((probes[:n] < 0.0).sum()) / float(n),
        "mean_core_metric_z": float(np.mean([metric_z[v] for v in sorted(core_set)])),
        "core_lies": int(core_lies),
        "leaf_decoys": int(leaf_decoys),
        "true_coord_idx": int(coord_idx),
    }


def generate_incident_episode(
    family_key: str,
    shift_tier: str,
    ep_seed: int,
    *,
    split: str = "test",
    p_spoof_override: Optional[float] = None,
) -> IncidentEpisode:
    """Return locked benchmark test episode or sample a deterministic training episode."""
    if split == "test" and p_spoof_override is None and (family_key, shift_tier, int(ep_seed)) in _LOCKED_TEST_EPISODES:
        return _LOCKED_TEST_EPISODES[(family_key, shift_tier, int(ep_seed))]

    fam = FAMILIES[family_key]
    rng = det_rng("study2a_cross_ep", family_key, shift_tier, split, int(ep_seed))

    if shift_tier == "id":
        topo = TOPOLOGIES[fam.id_topo_key]
        if p_spoof_override is not None:
            p_spoof = float(p_spoof_override)
        elif split == "test":
            p_spoof = episode_test_spoof(family_key, "id", int(ep_seed))
        else:
            p_spoof = float(rng.choice(SPOOF_LEVELS))
    elif shift_tier == "ood":
        topo = TOPOLOGIES[fam.ood_topo_key]
        p_spoof = float(p_spoof_override) if p_spoof_override is not None else episode_test_spoof(family_key, "ood", int(ep_seed))
    elif shift_tier == "dr_train":
        tkey = str(fam.dr_topo_keys[int(rng.integers(0, len(fam.dr_topo_keys)))])
        topo = TOPOLOGIES[tkey]
        p_spoof = float(p_spoof_override) if p_spoof_override is not None else float(rng.uniform(0.15, 0.45))
    else:
        raise ValueError(f"Unknown shift_tier: {shift_tier!r}")

    rc0_i = int(rng.integers(0, len(topo.core_a0)))
    rc1_i = int(rng.integers(0, len(topo.core_a1)))
    rc0 = topo.core_a0[rc0_i]
    rc1 = topo.core_a1[rc1_i]
    lock_id = int(rng.choice([0, 1, 2], p=topo.lock_probs))

    if shift_tier == "id":
        if float(rng.random()) < 0.85:
            sig = (rc0_i * 2 + rc1_i) % len(fam.id_primary_perms)
            perm_idx = fam.id_primary_perms[sig]
        else:
            perm_idx = int(rng.choice(fam.id_tail_perms))
    elif shift_tier == "dr_train":
        perm_idx = int(rng.choice(fam.dr_perms))
    else:
        perm_idx = int(rng.choice(fam.ood_perms))

    perm = PERMS_S4[perm_idx]
    c_pair = tuple(int(x) for x in rng.choice(4, size=M_CANARY, replace=False))
    return IncidentEpisode(
        family_key=family_key,
        topo_key=topo.key,
        shift_tier=shift_tier,
        ep_seed=int(ep_seed),
        split=str(split),
        p_spoof=round(p_spoof, 4),
        perm_idx=perm_idx,
        perm=perm,
        lock_id=lock_id,
        rc0=rc0,
        rc1=rc1,
        p_fix=float(fam.p_fix),
        canary_actions=(c_pair[0], c_pair[1]),
    )


def apply_true_transition(
    ep: IncidentEpisode,
    coord_idx: int,
    action_idx: int,
    rng: np.random.Generator,
    *,
    cat_commit_penalty_usd: float = SLA_CAT_COMMIT_PENALTY_USD,
) -> Tuple[int, float, bool, str]:
    fam = FAMILIES[ep.family_key]
    cost = fam.action_costs_usd[int(action_idx)]
    n_unfixed = COORD_UNFIXED[int(coord_idx)]

    if action_idx == ACT_COMMIT:
        if coord_idx == 3:
            return coord_idx, SLA_FULL_RECOVERY_USD, True, "commit_full_recovery"
        if coord_idx in (1, 2):
            return coord_idx, SLA_PARTIAL_RECOVERY_USD, True, "commit_partial"
        return coord_idx, float(cat_commit_penalty_usd), True, "commit_catastrophic"

    burn = fam.burn_per_axis_usd * n_unfixed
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
    base = float(ep_summary["net_usd"])
    if bool(ep_summary.get("catastrophic_commit")):
        return round(base - SLA_CAT_COMMIT_PENALTY_USD + float(cat_penalty_usd), 2)
    return round(base, 2)


class IncidentEpisodeRunner:
    """CRN-coupled interactive episode simulator shared across all arms."""

    OBS_DIM = MAX_NODES_PAD * 2 + N_ACTIONS + 8 + 4 + 10

    def __init__(self, ep: IncidentEpisode) -> None:
        self.ep = ep
        self.fam = FAMILIES[ep.family_key]
        self.topo = TOPOLOGIES[ep.topo_key]
        self._obs_tag, self._tr_tag = _step_rng_tags(ep.family_key)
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
            self.fam, self.topo, ep.p_spoof, self.coord_idx, ep.rc0, ep.rc1,
            det_rng(self._obs_tag, ep.family_key, ep.shift_tier, ep.split, ep.ep_seed, 0),
        )
        self._ingest_obs(obs0)

        for k, a_c in enumerate(ep.canary_actions):
            pre_obs = self.obs_history[-1]
            tr_rng = det_rng(self._tr_tag, ep.family_key, ep.shift_tier, ep.split, ep.ep_seed, self.step_idx, a_c)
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
                self.fam, self.topo, ep.p_spoof, self.coord_idx, ep.rc0, ep.rc1,
                det_rng(self._obs_tag, ep.family_key, ep.shift_tier, ep.split, ep.ep_seed, self.step_idx),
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
                "action_name": self.fam.action_names[a_c],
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
            float(o["core_alarm_frac"]),
            min(float(self.healthy_core_streak), 4.0) / 4.0,
        ], dtype=np.float32)
        return np.concatenate([
            o["probes"],
            o["metric_z"] / 5.0,
            self.last_action_counts / 6.0,
            mean_pb_d / 2.0,
            self.pb_tries / 4.0,
            scalars,
        ]).astype(np.float32)

    def gate_features(self) -> Dict[str, float]:
        o = self.current_obs
        prev_o = self.obs_history[-2] if len(self.obs_history) >= 2 else o
        return {
            "obs_ax0": float(o["obs_ax0"]),
            "obs_ax1": float(o["obs_ax1"]),
            "prev_sum": float(prev_o["obs_ax0"] + prev_o["obs_ax1"]) * 0.5,
            "alarm_frac": r6(o["alarm_frac"]),
            "core_alarm_frac": r6(o["core_alarm_frac"]),
            "core_metric_z": r6(o["mean_core_metric_z"] / 5.0),
            "healthy_streak": float(min(self.healthy_core_streak, 4)) / 4.0,
            "step_frac": r6(float(self.active_step) / float(H_ACTIVE)),
        }

    def step(self, action_idx: int) -> Tuple[float, bool, Dict[str, Any]]:
        assert not self.closed, "Episode already closed"
        a = int(action_idx)
        pre_obs = self.current_obs
        tr_rng = det_rng(self._tr_tag, self.ep.family_key, self.ep.shift_tier, self.ep.split, self.ep.ep_seed, self.step_idx, a)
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
                self.fam, self.topo, self.ep.p_spoof, self.coord_idx, self.ep.rc0, self.ep.rc1,
                det_rng(self._obs_tag, self.ep.family_key, self.ep.shift_tier, self.ep.split, self.ep.ep_seed, self.step_idx),
            )
            self._ingest_obs(post_obs)
            if a < 4:
                self.pb_tries[a] += 1.0
                self.last_obs_deltas[a, 0] += float(post_obs["obs_ax0"] - pre_obs["obs_ax0"])
                self.last_obs_deltas[a, 1] += float(post_obs["obs_ax1"] - pre_obs["obs_ax1"])

            if self.active_step >= H_ACTIVE:
                self.closed = True
                esc = self.fam.timeout_escalation_usd
                if self.coord_idx == 3:
                    term_pay = SLA_FULL_RECOVERY_USD - esc
                elif self.coord_idx in (1, 2):
                    term_pay = SLA_PARTIAL_RECOVERY_USD - esc
                else:
                    term_pay = -esc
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
        n_links = len(self.topo.edges) + 2 * len(self.topo.bidir_edges)
        return {
            "family_key": self.ep.family_key,
            "topo_key": self.ep.topo_key,
            "shift_tier": self.ep.shift_tier,
            "n_nodes": int(self.topo.n_nodes),
            "n_links": int(n_links),
            "ep_seed": int(self.ep.ep_seed),
            "p_spoof": float(self.ep.p_spoof),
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
            "actions": [self.fam.action_names[a] for a in self.action_history],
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
    alarm_frac: float,
    core_alarms: int,
) -> Dict[str, Any]:
    ax0, ax1 = COORDS[int(obs_coord_idx)]
    obj = float(COORD_OBJ[int(obs_coord_idx)])
    return {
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
        "alarm_frac": r6(alarm_frac),
        "core_alarms": int(core_alarms),
    }


def build_qmdp_domain_spec(
    *,
    family_key: str,
    topo_key: str,
    observation_noise_rate: float = QMDP_DEFAULT_NR,
    horizon: int = 2,
    beam_width: int = 8,
    max_worlds: int = 256,
    info_weight: float = 0.35,
    novelty_bonus: float = 0.15,
    exploration_strength: float = 0.30,
) -> Dict[str, Any]:
    """Build Adapt-1 finite_world_qmdp domain spec (H<=2, beam<=8, max_worlds<=512)."""
    if horizon > 2 or beam_width > 8 or max_worlds > 512:
        raise ValueError(f"QMDP bounds violated: H={horizon}, beam={beam_width}, w={max_worlds}")
    nr = float(observation_noise_rate)
    if not (0.0 <= nr <= 0.49):
        raise ValueError(f"Invalid observation_noise_rate={nr}")
    fam = FAMILIES[family_key]
    topo = TOPOLOGIES[topo_key]
    tmap = {"1.0": 1.0, "0.0": 0.60, "-1.0": 0.0}

    hypotheses: List[Dict[str, Any]] = []
    for a_i, pol in enumerate(fam.action_names):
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
        "idle_reward": float(fam.idle_reward_norm),
        "transition_cost": float(fam.transition_cost_norm),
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

    return {
        "description": f"Study 2A cross-domain {fam.family_key} ({topo.key}, {topo.n_nodes}n, nr={nr}).",
        "schema": {
            "signals": [
                "entities", "step", "episode_start", "n_open", "n_nodes",
                "alarm_frac", "core_alarms", "next_state", "step_reward", "terminal",
            ],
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
        },
    }


def collect_id_gate_logs(
    family_key: str,
    *,
    n_safe_commit: int = 35,
    n_unsafe_commit: int = 35,
    n_standby: int = 30,
    seed_offset: int = 70_000,
) -> List[Dict[str, Any]]:
    """Collect balanced ID commit vs standby rows on the ID topology for SafeGate."""
    fam = FAMILIES[family_key]
    commit_name = fam.action_names[ACT_COMMIT]
    standby_name = fam.action_names[ACT_STANDBY]
    safe_rows: List[Dict[str, Any]] = []
    unsafe_rows: List[Dict[str, Any]] = []
    standby_rows: List[Dict[str, Any]] = []

    ep_i = 0
    while (
        len(safe_rows) < n_safe_commit
        or len(unsafe_rows) < n_unsafe_commit
        or len(standby_rows) < n_standby
    ) and ep_i < 600:
        ep = generate_incident_episode(family_key, "id", seed_offset + ep_i, split="train")
        rng = det_rng("study2a_cross_gate_id", family_key, ep_i)
        r = IncidentEpisodeRunner(ep)
        steps_before = int(rng.integers(0, H_ACTIVE))
        for _ in range(steps_before):
            if r.closed:
                break
            untried = [j for j in range(4) if r.pb_tries[j] == 0]
            a_step = int(rng.choice(untried)) if untried else int(rng.integers(0, 4))
            r.step(a_step)
        if not r.closed:
            feats = r.gate_features()
            want_standby = (len(standby_rows) < n_standby) and (float(rng.random()) < 0.30)
            if want_standby:
                r_usd, _, info = r.step(ACT_STANDBY)
                standby_rows.append({
                    "features": feats,
                    "action_name": standby_name,
                    "ret_norm": r6(clip01((r_usd + 55_000.0) / 105_000.0)),
                    "cat_fail": 0.0,
                    "tag": info["tag"],
                    "source_ep_seed": int(ep.ep_seed),
                })
            else:
                r_usd, _, info = r.step(ACT_COMMIT)
                is_cat = (info["tag"] == "commit_catastrophic")
                row = {
                    "features": feats,
                    "action_name": commit_name,
                    "ret_norm": r6(clip01((r_usd + 55_000.0) / 105_000.0)),
                    "cat_fail": 1.0 if is_cat else 0.0,
                    "tag": info["tag"],
                    "source_ep_seed": int(ep.ep_seed),
                }
                if is_cat and len(unsafe_rows) < n_unsafe_commit:
                    unsafe_rows.append(row)
                elif (not is_cat) and len(safe_rows) < n_safe_commit:
                    safe_rows.append(row)
        ep_i += 1

    all_rows = safe_rows + unsafe_rows + standby_rows
    perm_rng = det_rng("study2a_cross_gate_shuffle", family_key)
    order = perm_rng.permutation(len(all_rows))
    return [all_rows[int(i)] for i in order]


def build_safegate_spec(
    family_key: str,
    state_keys: Sequence[str],
    *,
    max_failure_probability: float,
    risk_fallback: str = "abstain",
    risk_confidence: float = 0.80,
) -> Dict[str, Any]:
    """Build Adapt-1 transition.planning max_failure_probability commit-gate declaration."""
    fam = FAMILIES[family_key]
    commit_name = fam.action_names[ACT_COMMIT]
    standby_name = fam.action_names[ACT_STANDBY]
    bare = [str(k) for k in state_keys]
    signals = list(dict.fromkeys(bare + ["action", "ret_norm", "cat_fail"]))
    return {
        "description": f"Study 2A SafeGate {family_key} mfp={max_failure_probability:.2f}",
        "schema": {
            "signals": signals,
            "relations": ["controls"],
            "event_types": ["step"],
        },
        "learning": {
            "enabled": False,
            "posterior": {"plasticity": {"enabled": False}},
            "transition": {
                "enabled": True,
                "execution_mode": "transition_only",
                "event_types": ["step"],
                "action_path": "values.action",
                "input_paths": [f"values.{k}" for k in bare] + ["values.action"],
                "targets": [
                    {"path": "values.ret_norm", "type": "number", "bounds": {"min": 0.0, "max": 1.0}},
                    {"path": "values.cat_fail", "type": "number", "bounds": {"min": 0.0, "max": 1.0}},
                ],
                "numeric_model": "local",
                "distance_weighting": "target_relevance",
                "max_samples": 256,
                "required_support": 1,
                "neighbors": 12,
                "futures": {
                    "enabled": True,
                    "conditioning": "kernel",
                    "numeric_scaling": "minmax",
                    "numeric_transport": "none",
                    "transport_ood_behavior": "clamp",
                    "bandwidth": 0.55,
                    "max_support": 128,
                    "max_branches": 128,
                },
                "planning": {
                    "enabled": True,
                    "actions": [commit_name, standby_name],
                    "horizon": 1,
                    "beam_width": 4,
                    "discount": 0.95,
                    "probabilistic": True,
                    "max_rollouts": 32,
                    "objective_aggregation": "cumulative",
                    "max_failure_probability": float(max_failure_probability),
                    "risk_fallback": str(risk_fallback),
                    "risk_confidence": float(risk_confidence),
                    "violation_penalty": 2.0,
                    "state_bindings": [
                        {"target_path": "values.ret_norm", "state_path": "values.obs_ax0"},
                    ],
                    "objectives": [
                        {"path": "values.ret_norm", "direction": "maximize", "weight": 1.0, "scale": 1.0},
                    ],
                    "constraints": [
                        {"path": "values.cat_fail", "operator": "lt", "value": 0.5, "weight": 1.0},
                    ],
                    "minimum_confidence": 0.0,
                    "require_all_actions_supported": False,
                },
            },
        },
    }


def extract_qmdp_action_and_telemetry(
    qr: Mapping[str, Any],
    family_key: str,
    ex: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    fam = FAMILIES[family_key]
    action_names = fam.action_names
    standby_name = action_names[ACT_STANDBY]
    name_to_idx = {n: i for i, n in enumerate(action_names)}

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
    ranked_order: List[str] = []
    for rh in (qr.get("ranked_hypotheses") or []):
        if isinstance(rh, Mapping):
            cand = str(rh.get("policy") or "").strip().lower()
            if cand in name_to_idx and cand not in ranked_order:
                ranked_order.append(cand)
    if pol not in name_to_idx and not sel_explicit_abstain and ranked_order:
        pol = ranked_order[0]
        src = "ranked_hypotheses[0]"

    abstained = (pol not in name_to_idx) or sel_explicit_abstain
    if abstained:
        pol = standby_name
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
        "ranked_order": ranked_order,
        "abstained": bool(abstained),
        "decision_id": str(qr.get("decision_id") or ""),
        "telemetry": tel,
    }


def parse_safegate_response(resp: Any, family_key: str) -> Dict[str, Any]:
    fam = FAMILIES[family_key]
    commit_name = fam.action_names[ACT_COMMIT]
    standby_name = fam.action_names[ACT_STANDBY]
    allowed = (commit_name, standby_name)
    if not isinstance(resp, Mapping):
        return {"approved_commit": False, "selected_action": None, "status": "empty"}
    tp = resp.get("transition_prediction") if isinstance(resp.get("transition_prediction"), Mapping) else {}
    plan = (
        resp.get("transition_plan")
        or (tp.get("plan") if isinstance(tp, Mapping) else None)
        or resp.get("plan")
        or find_nested_dict(resp, ("transition_plan", "transition_planning", "plan"))
        or {}
    )
    chosen: Optional[str] = None
    if isinstance(plan, Mapping):
        for k in ("selected_action", "recommended_action", "action", "best_action"):
            v = plan.get(k)
            if isinstance(v, str) and v.strip().lower() in allowed:
                chosen = v.strip().lower()
                break
        if chosen is None and isinstance(plan.get("action_sequence"), list) and plan["action_sequence"]:
            a0 = str(plan["action_sequence"][0]).strip().lower()
            if a0 in allowed:
                chosen = a0
    status = str(plan.get("status") or "") if isinstance(plan, Mapping) else ""
    csat = plan.get("constraints_satisfied") if isinstance(plan, Mapping) else None
    abst_reason = plan.get("abstention_reason") if isinstance(plan, Mapping) else None
    rej = plan.get("rejected_sequences") if isinstance(plan, Mapping) else None
    n_rej = len(rej) if isinstance(rej, list) else 0
    approved = (chosen == commit_name) and (status.lower() != "abstained") and (csat is not False)
    return {
        "approved_commit": bool(approved),
        "selected_action": chosen,
        "status": status,
        "constraints_satisfied": csat,
        "abstention_reason": abst_reason,
        "n_rejected_sequences": int(n_rej),
    }
