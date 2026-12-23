"""Dynamic Programming (Optimal Stopping) optimizer for Wuthering Waves Echo enhancement.

Based on official Kuro Games substat mechanics:
- 13 distinct substats, sampled uniformly without replacement across 5 slots (+5/+10/+15/+20/+25).
- CRIT Rate (6.3%..10.5%) and CRIT DMG / 2 (6.3%..10.5%) follow the exact 8-tier distribution:
    6.3% (23.33%), 6.9% (23.33%), 7.5% (23.33%),
    8.1% (8.00%),  8.7% (8.00%),  9.3% (8.00%),
    9.9% (3.00%), 10.5% (3.00%).
- Cumulative EXP per stage: 4500, 16500, 40000, 79500, 143000.
- Recycle refund: ~75% EXP (floored to 500 -> 3000, 12000, 30000, 59500, 106500), 30% Tuners (3, 6, 9, 12, 15).
- Incremental net cost if recycled upon failure:
    EXP (k):   1.5, 3.0, 5.5, 10.0, 16.5  (total 36.5k)
    Tuners:    7,   7,   7,   7,    7     (total 35)
    Echoes:    1 on stage 0->1, 0 thereafter.
- If kept at +25 (success), the recycled portion is not refunded (+106.5k EXP, +15 Tuners).
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

TOTAL_SUBSTATS = 13

# 8-tier CRIT Rate values (CRIT DMG / 2 has identical values and probabilities)
CRIT_TIERS: Tuple[float, ...] = (6.3, 6.9, 7.5, 8.1, 8.7, 9.3, 9.9, 10.5)
CRIT_PROBS: Tuple[float, ...] = (
    0.70 / 3.0,
    0.70 / 3.0,
    0.70 / 3.0,
    0.08,
    0.08,
    0.08,
    0.03,
    0.03,
)

# Incremental net EXP (in thousands) & Tuners per stage (0->1, 1->2, 2->3, 3->4, 4->5)
STAGE_NET_EXP_K: Tuple[float, ...] = (1.5, 3.0, 5.5, 10.0, 16.5)
STAGE_NET_TUNER: Tuple[float, ...] = (7.0, 7.0, 7.0, 7.0, 7.0)

# Non-refunded portion when keeping a +25 Echo
KEEP_EXTRA_EXP_K = 106.5
KEEP_EXTRA_TUNER = 15.0

OPTIMIZE_MODES: Dict[str, Dict] = {
    "balanced": {
        "label": "智能均衡（推荐：兼顾经验/打孔器/胚子）",
        "w_exp": 1.0,
        "w_tuner": 1.25,
        "w_echo": 6.0,
    },
    "save_tuner": {
        "label": "极省打孔器（后期调谐器紧缺推荐）",
        "w_exp": 0.4,
        "w_tuner": 10.0,
        "w_echo": 1.5,
    },
    "save_exp": {
        "label": "极省声骸经验（前期缺密音筒推荐）",
        "w_exp": 10.0,
        "w_tuner": 0.4,
        "w_echo": 1.5,
    },
    "save_echo": {
        "label": "极省声骸胚子（稀缺3C属伤推荐）",
        "w_exp": 0.5,
        "w_tuner": 0.5,
        "w_echo": 180.0,
    },
    "classic": {
        "label": "经典手动规则（不使用DP自动止损）",
        "w_exp": 0.0,
        "w_tuner": 0.0,
        "w_echo": 0.0,
    },
}


def snap_crit_tier(val: float) -> int:
    """Map a measured CRIT Rate (or CRIT DMG / 2) value to the nearest 0..7 tier index."""
    best_idx = 0
    best_diff = abs(val - CRIT_TIERS[0])
    for i, t in enumerate(CRIT_TIERS):
        diff = abs(val - t)
        if diff < best_diff:
            best_diff = diff
            best_idx = i
    return best_idx


def get_double_crit_total_options() -> List[Tuple[float, str]]:
    """Return all discrete (CRIT Rate + CRIT DMG/2) totals from the 8-tier distribution with cumulative pass rates."""
    dist: Dict[float, float] = {}
    for t1, p1 in zip(CRIT_TIERS, CRIT_PROBS):
        for t2, p2 in zip(CRIT_TIERS, CRIT_PROBS):
            s = round(t1 + t2, 1)
            dist[s] = dist.get(s, 0.0) + p1 * p2

    totals = sorted(dist.keys())
    options: List[Tuple[float, str]] = []
    for t in totals:
        cum_prob = sum(p for s, p in dist.items() if s + 1e-6 >= t) * 100.0
        if abs(t - 12.6) < 0.05:
            tag = "最低双1档"
        elif abs(t - 13.8) < 0.05:
            tag = "双2档·默认"
        elif abs(t - 15.0) < 0.05:
            tag = "双3档"
        elif abs(t - 16.2) < 0.05:
            tag = "双4档"
        elif abs(t - 17.4) < 0.05:
            tag = "双5档"
        elif abs(t - 18.6) < 0.05:
            tag = "双6档"
        elif abs(t - 19.8) < 0.05:
            tag = "双7档"
        elif abs(t - 21.0) < 0.05:
            tag = "双满8档"
        else:
            step_idx = round((t - 12.6) / 0.6)
            low_tier = max(1, (step_idx // 2) + 1)
            high_tier = min(8, low_tier + 1)
            tag = f"{low_tier}+{high_tier}档"
        prob_str = f"{cum_prob:.2f}%" if cum_prob < 1.0 else f"{cum_prob:.1f}%"
        options.append((t, f"{t:.1f} ({tag} | 双爆达标率 {prob_str})"))
    return options


@dataclass
class StrategyStats:
    success_prob: float
    expected_echoes: float
    expected_tuners: float
    expected_exp_k: float
    weighted_cost: float


class EchoDPOptimizer:
    """Computes the exact optimal stopping policy for a given Echo rule & resource preference."""

    def __init__(
        self,
        need_double_crit: bool,
        min_crit_total: float,
        min_valid_count: int,
        valid_stats: List[str],
        mode: str = "balanced",
    ):
        self.need_double_crit = bool(need_double_crit)
        self.min_crit_total = float(min_crit_total)
        self.min_valid_count = int(min_valid_count)
        self.valid_stats = set(valid_stats or [])
        self.mode = mode if mode in OPTIMIZE_MODES else "balanced"

        self.cr_is_valid = "暴击" in self.valid_stats
        self.cd_is_valid = "暴击伤害" in self.valid_stats
        self.other_valid_pool = len(self.valid_stats - {"暴击", "暴击伤害"})
        self.invalid_pool = TOTAL_SUBSTATS - len(self.valid_stats)

        weights = OPTIMIZE_MODES[self.mode]
        self.w_exp = weights["w_exp"]
        self.w_tuner = weights["w_tuner"]
        self.w_echo = weights["w_echo"]

        # Map state (k, cr_tier, cd_tier, v_other) -> bool (True = continue, False = discard)
        self.policy: Dict[Tuple[int, int, int, int], bool] = {}
        self.optimal_stats: Optional[StrategyStats] = None
        self.naive_stats: Optional[StrategyStats] = None

        if self.mode != "classic":
            self._solve()

    def _is_goal_state(self, cr: int, cd: int, v_other: int) -> bool:
        has_cr = cr >= 0
        has_cd = cd >= 0
        if self.need_double_crit and not (has_cr and has_cd):
            return False
        if has_cr and has_cd:
            total_crit = CRIT_TIERS[cr] + CRIT_TIERS[cd]
            if total_crit + 1e-6 < self.min_crit_total:
                return False
        valid_count = v_other + (1 if (has_cr and self.cr_is_valid) else 0) + (
            1 if (has_cd and self.cd_is_valid) else 0
        )
        return valid_count >= self.min_valid_count

    def _can_ever_succeed(self, k: int, cr: int, cd: int, v_other: int) -> bool:
        """Hard feasibility check (used for both DP pruning and naive baseline)."""
        rem = 5 - k
        has_cr = cr >= 0
        has_cd = cd >= 0
        if self.need_double_crit:
            missing = (0 if has_cr else 1) + (0 if has_cd else 1)
            if rem < missing:
                return False
        if has_cr and has_cd:
            if CRIT_TIERS[cr] + CRIT_TIERS[cd] + 1e-6 < self.min_crit_total:
                return False
        elif has_cr and self.need_double_crit:
            if CRIT_TIERS[cr] + CRIT_TIERS[-1] + 1e-6 < self.min_crit_total:
                return False
        elif has_cd and self.need_double_crit:
            if CRIT_TIERS[cd] + CRIT_TIERS[-1] + 1e-6 < self.min_crit_total:
                return False

        cur_valid = v_other + (1 if (has_cr and self.cr_is_valid) else 0) + (
            1 if (has_cd and self.cd_is_valid) else 0
        )
        rem_valid_in_pool = (
            (1 if (not has_cr and self.cr_is_valid) else 0)
            + (1 if (not has_cd and self.cd_is_valid) else 0)
            + max(0, self.other_valid_pool - v_other)
        )
        max_possible_valid = cur_valid + min(rem, rem_valid_in_pool)
        return max_possible_valid >= self.min_valid_count

    def _transitions(self, k: int, cr: int, cd: int, v_other: int):
        """Yield (prob, next_state) for opening slot k+1."""
        rem_pool = TOTAL_SUBSTATS - k
        if rem_pool <= 0:
            return
        inv_drawn = k - (1 if cr >= 0 else 0) - (1 if cd >= 0 else 0) - v_other
        rem_other_valid = self.other_valid_pool - v_other
        rem_invalid = self.invalid_pool - inv_drawn

        if cr < 0:
            p_cr = 1.0 / rem_pool
            for tier, tp in enumerate(CRIT_PROBS):
                yield p_cr * tp, (k + 1, tier, cd, v_other)

        if cd < 0:
            p_cd = 1.0 / rem_pool
            for tier, tp in enumerate(CRIT_PROBS):
                yield p_cd * tp, (k + 1, cr, tier, v_other)

        if rem_other_valid > 0:
            yield rem_other_valid / rem_pool, (k + 1, cr, cd, v_other + 1)

        if rem_invalid > 0:
            yield rem_invalid / rem_pool, (k + 1, cr, cd, v_other)

    def _stage_cost(self, stage_idx: int) -> float:
        c = self.w_exp * STAGE_NET_EXP_K[stage_idx] + self.w_tuner * STAGE_NET_TUNER[stage_idx]
        if stage_idx == 0:
            c += self.w_echo
        return c

    def _keep_extra_cost(self) -> float:
        return self.w_exp * KEEP_EXTRA_EXP_K + self.w_tuner * KEEP_EXTRA_TUNER

    def _reachable_states_by_k(self) -> List[List[Tuple[int, int, int, int]]]:
        levels: List[set] = [set() for _ in range(6)]
        levels[0].add((0, -1, -1, 0))
        for k in range(5):
            for st in levels[k]:
                for _, nxt in self._transitions(*st):
                    levels[k + 1].add(nxt)
        return [list(lv) for lv in levels]

    def _evaluate_policy(
        self,
        levels: List[List[Tuple[int, int, int, int]]],
        policy: Dict[Tuple[int, int, int, int], bool],
    ) -> StrategyStats:
        """Exact forward/backward evaluation of expected resources per succeeded Echo."""
        prob_succ: Dict[Tuple[int, int, int, int], float] = {}
        exp_echo: Dict[Tuple[int, int, int, int], float] = {}
        exp_tuner: Dict[Tuple[int, int, int, int], float] = {}
        exp_exp_k: Dict[Tuple[int, int, int, int], float] = {}

        for st in levels[5]:
            ok = self._is_goal_state(st[1], st[2], st[3])
            prob_succ[st] = 1.0 if ok else 0.0
            exp_echo[st] = 0.0
            exp_tuner[st] = KEEP_EXTRA_TUNER if ok else 0.0
            exp_exp_k[st] = KEEP_EXTRA_EXP_K if ok else 0.0

        for k in range(4, -1, -1):
            for st in levels[k]:
                if k > 0 and not policy.get(st, False):
                    prob_succ[st] = 0.0
                    exp_echo[st] = 0.0
                    exp_tuner[st] = 0.0
                    exp_exp_k[st] = 0.0
                    continue
                ps = 0.0
                ee = 1.0 if k == 0 else 0.0
                et = STAGE_NET_TUNER[k]
                ex = STAGE_NET_EXP_K[k]
                for p, nxt in self._transitions(*st):
                    ps += p * prob_succ[nxt]
                    ee += p * exp_echo[nxt]
                    et += p * exp_tuner[nxt]
                    ex += p * exp_exp_k[nxt]
                prob_succ[st] = ps
                exp_echo[st] = ee
                exp_tuner[st] = et
                exp_exp_k[st] = ex

        s0 = (0, -1, -1, 0)
        p0 = prob_succ[s0]
        if p0 <= 1e-12:
            return StrategyStats(0.0, float("inf"), float("inf"), float("inf"), float("inf"))
        e_echo = exp_echo[s0] / p0
        e_tuner = exp_tuner[s0] / p0
        e_exp = exp_exp_k[s0] / p0
        w_cost = self.w_echo * e_echo + self.w_tuner * e_tuner + self.w_exp * e_exp
        return StrategyStats(p0, e_echo, e_tuner, e_exp, w_cost)

    def _solve(self):
        levels = self._reachable_states_by_k()

        # 1. Baseline: naive policy (continue whenever theoretically feasible)
        naive_policy: Dict[Tuple[int, int, int, int], bool] = {}
        for k in range(1, 5):
            for st in levels[k]:
                naive_policy[st] = self._can_ever_succeed(*st)
        self.naive_stats = self._evaluate_policy(levels, naive_policy)

        if self.naive_stats.success_prob <= 1e-12:
            self.policy = naive_policy
            self.optimal_stats = self.naive_stats
            return

        # 2. Dinkelbach iteration to find exact optimal stopping policy minimizing weighted cost per success
        lam = self.naive_stats.weighted_cost
        keep_extra = self._keep_extra_cost()
        best_policy = naive_policy

        for _ in range(25):
            V: Dict[Tuple[int, int, int, int], float] = {}
            cur_policy: Dict[Tuple[int, int, int, int], bool] = {}

            for st in levels[5]:
                if self._is_goal_state(st[1], st[2], st[3]):
                    V[st] = lam - keep_extra
                else:
                    V[st] = 0.0

            for k in range(4, 0, -1):
                c_step = self._stage_cost(k)
                for st in levels[k]:
                    if not self._can_ever_succeed(*st):
                        V[st] = 0.0
                        cur_policy[st] = False
                        continue
                    q = -c_step + sum(p * V[nxt] for p, nxt in self._transitions(*st))
                    if q >= -1e-9:
                        V[st] = q
                        cur_policy[st] = True
                    else:
                        V[st] = 0.0
                        cur_policy[st] = False

            new_stats = self._evaluate_policy(levels, cur_policy)
            best_policy = cur_policy
            if abs(new_stats.weighted_cost - lam) < 1e-6:
                lam = new_stats.weighted_cost
                break
            lam = new_stats.weighted_cost

        self.policy = best_policy
        self.optimal_stats = self._evaluate_policy(levels, best_policy)

    def should_continue(
        self,
        total_count: int,
        crit_rate_val: Optional[float],
        crit_dmg_val: Optional[float],
        other_valid_count: int,
    ) -> Tuple[bool, str]:
        """Query DP policy at current slot count (1..4). Returns (keep_going, reason)."""
        cr = snap_crit_tier(crit_rate_val) if crit_rate_val is not None else -1
        cd = snap_crit_tier(crit_dmg_val / 2.0) if crit_dmg_val is not None else -1
        st = (total_count, cr, cd, other_valid_count)

        if not self._can_ever_succeed(*st):
            return False, "DP_理论无法达标"

        if total_count >= 5:
            ok = self._is_goal_state(cr, cd, other_valid_count)
            return ok, "" if ok else "DP_满级未达标"

        keep = self.policy.get(st, False)
        if keep:
            return True, ""
        return False, f"DP止损_+{total_count * 5}性价比不足"

    def format_summary(self) -> str:
        """Return a human-readable summary of expected cost, savings, and per-stage stopping advice."""
        if self.mode == "classic":
            return "当前为经典手动规则模式，按上方手动勾选条件逐条判定。"
        if not self.optimal_stats or self.optimal_stats.success_prob <= 1e-12:
            return "当前规则组合在理论上无法达成，请适当放宽条件。"

        opt = self.optimal_stats
        nav = self.naive_stats
        exp_save = (1.0 - opt.expected_exp_k / nav.expected_exp_k) * 100.0 if nav.expected_exp_k > 0 else 0.0
        tuner_save = (1.0 - opt.expected_tuners / nav.expected_tuners) * 100.0 if nav.expected_tuners > 0 else 0.0
        echo_diff = (opt.expected_echoes / nav.expected_echoes - 1.0) * 100.0 if nav.expected_echoes > 0 else 0.0

        # Summarize per-stage behavior for quick intuition
        hints = []
        if not self.policy.get((1, -1, -1, 0), False):
            hints.append("+5歪无效直接弃")
        elif not self.policy.get((2, -1, -1, 0), False):
            hints.append("+10全歪无效弃")
        elif not self.policy.get((3, -1, -1, 0), False):
            hints.append("+15无双爆且0有效弃")

        if self.other_valid_pool >= 1 and not self.policy.get((1, -1, -1, 1), False):
            hints.append("+5非双爆直接弃")
        if not self.policy.get((1, 0, -1, 0), False):
            min_t = next((CRIT_TIERS[i] for i in range(8) if self.policy.get((1, i, -1, 0), False)), None)
            if min_t:
                hints.append(f"+5单暴<{min_t}%弃")
        if self.other_valid_pool >= 1 and not self.policy.get((2, -1, -1, 1), False):
            hints.append("+10无双爆且≤1有效弃")
        if self.other_valid_pool >= 2 and not self.policy.get((2, -1, -1, 2), False):
            hints.append("+10无双爆直接弃")
        elif self.other_valid_pool >= 1 and not self.policy.get((3, -1, -1, 1), False):
            hints.append("+15无双爆且≤1有效弃")

        hint_str = "；".join(hints) if hints else "宽松追梦（仅在理论无法达标时弃）"

        return (
            f"预计每毕业1件消耗：{opt.expected_echoes:.1f} 胚子（{echo_diff:+.0f}%） | "
            f"{opt.expected_tuners:.0f} 净打孔器（省 {tuner_save:.1f}%） | "
            f"{opt.expected_exp_k / 10:.1f}万 净经验（省 {exp_save:.1f}%）\n"
            f"DP 自动止损策略要点：{hint_str}"
        )
