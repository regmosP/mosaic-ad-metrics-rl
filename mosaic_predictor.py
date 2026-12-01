"""Trainable MOSAIC predictor with interactions and a maintenance bandit.

Dependency: numpy>=1.24
Inputs are numeric, already encoded feature matrices. This is a transparent
linear baseline intended as a runnable end-to-end starting point; replace the
linear heads with a neural encoder while keeping labels, reward and policy API.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


TASKS = ("ctr", "cvr", "cpe", "ltv")
EPS = 1e-8


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z))


def _softplus(z: np.ndarray) -> np.ndarray:
    return np.logaddexp(0.0, np.clip(z, -35.0, 35.0)) + 1e-5


def _finite_rows(x: np.ndarray) -> np.ndarray:
    return np.all(np.isfinite(x), axis=1)


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 80
    learning_rate: float = 0.03
    l2: float = 1e-4
    batch_size: int = 512
    grad_clip: float = 5.0
    delay_rate_min: float = 1e-4
    beta1: float = 0.9
    beta2: float = 0.999
    adam_epsilon: float = 1e-8
    anchor_strength: float = 0.01


@dataclass(frozen=True)
class MaintenanceAction:
    """Pre-registered maintenance configuration selected by the bandit."""
    name: str
    learning_rate: float
    epochs: int
    task_weights: tuple[float, float, float, float]
    anchor_strength: float = 0.01


DEFAULT_ACTIONS = (
    MaintenanceAction("conservative", 0.01, 40, (1.0, 1.0, 1.0, 0.5)),
    MaintenanceAction("balanced", 0.03, 80, (1.0, 1.0, 1.0, 1.0)),
    MaintenanceAction("fast_adapt", 0.06, 50, (1.0, 1.2, 1.0, 1.0)),
)


class MOSAICPredictor:
    """Four-head linear model, trained with NumPy mini-batch SGD.

    Required y keys:
      ctr: [N] click labels (NaN means unavailable)
      cpe: [N] engagement labels (NaN means unavailable)
      cvr: [N] final conversion labels for clicked users (NaN if unavailable)
      cvr_delay: [N] click-to-conversion time for observed conversions
      cvr_followup: [N] observed follow-up time for clicked non-conversions
      cvr_event: [N] 1 if conversion observed, 0 if right-censored
      clicked: [N] click indicator; CVR is trained only on clicked rows
      ltv: [N] nonnegative value over a fixed, fully matured horizon H

    CVR uses a feature-conditioned Weibull delay distribution, initialized to
    exponential shape 1. LTV uses squared error on log1p(value).
    """

    def __init__(self, config: TrainConfig | None = None):
        self.config = config or TrainConfig()
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.params_: dict[str, np.ndarray] = {}
        self.optimizer_state_: dict[str, dict[str, np.ndarray]] = {}
        self.optimizer_step_: int = 0
        self.pair_i_: np.ndarray | None = None
        self.pair_j_: np.ndarray | None = None
        self.use_missing_indicators_: bool = True
        self.temperatures_: dict[str, float] = {"ctr": 1.0, "cpe": 1.0, "cvr": 1.0}

    @staticmethod
    def _add_bias(x: np.ndarray) -> np.ndarray:
        return np.concatenate([x, np.ones((len(x), 1), dtype=np.float64)], axis=1)

    def _prepare_x(self, x: np.ndarray, fit: bool = False) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2:
            raise ValueError("X must be a 2D numeric feature matrix")
        missing = ~np.isfinite(x)
        x = np.where(np.isfinite(x), x, np.nan)
        if fit:
            self.mean_ = np.nanmean(x, axis=0)
            self.mean_ = np.where(np.isfinite(self.mean_), self.mean_, 0.0)
            filled = np.where(np.isnan(x), self.mean_, x)
            self.scale_ = np.std(filled, axis=0)
            self.scale_ = np.where(self.scale_ < 1e-8, 1.0, self.scale_)
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("model is not fitted")
        x = np.where(np.isnan(x), self.mean_, x)
        z = (x - self.mean_) / self.scale_
        # Preserve missingness as signal instead of only mean-imputing it away.
        if self.use_missing_indicators_:
            z = np.concatenate([z, missing.astype(np.float64)], axis=1)
        if fit:
            count = min(1000, z.shape[1] * (z.shape[1] - 1) // 2)
            if count == z.shape[1] * (z.shape[1] - 1) // 2:
                self.pair_i_, self.pair_j_ = np.triu_indices(z.shape[1], k=1)
            else:
                rng = np.random.default_rng(2026)
                pairs: set[tuple[int, int]] = set()
                while len(pairs) < count:
                    i, j = rng.integers(0, z.shape[1], size=2)
                    if i != j:
                        pairs.add((min(int(i), int(j)), max(int(i), int(j))))
                ordered = sorted(pairs)
                self.pair_i_ = np.asarray([p[0] for p in ordered], dtype=np.int64)
                self.pair_j_ = np.asarray([p[1] for p in ordered], dtype=np.int64)
        if self.pair_i_ is not None and len(self.pair_i_):
            z = np.concatenate([z, z[:, self.pair_i_] * z[:, self.pair_j_]], axis=1)
        return self._add_bias(z)

    def _init_params(self, dim: int, seed: int, ltv_horizons: int = 1) -> None:
        rng = np.random.default_rng(seed)
        self.params_ = {
            "ctr": rng.normal(0, 0.01, dim),
            "cpe": rng.normal(0, 0.01, dim),
            "cpe_cost": rng.normal(0, 0.01, dim),
            "cvr": rng.normal(0, 0.01, dim),
            "delay": rng.normal(0, 0.01, dim),
            "shape": rng.normal(0, 0.005, dim),
            "ltv": rng.normal(0, 0.01, (dim, ltv_horizons)),
        }
        # Initial exponential event rate corresponds approximately to 7 days.
        self.params_["delay"][-1] = np.log(1.0 / 7.0)
        # softplus(raw) ~= 1 initially, recovering the exponential model.
        self.params_["shape"][-1] = np.log(np.expm1(1.0))

    @staticmethod
    def _labels(y: Mapping[str, Any], key: str, n: int) -> np.ndarray:
        if key not in y:
            return np.full(n, np.nan, dtype=np.float64)
        a = np.asarray(y[key], dtype=np.float64).reshape(-1)
        if len(a) != n:
            raise ValueError(f"label {key!r} length does not match X")
        return a

    @staticmethod
    def _bce_grad(z: np.ndarray, target: np.ndarray) -> np.ndarray:
        return _sigmoid(z) - target

    def fit(
        self,
        x: np.ndarray,
        y: Mapping[str, Any],
        *,
        action: MaintenanceAction | None = None,
        sample_weight: np.ndarray | None = None,
        warm_start: bool = False,
        seed: int = 7,
    ) -> "MOSAICPredictor":
        action = action or DEFAULT_ACTIONS[1]
        cfg = TrainConfig(
            epochs=action.epochs,
            learning_rate=action.learning_rate,
            l2=self.config.l2,
            batch_size=self.config.batch_size,
            grad_clip=self.config.grad_clip,
            delay_rate_min=self.config.delay_rate_min,
            anchor_strength=action.anchor_strength,
        )
        if warm_start and not self.params_:
            raise RuntimeError("warm_start requires an already fitted model")
        xb = self._prepare_x(x, fit=not warm_start)
        n, d = xb.shape
        labels = {k: self._labels(y, k, n) for k in
                  ("ctr", "cpe", "cpe_cost", "cvr", "cvr_delay", "cvr_followup",
                   "cvr_event", "clicked")}
        ltv_key = "ltv_horizons" if "ltv_horizons" in y else "ltv"
        ltv_targets = np.asarray(y.get(ltv_key, np.full(n, np.nan)), dtype=float)
        if ltv_targets.ndim == 1:
            ltv_targets = ltv_targets[:, None]
        if ltv_targets.ndim != 2 or ltv_targets.shape[0] != n:
            raise ValueError("ltv/ltv_horizons must have shape [N] or [N,H]")
        labels["ltv"] = ltv_targets
        if warm_start:
            if self.params_["ltv"].shape[1] != ltv_targets.shape[1]:
                raise ValueError("LTV horizon count changed during warm-start training")
        else:
            self._init_params(d, seed, ltv_targets.shape[1])
        sw = np.ones(n) if sample_weight is None else np.asarray(sample_weight, dtype=float).reshape(-1)
        if len(sw) != n or np.any(~np.isfinite(sw)) or np.any(sw < 0):
            raise ValueError("sample_weight must be finite, nonnegative and length N")
        task_weight = dict(zip(TASKS, action.task_weights))
        rng = np.random.default_rng(seed)

        masks: dict[str, np.ndarray] = {}
        for task in ("ctr", "cpe"):
            masks[task] = np.isfinite(labels[task]) & (sw > 0)
        masks["cpe_cost"] = (np.isfinite(labels["cpe_cost"]) &
                             (np.nan_to_num(labels["cpe"], nan=0.0) > 0) & (sw > 0))
        masks["ltv"] = np.any(np.isfinite(labels["ltv"]), axis=1) & (sw > 0)
        clicked = np.nan_to_num(labels["clicked"], nan=0.0) > 0
        event = np.nan_to_num(labels["cvr_event"], nan=0.0) > 0
        masks["cvr"] = clicked & np.isfinite(labels["cvr_event"]) & (
            (event & np.isfinite(labels["cvr_delay"])) |
            (~event & np.isfinite(labels["cvr_followup"]))
        ) & (sw > 0)
        # Full-impression ESMM term: unclicked rows are valid joint negatives;
        # clicked rows enter only when the conversion outcome is mature.
        esmm_mask = ((~clicked) & np.isfinite(labels["ctr"])) | (
            clicked & np.isfinite(labels["cvr"]) & (sw > 0)
        )
        for task in TASKS:
            if np.any(masks[task]):
                vals = labels[task][masks[task]] if task != "cvr" else np.ones(np.sum(masks[task]))
                if task in ("ctr", "cpe") and np.any((vals < 0) | (vals > 1)):
                    raise ValueError(f"{task} labels must be in [0,1]")
        if np.any(labels["ltv"][np.isfinite(labels["ltv"])] < 0):
            raise ValueError("LTV targets must be nonnegative")
        if np.any(labels["cpe_cost"][np.isfinite(labels["cpe_cost"])] < 0):
            raise ValueError("CPE cost targets must be nonnegative")
        if not any(np.any(v) for v in masks.values()):
            raise ValueError("no valid labeled rows")

        active = np.flatnonzero(np.logical_or.reduce(list(masks.values())))
        if warm_start and self.optimizer_state_:
            first_moment = {k: self.optimizer_state_["m"][k].copy() for k in self.params_}
            second_moment = {k: self.optimizer_state_["v"][k].copy() for k in self.params_}
            opt_step = self.optimizer_step_
            anchor_params = {k: v.copy() for k, v in self.params_.items()}
        else:
            first_moment = {k: np.zeros_like(v) for k, v in self.params_.items()}
            second_moment = {k: np.zeros_like(v) for k, v in self.params_.items()}
            opt_step = 0
            anchor_params = {}
        for _ in range(cfg.epochs):
            rng.shuffle(active)
            for start in range(0, len(active), cfg.batch_size):
                ids = active[start:start + cfg.batch_size]
                b = xb[ids]
                grads = {k: np.zeros_like(v) for k, v in self.params_.items()}
                norm_total = 0.0
                for task in TASKS:
                    m = masks[task][ids]
                    if not np.any(m):
                        continue
                    ii, xx = ids[m], b[m]
                    w = sw[ii]
                    denom = max(float(np.sum(w)), EPS)
                    norm_total += task_weight[task]
                    if task in ("ctr", "cpe"):
                        target = labels[task][ii]
                        z = xx @ self.params_[task]
                        gz = (w * self._bce_grad(z, target)) / denom
                        grads[task] += task_weight[task] * (xx.T @ gz)
                        if task == "cpe":
                            cm = masks["cpe_cost"][ids]
                            if np.any(cm):
                                ci = ids[cm]
                                cx = b[cm]
                                cw = sw[ci]
                                cden = max(float(cw.sum()), EPS)
                                ct = np.log1p(np.maximum(labels["cpe_cost"][ci], 0.0))
                                cp = cx @ self.params_["cpe_cost"]
                                grads["cpe_cost"] += task_weight["cpe"] * (
                                    cx.T @ (2.0*cw*(cp-ct)/cden)
                                )
                        if task == "ctr":
                            em = esmm_mask[ids]
                            if np.any(em):
                                ex, ei = b[em], ids[em]
                                click_p = _sigmoid(ex @ self.params_["ctr"])
                                conv_p = _sigmoid(ex @ self.params_["cvr"])
                                joint = np.clip(click_p * conv_p, EPS, 1-EPS)
                                target_joint = np.where(
                                    clicked[ei], np.nan_to_num(labels["cvr"][ei], nan=0.0), 0.0
                                )
                                ww = sw[ei]
                                den = max(float(ww.sum()), EPS)
                                dloss_dp = -target_joint / joint + (1-target_joint) / (1-joint)
                                # BCE(p_click * p_CVR, click-and-convert).
                                gctr = dloss_dp * joint * (1-click_p)
                                gcvr = dloss_dp * joint * (1-conv_p)
                                grads["ctr"] += task_weight["cvr"] * (ex.T @ (ww*gctr/den))
                                grads["cvr"] += task_weight["cvr"] * (ex.T @ (ww*gcvr/den))
                    elif task == "ltv":
                        target = np.log1p(labels["ltv"][ii])
                        pred = xx @ self.params_["ltv"]
                        valid = np.isfinite(target)
                        gz = np.where(valid, 2.0 * (pred - np.nan_to_num(target)), 0.0)
                        denom_h = np.maximum((valid * w[:, None]).sum(axis=0), EPS)
                        gz *= (w[:, None] / denom_h[None, :])
                        grads["ltv"] += task_weight[task] * (xx.T @ gz)
                    else:
                        ev = event[ii]
                        qz = xx @ self.params_["cvr"]
                        q = _sigmoid(qz)
                        delay_z = xx @ self.params_["delay"]
                        rate = np.maximum(_softplus(delay_z), cfg.delay_rate_min)
                        shape_z = xx @ self.params_["shape"]
                        shape = np.maximum(_softplus(shape_z), 0.1)
                        gq = np.zeros(len(ii), dtype=np.float64)
                        glograte = np.zeros(len(ii), dtype=np.float64)
                        gshape = np.zeros(len(ii), dtype=np.float64)
                        if np.any(ev):
                            dd = np.maximum(labels["cvr_delay"][ii[ev]], 1e-6)
                            logrt = np.log(rate[ev]) + np.log(dd)
                            hazard = np.exp(np.clip(shape[ev] * logrt, -50.0, 50.0))
                            gq[ev] = q[ev] - 1.0
                            glograte[ev] = -shape[ev] + shape[ev] * hazard
                            gshape[ev] = -1.0/shape[ev] - logrt + hazard*logrt
                        ce = ~ev
                        if np.any(ce):
                            tau = np.maximum(labels["cvr_followup"][ii[ce]], 0.0)
                            logrt = np.log(rate[ce]) + np.log(np.maximum(tau, 1e-8))
                            hazard = np.exp(np.clip(shape[ce] * logrt, -50.0, 50.0))
                            surv = np.exp(-np.minimum(hazard, 50.0))
                            denom_l = np.maximum(1.0 - q[ce] + q[ce] * surv, EPS)
                            gq[ce] = q[ce] * (1.0 - q[ce]) * (1.0 - surv) / denom_l
                            common = q[ce] * surv / denom_l
                            glograte[ce] = common * shape[ce] * hazard
                            gshape[ce] = common * hazard * logrt
                        gq = w * gq / denom
                        glograte = w * glograte / denom
                        gshape = w * gshape / denom
                        grads["cvr"] += task_weight[task] * (xx.T @ gq)
                        # Convert derivatives wrt log-rate and shape to raw logits.
                        grads["delay"] += task_weight[task] * (
                            xx.T @ (glograte * _sigmoid(delay_z) / rate)
                        )
                        grads["shape"] += task_weight[task] * (
                            xx.T @ (gshape * _sigmoid(shape_z))
                        )
                if norm_total <= 0:
                    continue
                opt_step += 1
                grads = {k: g / norm_total for k, g in grads.items()}
                if warm_start and cfg.anchor_strength > 0:
                    for key in grads:
                        grads[key] += cfg.anchor_strength * (self.params_[key] - anchor_params[key])
                global_norm = np.sqrt(sum(float(np.sum(g*g)) for g in grads.values()))
                clip_scale = min(1.0, cfg.grad_clip / max(global_norm, EPS))
                for key in grads:
                    grad = grads[key] * clip_scale
                    first_moment[key] = cfg.beta1 * first_moment[key] + (1-cfg.beta1) * grad
                    second_moment[key] = cfg.beta2 * second_moment[key] + (1-cfg.beta2) * grad**2
                    mhat = first_moment[key] / (1-cfg.beta1**opt_step)
                    vhat = second_moment[key] / (1-cfg.beta2**opt_step)
                    # Decoupled weight decay; leave the final bias coefficient unregularized.
                    self.params_[key][:-1] *= (1.0 - cfg.learning_rate * cfg.l2)
                    self.params_[key] -= cfg.learning_rate * mhat / (np.sqrt(vhat) + cfg.adam_epsilon)
        if warm_start:
            # Updating logits invalidates previously fitted temperature scalers.
            self.temperatures_ = {"ctr": 1.0, "cpe": 1.0, "cvr": 1.0}
        self.optimizer_state_ = {"m": first_moment, "v": second_moment}
        self.optimizer_step_ = opt_step
        return self

    def predict(self, x: np.ndarray) -> dict[str, np.ndarray]:
        xb = self._prepare_x(x)
        pctr = _sigmoid((xb @ self.params_["ctr"]) / self.temperatures_["ctr"])
        pcpe = _sigmoid((xb @ self.params_["cpe"]) / self.temperatures_["cpe"])
        cpe_cost = np.maximum(np.expm1(np.clip(xb @ self.params_["cpe_cost"], -20, 30)), 0.0)
        pcvr = _sigmoid((xb @ self.params_["cvr"]) / self.temperatures_["cvr"])
        rate = np.maximum(_softplus(xb @ self.params_["delay"]), self.config.delay_rate_min)
        shape = np.maximum(_softplus(xb @ self.params_["shape"]), 0.1)
        ltv_log = xb @ self.params_["ltv"]
        ltv_mean = np.maximum(np.expm1(np.clip(ltv_log, -20, 30)), 0.0)

        def cvr_by_horizon(horizon_days: Any) -> np.ndarray:
            h = np.maximum(np.asarray(horizon_days, dtype=float), 0.0)
            if h.ndim == 1:
                logrt = np.log(rate[:, None]) + np.log(np.maximum(h[None, :], 1e-12))
                sh = shape[:, None]
                base = pcvr[:, None]
            else:
                logrt = np.log(rate) + np.log(np.maximum(h, 1e-12))
                sh = shape
                base = pcvr
            hazard = np.exp(np.clip(sh * logrt, -50.0, 50.0))
            return base * (1.0 - np.exp(-hazard))

        return {
            "ctr": pctr,
            "cpe_engagement": pcpe,
            "cpe_cost_given_engagement": cpe_cost,
            "cpe_expected_spend_per_impression": pcpe * cpe_cost,
            "cvr_click_to_conversion": pcvr,
            "cvr_delay_rate": rate,
            "cvr_delay_shape": shape,
            "cvr_probability_by_horizon": cvr_by_horizon,
            "ltv_mean": ltv_mean[:, 0] if ltv_mean.shape[1] == 1 else ltv_mean,
            "ltv_by_horizon": ltv_mean,
        }

    @staticmethod
    def _fit_temperature(logits: np.ndarray, target: np.ndarray) -> float:
        """Choose a scalar temperature by held-out binary log loss."""
        best_t, best_loss = 1.0, float("inf")
        for temp in np.exp(np.linspace(np.log(0.15), np.log(6.0), 121)):
            p = np.clip(_sigmoid(logits / temp), EPS, 1-EPS)
            loss = float(np.mean(-(target*np.log(p)+(1-target)*np.log(1-p))))
            if loss < best_loss:
                best_t, best_loss = float(temp), loss
        return best_t

    def calibrate(self, x: np.ndarray, y: Mapping[str, Any]) -> "MOSAICPredictor":
        """Fit temperatures on a time-later calibration set, separate from test."""
        xb = self._prepare_x(x)
        for task in ("ctr", "cpe", "cvr"):
            if task not in y:
                continue
            target = np.asarray(y[task], dtype=float).reshape(-1)
            if len(target) != len(xb):
                raise ValueError(f"calibration label {task!r} length mismatch")
            mask = np.isfinite(target)
            if task == "cvr" and "clicked" in y:
                mask &= np.asarray(y["clicked"], dtype=float).reshape(-1) > 0
            if np.any(mask):
                logits = xb[mask] @ self.params_[task]
                self.temperatures_[task] = self._fit_temperature(logits, target[mask])
        return self

    def save(self, path: str | Path) -> None:
        if self.mean_ is None:
            raise RuntimeError("cannot save an unfitted model")
        path = Path(path)
        np.savez_compressed(
            path, mean=self.mean_, scale=self.scale_,
            **{f"param_{k}": v for k, v in self.params_.items()},
            pair_i=np.array([] if self.pair_i_ is None else self.pair_i_, dtype=np.int64),
            pair_j=np.array([] if self.pair_j_ is None else self.pair_j_, dtype=np.int64),
            feature_version=np.array(2, dtype=np.int64),
            temperatures=np.array(json.dumps(self.temperatures_)),
            optimizer_step=np.array(self.optimizer_step_, dtype=np.int64),
            **{f"opt_m_{k}": v for k, v in self.optimizer_state_.get("m", {}).items()},
            **{f"opt_v_{k}": v for k, v in self.optimizer_state_.get("v", {}).items()},
            config=np.array(json.dumps(asdict(self.config))),
        )

    @classmethod
    def load(cls, path: str | Path) -> "MOSAICPredictor":
        with np.load(path, allow_pickle=False) as z:
            obj = cls(TrainConfig(**json.loads(str(z["config"]))))
            obj.mean_, obj.scale_ = z["mean"], z["scale"]
            version = int(z["feature_version"]) if "feature_version" in z.files else 1
            obj.use_missing_indicators_ = version >= 2
            obj.pair_i_ = z["pair_i"] if "pair_i" in z.files else np.array([], dtype=np.int64)
            obj.pair_j_ = z["pair_j"] if "pair_j" in z.files else np.array([], dtype=np.int64)
            obj.temperatures_ = (json.loads(str(z["temperatures"]))
                                 if "temperatures" in z.files else {"ctr": 1., "cpe": 1., "cvr": 1.})
            keys = ("ctr", "cpe", "cpe_cost", "cvr", "delay", "shape", "ltv")
            obj.params_ = {k: z[f"param_{k}"] for k in keys if f"param_{k}" in z.files}
            if "cpe_cost" not in obj.params_:
                obj.params_["cpe_cost"] = np.zeros_like(obj.params_["cpe"])
            if "shape" not in obj.params_:
                obj.params_["shape"] = np.zeros_like(obj.params_["delay"])
                obj.params_["shape"][-1] = np.log(np.expm1(1.0))
            if obj.params_["ltv"].ndim == 1:
                obj.params_["ltv"] = obj.params_["ltv"][:, None]
            if "optimizer_step" in z.files:
                obj.optimizer_step_ = int(z["optimizer_step"])
                obj.optimizer_state_ = {
                    "m": {k: z[f"opt_m_{k}"] for k in obj.params_ if f"opt_m_{k}" in z.files},
                    "v": {k: z[f"opt_v_{k}"] for k in obj.params_ if f"opt_v_{k}" in z.files},
                }
        return obj


class SafeMaintenanceBandit:
    """LinUCB contextual bandit for selecting pre-registered train configs.

    Collect support with choose(state, warmup=True) only in controlled
    shadow/canary. Then call choose(state), execute the configuration, evaluate on a
    matured temporal validation cohort, then observe(state, action, reward).
    The incumbent action is used until support and a conservative reward LCB
    clear the configured safety threshold. This is a one-step RL/bandit policy.
    """

    def __init__(self, actions: Sequence[MaintenanceAction] = DEFAULT_ACTIONS,
                 ridge: float = 1.0, exploration: float = 0.2,
                 min_support: int = 30, safety_lcb: float = -0.01,
                 incumbent: str = "balanced"):
        if not actions:
            raise ValueError("at least one action is required")
        self.actions = tuple(actions)
        self.ridge = ridge
        self.exploration = exploration
        self.min_support = min_support
        self.safety_lcb = safety_lcb
        self.incumbent = incumbent if incumbent in {a.name for a in actions} else actions[0].name
        self.dim: int | None = None
        self.A: dict[str, np.ndarray] = {}
        self.b: dict[str, np.ndarray] = {}
        self.count: dict[str, int] = {a.name: 0 for a in self.actions}
        self.rewards: dict[str, list[float]] = {a.name: [] for a in self.actions}
        self.interaction_log: list[dict[str, Any]] = []

    def _ensure(self, state: np.ndarray) -> np.ndarray:
        x = np.asarray(state, dtype=float).reshape(-1)
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        x = np.r_[x, 1.0]
        if self.dim is None:
            self.dim = len(x)
            for a in self.actions:
                self.A[a.name] = self.ridge * np.eye(self.dim)
                self.b[a.name] = np.zeros(self.dim)
        elif len(x) != self.dim:
            raise ValueError("state dimension changed")
        return x

    def choose(self, state: np.ndarray, *, explore: bool = True,
               warmup: bool = False) -> MaintenanceAction:
        x = self._ensure(state)
        if warmup:
            # Controlled support collection on the pre-approved action list.
            least_seen = min(self.count.values())
            candidates = [a for a in self.actions if self.count[a.name] == least_seen]
            return candidates[0]
        estimates: dict[str, tuple[float, float, float]] = {}
        for action in self.actions:
            name = action.name
            if self.count[name] == 0 and name != self.incumbent:
                continue
            inv = np.linalg.inv(self.A[name])
            theta = inv @ self.b[name]
            mean = float(theta @ x)
            resid = float(np.std(self.rewards[name], ddof=1)) if self.count[name] > 1 else 1.0
            se = resid * np.sqrt(max(float(x @ inv @ x), 1.0 / max(self.count[name], 1)))
            estimates[name] = (mean, se, resid)
        base = estimates.get(self.incumbent)
        scored = []
        for action in self.actions:
            name = action.name
            if name not in estimates:
                continue
            mean, se, _ = estimates[name]
            if name != self.incumbent and self.count[name] < self.min_support:
                continue
            if name != self.incumbent and base is not None:
                base_mean, base_se, _ = base
                # Matched-state non-inferiority gate against incumbent reward.
                lcb_delta = (mean - base_mean) - 1.96 * np.sqrt(se**2 + base_se**2)
                if lcb_delta < self.safety_lcb:
                    continue
            ucb = mean + (self.exploration * se if explore else 0.0)
            scored.append((ucb, action))
        if not scored:
            return next((a for a in self.actions if a.name == self.incumbent), self.actions[0])
        return max(scored, key=lambda z: z[0])[1]

    def choose_with_propensity(self, state: np.ndarray, *, epsilon: float = 0.05,
                               warmup: bool = False,
                               rng: np.random.Generator | None = None
                               ) -> tuple[MaintenanceAction, float]:
        """Epsilon-greedy action and its exact probability for logging.

        Warm-up randomizes uniformly over the pre-approved action list and must
        only be used in a controlled shadow/canary. After warm-up, exploration
        is restricted to the incumbent plus supported actions that pass the
        matched-state LCB gate.
        """
        if not 0.0 <= epsilon < 1.0:
            raise ValueError("epsilon must be in [0,1)")
        rng = rng or np.random.default_rng()
        if warmup:
            idx = int(rng.integers(len(self.actions)))
            return self.actions[idx], 1.0 / len(self.actions)
        greedy = self.choose(state, explore=False)
        x = self._ensure(state)
        base_name = self.incumbent
        base_inv = np.linalg.inv(self.A[base_name])
        base_mean = float((base_inv @ self.b[base_name]) @ x)
        base_sd = float(np.std(self.rewards[base_name], ddof=1)) if self.count[base_name] > 1 else 1.0
        base_se = base_sd * np.sqrt(max(float(x @ base_inv @ x), 1.0 / max(self.count[base_name], 1)))
        allowed = [next(a for a in self.actions if a.name == base_name)]
        for action in self.actions:
            name = action.name
            if name == base_name or self.count[name] < self.min_support:
                continue
            inv = np.linalg.inv(self.A[name])
            mean = float((inv @ self.b[name]) @ x)
            sd = float(np.std(self.rewards[name], ddof=1)) if self.count[name] > 1 else 1.0
            se = sd * np.sqrt(max(float(x @ inv @ x), 1.0 / max(self.count[name], 1)))
            if mean - base_mean - 1.96 * np.sqrt(se**2 + base_se**2) >= self.safety_lcb:
                allowed.append(action)
        if greedy.name not in {a.name for a in allowed}:
            greedy = allowed[0]
        random_branch = rng.random() < epsilon
        selected = allowed[int(rng.integers(len(allowed)))] if random_branch else greedy
        propensity = epsilon / len(allowed) + ((1.0 - epsilon) if selected.name == greedy.name else 0.0)
        return selected, float(propensity)

    def observe(self, state: np.ndarray, action_name: str, reward: float,
                propensity: float = 1.0) -> None:
        x = self._ensure(state)
        if action_name not in self.A:
            raise ValueError(f"unknown action {action_name}")
        if not np.isfinite(reward):
            raise ValueError("reward must be finite")
        if not np.isfinite(propensity) or not 0.0 < propensity <= 1.0:
            raise ValueError("propensity must be in (0,1]")
        self.A[action_name] += np.outer(x, x)
        self.b[action_name] += x * float(reward)
        self.count[action_name] += 1
        self.rewards[action_name].append(float(reward))
        self.interaction_log.append({"state": x[:-1].tolist(), "action": action_name,
                                     "reward": float(reward), "propensity": float(propensity)})

    def save(self, path: str | Path) -> None:
        payload = {
            "actions": [asdict(a) for a in self.actions],
            "ridge": self.ridge, "exploration": self.exploration,
            "min_support": self.min_support, "safety_lcb": self.safety_lcb,
            "incumbent": self.incumbent, "dim": self.dim,
            "count": self.count, "rewards": self.rewards,
            "interaction_log": self.interaction_log,
            "A": {k: v.tolist() for k, v in self.A.items()},
            "b": {k: v.tolist() for k, v in self.b.items()},
        }
        Path(path).write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "SafeMaintenanceBandit":
        p = json.loads(Path(path).read_text(encoding="utf-8"))
        actions = [MaintenanceAction(**{**a, "task_weights": tuple(a["task_weights"])})
                   for a in p["actions"]]
        obj = cls(actions, p["ridge"], p["exploration"], p["min_support"],
                  p["safety_lcb"], p["incumbent"])
        obj.dim = p["dim"]
        obj.count = p["count"]
        obj.rewards = p["rewards"]
        obj.interaction_log = p.get("interaction_log", [])
        obj.A = {k: np.asarray(v, dtype=float) for k, v in p["A"].items()}
        obj.b = {k: np.asarray(v, dtype=float) for k, v in p["b"].items()}
        return obj


def task_losses(y: Mapping[str, Any], pred: Mapping[str, Any]) -> dict[str, float]:
    """Compute finite-label validation losses for reward construction."""
    out: dict[str, float] = {}
    for task in ("ctr", "cpe"):
        target = np.asarray(y[task], float)
        prob = np.asarray(pred["ctr" if task == "ctr" else "cpe_engagement"], float)
        m = np.isfinite(target)
        out[task] = float(np.mean(-(target[m] * np.log(np.clip(prob[m], EPS, 1-EPS)) +
                                   (1-target[m]) * np.log(np.clip(1-prob[m], EPS, 1-EPS))))) if np.any(m) else float("nan")
    if "cpe_cost" in y:
        ycpe = np.asarray(y["cpe_cost"], float)
        pcpe = np.asarray(pred["cpe_cost_given_engagement"], float)
        engaged = np.asarray(y.get("cpe", np.zeros(len(ycpe))), float) > 0
        mcpe = engaged & np.isfinite(ycpe)
        out["cpe_cost"] = (float(np.mean((np.log1p(ycpe[mcpe])-np.log1p(pcpe[mcpe]))**2))
                            if np.any(mcpe) else float("nan"))
    # CVR should be scored only on fully matured click cohorts.
    yc = np.asarray(y["cvr"], float)
    if "cvr_horizon_days" in y:
        pc = np.asarray(pred["cvr_probability_by_horizon"](y["cvr_horizon_days"]), float)
    else:
        pc = np.asarray(pred["cvr_click_to_conversion"], float)
    mc = np.isfinite(yc)
    out["cvr"] = float(np.mean(-(yc[mc] * np.log(np.clip(pc[mc], EPS, 1-EPS)) +
                                (1-yc[mc]) * np.log(np.clip(1-pc[mc], EPS, 1-EPS))))) if np.any(mc) else float("nan")
    yl = np.asarray(y["ltv_horizons"] if "ltv_horizons" in y else y["ltv"], float)
    pl = np.asarray(pred["ltv_by_horizon"], float)
    if yl.ndim == 1:
        yl = yl[:, None]
    ml = np.isfinite(yl)
    if pl.shape != yl.shape:
        raise ValueError("LTV prediction horizons must match validation targets")
    out["ltv"] = float(np.mean((np.log1p(yl[ml]) - np.log1p(pl[ml])) ** 2)) if np.any(ml) else float("nan")
    return out


def reward_from_losses(before: Mapping[str, float], after: Mapping[str, float],
                       weights: Mapping[str, float] | None = None,
                       resource_cost: float = 0.0) -> float:
    """Positive reward means weighted validation risk improved."""
    weights = weights or {"ctr": .25, "cvr": .30, "cpe": .10,
                          "cpe_cost": .05, "ltv": .30}
    if any((not np.isfinite(v)) or v < 0 for v in weights.values()) or sum(weights.values()) <= 0:
        raise ValueError("reward weights must be finite, nonnegative and not all zero")
    if not np.isfinite(resource_cost) or resource_cost < 0:
        raise ValueError("resource_cost must be finite and nonnegative")
    usable = [k for k in weights if np.isfinite(before.get(k, np.nan)) and
              np.isfinite(after.get(k, np.nan))]
    if not usable:
        raise ValueError("no mature validation losses available")
    total = sum(weights[k] for k in usable)
    improvement = sum(weights[k] * (before[k] - after[k]) /
                      max(abs(before[k]), 1e-6) for k in usable) / total
    return float(improvement - 0.05 * resource_cost)


def train_from_npz(data_path: str, model_path: str, *, seed: int = 7) -> None:
    """CLI helper; NPZ must contain X plus the label arrays documented above."""
    with np.load(data_path, allow_pickle=False) as d:
        x = d["X"]
        y = {k: d[k] for k in d.files if k != "X"}
    model = MOSAICPredictor().fit(x, y, seed=seed)
    model.save(model_path)

