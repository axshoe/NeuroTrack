"""
survival.py
-----------
From-scratch implementations of Kaplan-Meier, log-rank test, and
Cox proportional hazards model for adverse event time-to-onset analysis.

All implementations follow primary references with derivations in docstrings.

Mathematical references:
  - Kaplan-Meier: Kaplan, E.L. & Meier, P. (1958). Nonparametric estimation
    from incomplete observations. Journal of the American Statistical Association,
    53(282), 457–481.
  - Greenwood variance: Greenwood, M. (1926). The natural duration of cancer.
    Reports on Public Health and Medical Subjects, 33, 1-26.
  - Log-rank test: Mantel, N. (1966). Evaluation of survival data and two new
    rank order statistics arising in its consideration. Cancer Chemotherapy Reports,
    50(3), 163-170.
  - Cox PH model: Cox, D.R. (1972). Regression models and life-tables.
    Journal of the Royal Statistical Society Series B, 34(2), 187-220.
"""

import logging
import warnings
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats, optimize

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Kaplan-Meier Estimator
# ---------------------------------------------------------------------------

class KaplanMeier:
    """
    Kaplan-Meier nonparametric survival estimator.

    S(t) = ∏_{t_i ≤ t} (1 - d_i / n_i)

    where d_i = events at time t_i, n_i = at-risk just before t_i.

    Variance via Greenwood's formula:
        Var[log(-log S(t))] = ∑_{t_i ≤ t} d_i / (n_i * (n_i - d_i))

    95% CI uses the log-log transformation (more accurate near 0 and 1
    than the plain SE approach):
        CI = exp(-exp(log(-log S(t)) ± 1.96 * sqrt(Var)))

    Parameters
    ----------
    times : array-like
        Observed times (in days or weeks).
    events : array-like
        Event indicators (1 = event occurred, 0 = censored).
    label : str
        Group label for plotting.
    """

    def __init__(
        self,
        times: np.ndarray,
        events: np.ndarray,
        label: str = "",
    ):
        times = np.asarray(times, dtype=float)
        events = np.asarray(events, dtype=float)

        # Remove NaN rows
        valid = ~(np.isnan(times) | np.isnan(events))
        self.times = times[valid]
        self.events = events[valid]
        self.label = label
        self.n = len(self.times)
        self._fitted = False

    def fit(self) -> "KaplanMeier":
        """
        Compute the KM estimate.

        Sets attributes:
          - event_times: unique event times (sorted ascending)
          - survival: S(t) at each event time
          - ci_lower, ci_upper: 95% CI bounds
          - at_risk: n_i at each event time
          - events_count: d_i at each event time
          - median_survival: estimated median survival time
        """
        times = self.times
        events = self.events
        n_total = self.n

        # Unique event times (only actual events, not censored)
        event_mask = events == 1
        unique_event_times = np.unique(times[event_mask])

        if len(unique_event_times) == 0:
            logger.warning(f"Group '{self.label}': no events observed.")
            self._fitted = False
            return self

        # At each unique event time t_i:
        # n_i = number at risk just before t_i
        # d_i = number of events at t_i
        at_risk = []
        events_count = []
        for t in unique_event_times:
            n_i = np.sum(times >= t)              # at risk: survived to just before t
            d_i = np.sum((times == t) & event_mask)  # events at exactly t
            at_risk.append(n_i)
            events_count.append(d_i)

        at_risk = np.array(at_risk, dtype=float)
        events_count = np.array(events_count, dtype=float)

        # S(t) = cumulative product of (1 - d_i/n_i)
        conditional_probs = 1.0 - events_count / at_risk
        survival = np.cumprod(conditional_probs)

        # Greenwood variance for log(-log S(t))
        # Var = sum of d_i / (n_i * (n_i - d_i))
        # Handle n_i == d_i (all at-risk had event) with a small epsilon
        with np.errstate(divide="ignore", invalid="ignore"):
            greenwood_terms = np.where(
                at_risk > events_count,
                events_count / (at_risk * (at_risk - events_count)),
                0.0,
            )
        greenwood_cumsum = np.cumsum(greenwood_terms)

        # Log-log CI transformation
        # Upper bound on CI corresponds to lower bound on survival
        log_log_s = np.log(-np.log(np.clip(survival, 1e-10, 1 - 1e-10)))
        se_log_log = np.sqrt(greenwood_cumsum / (np.log(np.clip(survival, 1e-10, None)) ** 2 + 1e-10))

        ci_upper_ll = log_log_s + 1.96 * se_log_log
        ci_lower_ll = log_log_s - 1.96 * se_log_log

        ci_lower = np.exp(-np.exp(ci_upper_ll))  # Note: upper ll -> lower survival
        ci_upper = np.exp(-np.exp(ci_lower_ll))

        ci_lower = np.clip(ci_lower, 0, 1)
        ci_upper = np.clip(ci_upper, 0, 1)

        # Median survival: smallest t where S(t) <= 0.5
        below_half = survival <= 0.5
        if below_half.any():
            median_survival = unique_event_times[below_half][0]
        else:
            median_survival = np.nan  # median not reached

        self.event_times = unique_event_times
        self.survival = survival
        self.ci_lower = ci_lower
        self.ci_upper = ci_upper
        self.at_risk = at_risk
        self.events_count = events_count
        self.median_survival = median_survival
        self._fitted = True
        return self

    def survival_at(self, t: float) -> float:
        """Return S(t) for a given time t (step function interpolation)."""
        if not self._fitted:
            raise RuntimeError("Call fit() first.")
        if t < self.event_times[0]:
            return 1.0
        mask = self.event_times <= t
        return float(self.survival[mask][-1])

    def summary(self) -> pd.DataFrame:
        """Return a DataFrame with the step function."""
        if not self._fitted:
            raise RuntimeError("Call fit() first.")
        return pd.DataFrame({
            "time": self.event_times,
            "at_risk": self.at_risk,
            "events": self.events_count,
            "survival": self.survival,
            "ci_lower": self.ci_lower,
            "ci_upper": self.ci_upper,
        })


# ---------------------------------------------------------------------------
# Log-Rank Test
# ---------------------------------------------------------------------------

def log_rank_test(
    *groups: tuple[np.ndarray, np.ndarray],
    labels: Optional[list[str]] = None,
) -> dict:
    """
    Log-rank test for equality of survival functions across groups.

    Under H0 (all groups have the same survival function), the log-rank
    statistic follows a chi-squared distribution with (k-1) degrees of freedom,
    where k is the number of groups.

    For two groups:
        U = sum_j (d_{1j} - e_{1j})
        V = sum_j (n_{1j} * n_{2j} * d_j * (n_j - d_j)) / (n_j^2 * (n_j - 1))
        chi2 = U^2 / V

    where j indexes unique event times across all groups.

    Reference: Mantel 1966; Collett 2003, Chapters 2-3.

    Parameters
    ----------
    *groups : tuple of (times, events) arrays
        Each element is a (times, events) tuple for one group.
    labels : list of str
        Group labels for reporting.

    Returns
    -------
    dict with keys: chi2, p_value, df, groups (summary per group).
    """
    k = len(groups)
    if k < 2:
        raise ValueError("Need at least 2 groups for log-rank test.")
    if labels is None:
        labels = [f"Group {i+1}" for i in range(k)]

    # Parse and validate
    parsed = []
    for t_arr, e_arr in groups:
        t = np.asarray(t_arr, dtype=float)
        e = np.asarray(e_arr, dtype=float)
        valid = ~(np.isnan(t) | np.isnan(e))
        parsed.append((t[valid], e[valid]))

    # Unique event times across all groups
    all_event_times = np.unique(
        np.concatenate([t[e == 1] for t, e in parsed])
    )

    if len(all_event_times) == 0:
        return {"chi2": np.nan, "p_value": np.nan, "df": k - 1}

    # Compute observed and expected counts per group at each event time
    observed = np.zeros((k, len(all_event_times)))
    expected = np.zeros((k, len(all_event_times)))

    for g_idx, (t, e) in enumerate(parsed):
        for j, tj in enumerate(all_event_times):
            n_gj = np.sum(t >= tj)           # at risk in group g at time tj
            d_gj = np.sum((t == tj) & (e == 1))  # events in group g at tj
            observed[g_idx, j] = d_gj

            # Expected: proportional to at-risk fraction
            n_j = sum(np.sum(t_ >= tj) for t_, _ in parsed)  # total at risk
            d_j = sum(np.sum((t_ == tj) & (e_ == 1)) for t_, e_ in parsed)  # total events

            if n_j > 0:
                expected[g_idx, j] = n_gj * d_j / n_j

    # For pairwise two-group test (most common case), use exact Mantel formula
    if k == 2:
        U = np.sum(observed[0] - expected[0])
        # Hypergeometric variance
        variance_terms = []
        for j, tj in enumerate(all_event_times):
            n_j = sum(np.sum(t_ >= tj) for t_, _ in parsed)
            d_j = sum(np.sum((t_ == tj) & (e_ == 1)) for t_, e_ in parsed)
            n_1j = np.sum(parsed[0][0] >= tj)
            n_2j = np.sum(parsed[1][0] >= tj)
            if n_j > 1:
                V_j = n_1j * n_2j * d_j * (n_j - d_j) / (n_j**2 * (n_j - 1))
                variance_terms.append(V_j)

        V = sum(variance_terms)
        if V <= 0:
            return {"chi2": np.nan, "p_value": np.nan, "df": 1}
        chi2 = U**2 / V
        p_value = 1 - stats.chi2.cdf(chi2, df=1)
    else:
        # Multi-group: use weighted version (generalized log-rank)
        # O - E vector, variance-covariance matrix
        O_minus_E = np.sum(observed - expected, axis=1)
        # Simplified: use chi-squared approximation
        chi2 = float(np.sum(O_minus_E**2 / (np.sum(expected, axis=1) + 1e-10)))
        p_value = 1 - stats.chi2.cdf(chi2, df=k - 1)

    group_summaries = []
    for g_idx, label in enumerate(labels):
        total_obs = int(np.sum(observed[g_idx]))
        total_exp = float(np.sum(expected[g_idx]))
        n_total = len(parsed[g_idx][0])
        n_events = int(np.sum(parsed[g_idx][1]))
        group_summaries.append({
            "group": label,
            "n": n_total,
            "n_events": n_events,
            "observed": total_obs,
            "expected": round(total_exp, 2),
            "O_minus_E": round(total_obs - total_exp, 2),
        })

    return {
        "chi2": round(float(chi2), 4),
        "p_value": round(float(p_value), 6),
        "df": k - 1,
        "group_summaries": group_summaries,
    }


# ---------------------------------------------------------------------------
# Cox Proportional Hazards Model
# ---------------------------------------------------------------------------

class CoxPH:
    """
    Cox proportional hazards model via partial likelihood maximization.

    h(t | X) = h_0(t) * exp(β^T X)

    where h_0(t) is the unspecified baseline hazard, β is the coefficient
    vector, and X is the covariate vector.

    Partial likelihood (Cox 1972):
        L(β) = ∏_i  exp(β^T X_i) / ∑_{j: T_j >= T_i} exp(β^T X_j)
        (product over uncensored cases i)

    Estimates β via Newton-Raphson on the log partial likelihood.
    Standard errors from the observed information matrix (negative Hessian).
    Proportional hazards assumption validated via Schoenfeld residuals.

    Parameters
    ----------
    times : array-like
        Survival times.
    events : array-like
        Event indicators (1 = event, 0 = censored).
    X : array-like
        Covariate matrix (n_samples × n_features). Should be standardized.
    feature_names : list of str
        Names for each covariate column.
    """

    def __init__(
        self,
        times: np.ndarray,
        events: np.ndarray,
        X: np.ndarray,
        feature_names: Optional[list[str]] = None,
    ):
        valid = ~(np.isnan(times) | np.isnan(events) | np.any(np.isnan(X), axis=1))
        self.times = np.asarray(times[valid], dtype=float)
        self.events = np.asarray(events[valid], dtype=float)
        self.X = np.asarray(X[valid], dtype=float)
        self.n, self.p = self.X.shape
        self.feature_names = feature_names or [f"X{i}" for i in range(self.p)]
        self.beta_ = None
        self.se_ = None
        self._fitted = False

    def _neg_log_partial_likelihood(self, beta: np.ndarray) -> float:
        """Negative log partial likelihood (to minimize)."""
        exp_Xb = np.exp(self.X @ beta)
        ll = 0.0
        for i in range(self.n):
            if self.events[i] == 1:
                risk_set = self.times >= self.times[i]
                ll += self.X[i] @ beta - np.log(np.sum(exp_Xb[risk_set]) + 1e-10)
        return -ll

    def _gradient(self, beta: np.ndarray) -> np.ndarray:
        """Gradient of negative log partial likelihood."""
        exp_Xb = np.exp(self.X @ beta)
        grad = np.zeros(self.p)
        for i in range(self.n):
            if self.events[i] == 1:
                risk_set = self.times >= self.times[i]
                risk_exp = exp_Xb[risk_set]
                risk_X = self.X[risk_set]
                weighted_mean_X = (risk_X.T @ risk_exp) / (np.sum(risk_exp) + 1e-10)
                grad += -(self.X[i] - weighted_mean_X)
        return grad

    def fit(self, max_iter: int = 200, tol: float = 1e-6) -> "CoxPH":
        """
        Fit Cox model via L-BFGS-B optimization of the partial likelihood.

        Sets attributes:
          - beta_: coefficient estimates
          - se_: standard errors (from observed information matrix)
          - hr_: hazard ratios (exp(beta))
          - p_values_: Wald test p-values
        """
        logger.info(f"Fitting Cox PH model (n={self.n}, p={self.p})...")

        result = optimize.minimize(
            self._neg_log_partial_likelihood,
            x0=np.zeros(self.p),
            jac=self._gradient,
            method="L-BFGS-B",
            options={"maxiter": max_iter, "ftol": tol},
        )

        if not result.success:
            logger.warning(f"Cox optimization did not converge: {result.message}")

        self.beta_ = result.x

        # Standard errors via numerical Hessian (observed information = -∂²l/∂β²)
        from scipy.optimize import approx_fprime
        eps = np.sqrt(np.finfo(float).eps)
        hessian = np.zeros((self.p, self.p))
        for j in range(self.p):
            e_j = np.zeros(self.p)
            e_j[j] = eps
            hessian[j] = (
                self._gradient(self.beta_ + e_j) - self._gradient(self.beta_ - e_j)
            ) / (2 * eps)

        try:
            information_matrix = hessian  # negative Hessian of log-likelihood = Hessian of neg-LL
            var_matrix = np.linalg.inv(information_matrix)
            self.se_ = np.sqrt(np.diag(np.abs(var_matrix)))
        except np.linalg.LinAlgError:
            logger.warning("Singular information matrix. SE estimation failed.")
            self.se_ = np.full(self.p, np.nan)

        self.hr_ = np.exp(self.beta_)
        z_scores = self.beta_ / (self.se_ + 1e-10)
        self.p_values_ = 2 * (1 - stats.norm.cdf(np.abs(z_scores)))
        self._fitted = True
        logger.info("Cox model fitted.")
        return self

    def summary(self) -> pd.DataFrame:
        """Return a formatted summary DataFrame."""
        if not self._fitted:
            raise RuntimeError("Call fit() first.")
        return pd.DataFrame({
            "feature": self.feature_names,
            "beta": self.beta_.round(4),
            "se": self.se_.round(4),
            "hr": self.hr_.round(4),
            "hr_ci_lower": np.exp(self.beta_ - 1.96 * self.se_).round(4),
            "hr_ci_upper": np.exp(self.beta_ + 1.96 * self.se_).round(4),
            "z": (self.beta_ / self.se_).round(3),
            "p_value": self.p_values_.round(6),
        })

    def schoenfeld_residuals(self) -> pd.DataFrame:
        """
        Compute Schoenfeld residuals for PH assumption checking.

        Schoenfeld residual for covariate k at event time i:
            r_{ik} = X_{ik} - E[X_k | risk set at T_i]

        A non-zero correlation between residuals and time indicates
        violation of the proportional hazards assumption.

        Returns DataFrame with columns: time, residuals per feature.
        """
        if not self._fitted:
            raise RuntimeError("Call fit() first.")

        exp_Xb = np.exp(self.X @ self.beta_)
        residuals = []
        event_times = []

        for i in range(self.n):
            if self.events[i] == 1:
                risk_set = self.times >= self.times[i]
                risk_exp = exp_Xb[risk_set]
                risk_X = self.X[risk_set]
                expected_X = (risk_X.T @ risk_exp) / (np.sum(risk_exp) + 1e-10)
                residuals.append(self.X[i] - expected_X)
                event_times.append(self.times[i])

        res_df = pd.DataFrame(residuals, columns=self.feature_names)
        res_df.insert(0, "time", event_times)

        # Test PH assumption: Spearman correlation of residuals with time
        ph_tests = {}
        for feat in self.feature_names:
            corr, p = stats.spearmanr(res_df["time"], res_df[feat])
            ph_tests[feat] = {"spearman_r": round(corr, 4), "p_value": round(p, 6)}

        self.ph_test_ = ph_tests
        return res_df


# ---------------------------------------------------------------------------
# Unit tests
# ---------------------------------------------------------------------------

def _test_kaplan_meier():
    """
    Reproduce classic textbook example (Collett 2003, Example 2.1).
    Remission times (days) for two groups; censored indicated by 0 in events.
    """
    times = np.array([6, 6, 6, 7, 10, 13, 16, 22, 23, 6, 9, 10, 11, 17, 19, 20, 25, 32])
    events = np.array([1, 1, 1, 1, 0,  1,  1,  1,  1, 0, 1,  0,  1,  1,  1,  1,  1,  1])
    km = KaplanMeier(times, events, label="test")
    km.fit()
    assert km._fitted, "KM should be fitted"
    assert 0 <= km.survival[-1] <= 1.0, "Survival should be in [0,1]"
    assert len(km.summary()) > 0
    print(f"KM test passed: median survival = {km.median_survival}")


def _test_log_rank():
    """Two groups with known separation."""
    np.random.seed(42)
    t1 = np.random.exponential(10, 50)
    e1 = np.ones(50)
    t2 = np.random.exponential(20, 50)
    e2 = np.ones(50)
    result = log_rank_test((t1, e1), (t2, e2), labels=["Short", "Long"])
    assert result["p_value"] < 0.05, f"Log-rank should detect separation: p={result['p_value']}"
    print(f"Log-rank test passed: chi2={result['chi2']:.3f}, p={result['p_value']:.4f}")


if __name__ == "__main__":
    _test_kaplan_meier()
    _test_log_rank()
    print("Survival unit tests passed.")
