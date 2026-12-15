"""Module 3 — Statistical analysis.

Descriptive statistics, correlations (with p-values and FDR control), linear / logistic
regression (odds ratios with 95% CI), one-way ANOVA with Tukey HSD post-hoc, automatic
choice of parametric vs non-parametric tests, chi-square, "Table 1", Kaplan–Meier with
log-rank test and Cox proportional-hazards regression with PH-assumption check.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from medpredict.data.schema import CATEGORY_LEVELS


def _with_reference_levels(d: pd.DataFrame) -> pd.DataFrame:
    """Order known categoricals so the clinically meaningful reference is dropped (e.g. smoking=never)."""
    d = d.copy()
    for col, levels in CATEGORY_LEVELS.items():
        if col in d and not pd.api.types.is_numeric_dtype(d[col]):
            d[col] = pd.Categorical(d[col], categories=levels)
    return d


# --- Descriptive -----------------------------------------------------------------

def descriptive_statistics(df: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    num = df[columns] if columns else df.select_dtypes("number")
    desc = num.describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]).T
    desc["missing_pct"] = num.isna().mean() * 100
    desc["skewness"] = num.skew()
    desc["kurtosis"] = num.kurt()
    desc["cv_pct"] = desc["std"] / desc["mean"].abs() * 100
    # Shapiro on ≤5000 values (test limit); D'Agostino otherwise
    pvals = []
    for c in num.columns:
        x = num[c].dropna()
        if len(x) < 8 or x.nunique() < 3:
            pvals.append(np.nan)
        elif len(x) <= 5000:
            pvals.append(stats.shapiro(x).pvalue)
        else:
            pvals.append(stats.normaltest(x).pvalue)
    desc["normality_p"] = pvals
    return desc.round(4)


# --- Correlation -----------------------------------------------------------------

def correlation_matrix(
    df: pd.DataFrame, columns: list[str] | None = None, method: str = "spearman"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (r, FDR-adjusted p-values) matrices. ``method`` ∈ {pearson, spearman, kendall}."""
    num = df[columns] if columns else df.select_dtypes("number")
    cols = num.columns
    r = num.corr(method=method)
    p = pd.DataFrame(np.nan, index=cols, columns=cols)
    fn = {"pearson": stats.pearsonr, "spearman": stats.spearmanr, "kendall": stats.kendalltau}[method]
    raw: list[tuple[str, str, float]] = []
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            pair = num[[a, b]].dropna()
            if len(pair) > 3 and pair[a].nunique() > 1 and pair[b].nunique() > 1:
                raw.append((a, b, float(fn(pair[a], pair[b])[1])))
    if raw:
        adj = multipletests([x[2] for x in raw], method="fdr_bh")[1]
        for (a, b, _), q in zip(raw, adj, strict=True):
            p.loc[a, b] = p.loc[b, a] = q
    np.fill_diagonal(p.values, 0.0)
    return r.round(4), p


# --- Hypothesis tests ------------------------------------------------------------

@dataclass
class TestResult:
    variable: str
    test: str
    statistic: float
    p_value: float
    effect_size: float | None
    effect_name: str | None
    groups: dict[str, Any]

    @property
    def significant(self) -> bool:
        return self.p_value < 0.05


def _is_normal(x: pd.Series) -> bool:
    x = x.dropna()
    if len(x) < 8:
        return False
    sample = x.sample(min(len(x), 5000), random_state=0)
    return stats.shapiro(sample).pvalue > 0.05 or len(x) > 300 and abs(stats.skew(x)) < 1


def compare_groups(df: pd.DataFrame, variable: str, group: str) -> TestResult:
    """Pick the right test automatically.

    * categorical variable → χ² (Fisher exact for sparse 2×2), effect = Cramér's V
    * 2 groups → Welch t-test if normal, else Mann–Whitney U; effect = Cohen's d / rank-biserial r
    * >2 groups → one-way ANOVA if normal, else Kruskal–Wallis; effect = η² / ε²
    """
    d = df[[variable, group]].dropna()
    levels = sorted(d[group].unique().tolist(), key=str)
    if not pd.api.types.is_numeric_dtype(d[variable]) or d[variable].nunique() <= 5:
        table = pd.crosstab(d[variable], d[group])
        if table.shape == (2, 2) and (table.values < 5).any():
            stat, p = stats.fisher_exact(table.values)
            return TestResult(variable, "Fisher exact", float(stat), float(p), None, None, {"levels": levels})
        chi2, p, dof, _ = stats.chi2_contingency(table)
        v = np.sqrt(chi2 / (table.values.sum() * (min(table.shape) - 1)))
        return TestResult(variable, "Chi-square", float(chi2), float(p), float(v), "Cramér's V", {"dof": int(dof)})

    samples = [d.loc[d[group] == lv, variable] for lv in levels]
    normal = all(_is_normal(s) for s in samples)
    summary = {str(lv): {"n": int(len(s)), "mean": float(s.mean()), "median": float(s.median())} for lv, s in zip(levels, samples, strict=True)}
    if len(levels) == 2:
        a, b = samples
        if normal:
            t, p = stats.ttest_ind(a, b, equal_var=False)
            pooled = np.sqrt(((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) / (len(a) + len(b) - 2))
            return TestResult(variable, "Welch t-test", float(t), float(p), float((a.mean() - b.mean()) / pooled), "Cohen's d", summary)
        u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        r = 1 - 2 * u / (len(a) * len(b))
        return TestResult(variable, "Mann-Whitney U", float(u), float(p), float(r), "rank-biserial r", summary)
    if normal:
        f, p = stats.f_oneway(*samples)
        grand = d[variable].mean()
        ss_between = sum(len(s) * (s.mean() - grand) ** 2 for s in samples)
        eta2 = ss_between / ((d[variable] - grand) ** 2).sum()
        return TestResult(variable, "One-way ANOVA", float(f), float(p), float(eta2), "η²", summary)
    h, p = stats.kruskal(*samples)
    eps2 = (h - len(levels) + 1) / (len(d) - len(levels))
    return TestResult(variable, "Kruskal-Wallis", float(h), float(p), float(eps2), "ε²", summary)


def anova(df: pd.DataFrame, variable: str, group: str) -> dict[str, Any]:
    """One-way ANOVA table + Levene homoscedasticity test + Tukey HSD post-hoc comparisons."""
    import statsmodels.formula.api as smf
    from statsmodels.stats.anova import anova_lm
    from statsmodels.stats.multicomp import pairwise_tukeyhsd

    d = df[[variable, group]].dropna().rename(columns={variable: "y", group: "g"})
    model = smf.ols("y ~ C(g)", data=d).fit()
    table = anova_lm(model, typ=2)
    levene = stats.levene(*[d.loc[d.g == lv, "y"] for lv in d.g.unique()])
    tukey = pairwise_tukeyhsd(d["y"], d["g"].astype(str))
    tk = pd.DataFrame(tukey._results_table.data[1:], columns=tukey._results_table.data[0])
    ss = table["sum_sq"]
    return {
        "anova_table": table.round(5),
        "eta_squared": float(ss.iloc[0] / ss.sum()),
        "levene_p": float(levene.pvalue),
        "tukey_hsd": tk,
    }


def table_one(df: pd.DataFrame, group: str, variables: list[str]) -> pd.DataFrame:
    """Publication-style 'Table 1' with the automatically selected test per variable + FDR q-value."""
    rows = []
    for v in variables:
        if v == group:
            continue
        res = compare_groups(df, v, group)
        row: dict[str, Any] = {"variable": v, "test": res.test, "p_value": res.p_value,
                               "effect": res.effect_size, "effect_name": res.effect_name}
        for lv, sub in df.groupby(group):
            x = sub[v].dropna()
            if pd.api.types.is_numeric_dtype(x) and x.nunique() > 5:
                row[f"{group}={lv}"] = f"{x.mean():.1f} ± {x.std():.1f}"
            else:
                top = x.value_counts(normalize=True)
                row[f"{group}={lv}"] = ", ".join(f"{k}: {v_ * 100:.0f}%" for k, v_ in top.head(3).items())
        rows.append(row)
    out = pd.DataFrame(rows)
    if not out.empty:
        out["q_value_fdr"] = multipletests(out["p_value"].fillna(1), method="fdr_bh")[1]
    return out


# --- Regression --------------------------------------------------------------------

def _design(df: pd.DataFrame, outcome: str, predictors: list[str]) -> tuple[pd.Series, pd.DataFrame]:
    import statsmodels.api as sm

    d = _with_reference_levels(df[[outcome, *predictors]].dropna())
    x = pd.get_dummies(d[predictors], drop_first=True, dtype=float)
    return d[outcome].astype(float), sm.add_constant(x, has_constant="add")


def logistic_regression(df: pd.DataFrame, outcome: str, predictors: list[str]) -> dict[str, Any]:
    """Multivariable logistic regression → odds ratios with 95% CI, p-values, pseudo-R², AUC."""
    import statsmodels.api as sm
    from sklearn.metrics import roc_auc_score

    y, x = _design(df, outcome, predictors)
    model = sm.Logit(y, x).fit(disp=False, maxiter=200)
    ci = model.conf_int()
    table = pd.DataFrame(
        {"odds_ratio": np.exp(model.params), "ci_low": np.exp(ci[0]), "ci_high": np.exp(ci[1]), "p_value": model.pvalues}
    ).drop(index="const")
    return {
        "table": table.round(4),
        "pseudo_r2": float(model.prsquared),
        "aic": float(model.aic),
        "auc": float(roc_auc_score(y, model.predict(x))),
        "n": int(len(y)),
    }


def linear_regression(df: pd.DataFrame, outcome: str, predictors: list[str]) -> dict[str, Any]:
    """OLS with HC3 robust standard errors; returns coefficients, CI, R², VIF (multicollinearity)."""
    import statsmodels.api as sm
    from statsmodels.stats.outliers_influence import variance_inflation_factor

    y, x = _design(df, outcome, predictors)
    model = sm.OLS(y, x).fit(cov_type="HC3")
    ci = model.conf_int()
    table = pd.DataFrame({"coef": model.params, "ci_low": ci[0], "ci_high": ci[1], "p_value": model.pvalues})
    vif = {c: float(variance_inflation_factor(x.values, i)) for i, c in enumerate(x.columns) if c != "const"}
    table["vif"] = table.index.map(vif)
    return {"table": table.round(4), "r2": float(model.rsquared), "adj_r2": float(model.rsquared_adj), "n": int(len(y))}


# --- Survival analysis -----------------------------------------------------------

def kaplan_meier(df: pd.DataFrame, duration: str, event: str, group: str | None = None) -> dict[str, Any]:
    """Kaplan–Meier survival curves (+95% CI), median survival and multivariate log-rank test."""
    from lifelines import KaplanMeierFitter
    from lifelines.statistics import multivariate_logrank_test

    d = df[[duration, event] + ([group] if group else [])].dropna()
    curves: dict[str, pd.DataFrame] = {}
    medians: dict[str, float] = {}
    groups = d.groupby(group) if group else [("All", d)]
    for name, sub in groups:
        kmf = KaplanMeierFitter(label=str(name)).fit(sub[duration], sub[event])
        sf = kmf.survival_function_.join(kmf.confidence_interval_)
        sf.columns = ["survival", "ci_low", "ci_high"]
        curves[str(name)] = sf.reset_index().rename(columns={"timeline": "time"})
        medians[str(name)] = float(kmf.median_survival_time_)
    result: dict[str, Any] = {"curves": curves, "median_survival": medians}
    if group and d[group].nunique() > 1:
        lr = multivariate_logrank_test(d[duration], d[group], d[event])
        result["logrank"] = {"statistic": float(lr.test_statistic), "p_value": float(lr.p_value)}
    return result


def cox_regression(df: pd.DataFrame, duration: str, event: str, covariates: list[str], penalizer: float = 0.01) -> dict[str, Any]:
    """Cox PH model → hazard ratios with 95% CI, concordance index and Schoenfeld PH test."""
    from lifelines import CoxPHFitter
    from lifelines.statistics import proportional_hazard_test

    d = _with_reference_levels(df[[duration, event, *covariates]].dropna())
    d = pd.get_dummies(d, columns=[c for c in covariates if not pd.api.types.is_numeric_dtype(d[c])], drop_first=True, dtype=float)
    cph = CoxPHFitter(penalizer=penalizer).fit(d, duration_col=duration, event_col=event)
    s = cph.summary
    table = pd.DataFrame(
        {
            "hazard_ratio": s["exp(coef)"],
            "ci_low": s["exp(coef) lower 95%"],
            "ci_high": s["exp(coef) upper 95%"],
            "p_value": s["p"],
        }
    )
    ph = proportional_hazard_test(cph, d, time_transform="rank")
    ph_df = ph.summary[["test_statistic", "p"]].rename(columns={"p": "p_value"})
    return {
        "table": table.round(4),
        "concordance": float(cph.concordance_index_),
        "log_likelihood_ratio_p": float(cph.log_likelihood_ratio_test().p_value),
        "ph_assumption": ph_df.round(4),
        "n": int(len(d)),
        "events": int(d[event].sum()),
    }
