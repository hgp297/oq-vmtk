"""
Hybrid yield-drift model:  log(theta_y) = log(theta_prior) + deviation

Estimate is performed for a SDOF structure with building height

  theta_prior : Priestley-type mechanics estimate (system, geometry, f_y)
  deviation   : b0[system] + b1*log(Vy/W) + b2*log(H) + b3[code_level] + eps
                fit with sklearn Ridge inside a Pipeline, alpha chosen by
                GridSearchCV with GroupKFold. Code / strength / height effects
                shrink to zero unless the data support them. System intercepts
                are one-hot columns scaled up (x SYS_SCALE) so their effective
                ridge penalty is ~0 and they absorb prior bias.

Fit columns (database):   system_family, code_level, n_stories,
                          normalized_strength (taken as Vy/W), yield_drift_pct,
                          archetype_name (only used for grouped CV)
Predict columns (inventory): system_family, code_level, n_stories,
                          normalized_strength (Vy/W), period (code T, optional)
Optional in both: height_m, wall_length_m
"""
import re
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

G = 9.81
STOREY_H = 3.5            # m, used wherever height_m is missing
EFF_H_RATIO = 0.7         # effective height / H for SDOF displacement
CRACK_K = 0.45            # secant/initial stiffness, for T consistency check
MIN_SIGMA = 0.25          # floor on lognormal dispersion
SYS_SCALE = 1e3           # scales system dummies -> effectively unpenalised
ALPHAS = (0.1, 0.3, 1, 3, 10, 30) # ridge regression cv list

# ----------------------------------------------------------------------------
#  Mechanics prior 
# ----------------------------------------------------------------------------
# TODO: check geometric assumptions, or feed in
EPS_Y = {"rc": 0.0021, "steel": 0.00175}   # f_y/E_s  (~420 MPa / 350 MPa)
LB_HB_RC = 10.0         # beam span / depth, RC frames
LB_HB_STEEL = 12.0      # beam span / depth, steel frames
BRACE_ANGLE_DEG = 40.0  # brace angle from horizontal
WALL_LW_DEFAULT = 6.0   # m, wall length if not supplied
OTHER_PRIOR = 0.004     # fallback drift ratio for unmapped systems
# --- NOT from Priestley: placeholders, replace with your own literature / test data
EPS_Y["masonry"] = 0.0021   # reinforcing steel in reinforced masonry
WALL_LW_MASONRY = 4.0       # m, default masonry wall length
MASONRY_SHEAR_FACTOR = 1.3  # inflates flexural estimate for shear flexibility
WOOD_WALL_DRIFT = 0.006     # shear-dominated sheathed wall, ~independent of height
WOOD_FRAME_DRIFT = 0.010    # post-and-beam / braced / light-frame without walls


FAMILIES = ["mf_rc", "wall_rc", "wall_masonry", "bf_steel", "mf_steel",
            "wall_wood", "frame_wood", "other"]

SEG_TYPOLOGY_TO_FAMILIES = {
    "WLF-P9": "wall_wood",
    "WLF": "wall_wood",
    "WPB": "frame_wood",
    "SMF": "mf_steel",
    "SBF": "bf_steel",
    "SLF": "mf_steel", # TODO: check this default
    "SCW": "wall_rc",
    "SIW": "wall_masonry",
    "CMF": "mf_rc",
    "CSW": "wall_rc",
    "CIW": "wall_masonry",
    "PCW": "wall_rc",
    "PCF1": "wall_rc",
    "PCF2": "mf_rc",
    "RML": "wall_masonry",
    "RMC": "wall_masonry",
    "URM": "wall_masonry",
    "CFS1": "wall_wood",
    "CFS2": "mf_steel",
}


# TODO: feed building height in here
def heights(df: pd.DataFrame) -> pd.Series:
    if "height_m" in df:
        h = df["height_m"].astype(float)
        return h.fillna(df["n_stories"] * STOREY_H)
    return df["n_stories"].astype(float) * STOREY_H


# TODO: feed LFRS width here
def _lw(df, default):
    if "wall_length_m" in df:
        return df["wall_length_m"].astype(float).fillna(default).to_numpy()
    return np.full(len(df), default)


def prior_drift(df: pd.DataFrame) -> np.ndarray:
    """
    Sources for prior drift equations:

    Priestley, M.J.N., Calvi, G.M., and Kowalsky, M.J. (2007). Displacement-Based Seismic Design of Structures. IUSS Press, Pavia.

    CMF: Priestley equation for RC frames (from book)
    SMF: Priestley equation for steel frames (from book)
    SBF: Similar format as Priestley, but home-cooked geometric estimate conversion of brace extension to lateral drift
    CSW: Priestley equation for cantilever walls (from wall paper)
    RMC: Priestley equation for cantilever walls, readapted with masonry equation
    WLF: Fixed, estimate
    WPB: Fixed, estimate
    """
    f = df["system_family"].to_numpy()
    H = heights(df).to_numpy()
    out = np.full(len(df), OTHER_PRIOR)
    a = np.deg2rad(BRACE_ANGLE_DEG)

    out[f == "mf_rc"] = 0.5 * EPS_Y["rc"] * LB_HB_RC            # Priestley
    out[f == "mf_steel"] = 0.65 * EPS_Y["steel"] * LB_HB_STEEL  # Priestley
    out[f == "bf_steel"] = EPS_Y["steel"] / (np.sin(a) * np.cos(a))  # own derivation

    # walls: phi_y = 2 eps_y/lw; triangular load -> roof drift = 0.275 phi_y H <- TODO: verify this
    m = f == "wall_rc"
    out[m] = (0.275 * 2 * EPS_Y["rc"] / _lw(df, WALL_LW_DEFAULT) * H)[m]
    m = f == "wall_masonry"
    out[m] = (MASONRY_SHEAR_FACTOR * 0.275 * 2 * EPS_Y["masonry"]
              / _lw(df, WALL_LW_MASONRY) * H)[m]

    out[f == "wall_wood"] = WOOD_WALL_DRIFT
    out[f == "frame_wood"] = WOOD_FRAME_DRIFT
    return out



# ----------------------------------------------------------------------------
# sklearn pieces: used for residuals only
# ----------------------------------------------------------------------------
def make_features(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "family": df["system_family"].to_numpy(),
        "code_level": df["code_level"].astype(str).to_numpy(),
        "log_vyw": np.log(df["normalized_strength"].astype(float).to_numpy()),
        "log_h": np.log(heights(df).to_numpy()),
    }, index=df.index)


# scaling to ensure that system effect is unpenalized (via an intercept)
# this ensures that the prior prediction (system-dependent) from the
# empirical equation carries over
# i.e. the intercept is the system predictor
def _scale_sys(a):
    return a * SYS_SCALE


def build_pipeline(alpha=1.0) -> Pipeline:
    # use one hot encoder for categorical inputs
    ohe = lambda: OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    # standard normal scaling for numerical values
    ct = ColumnTransformer([
        ("sys", Pipeline([("ohe", ohe()),
                          ("scale", FunctionTransformer(_scale_sys,
                                    feature_names_out="one-to-one"))]), ["family"]),
        ("code", ohe(), ["code_level"]),
        ("num", StandardScaler(), ["log_vyw", "log_h"]),
    ])
    return Pipeline([("feat", FunctionTransformer(make_features)),
                     ("ct", ct), ("ridge", Ridge(alpha=alpha, fit_intercept=False))])

# combined regressor: prior empirical equation + ridge regression residual
class PriorOffsetRegressor(BaseEstimator, RegressorMixin):
    """Predict log(theta) = log(prior(X)) + model(X); model is fit on the deviation."""

    def __init__(self, model=None):
        self.model = model

    def fit(self, X, y, **kw):
        self.model_ = clone(self.model).fit(X, np.asarray(y) - np.log(prior_drift(X)))
        return self

    def predict(self, X):
        return np.log(prior_drift(X)) + self.model_.predict(X)


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
class YieldDriftModel:
    def __init__(self, alphas=ALPHAS, n_splits=5):
        self.alphas, self.n_splits = alphas, n_splits

    def fit(self, db: pd.DataFrame, group_col="archetype_name"):
        '''
        Fit class is built to the Arup UBC dataset.

        Please see demos/cov_refm/reference/arup_ubc_archetypes.csv for formatting.

        Required columns (database):   system_family, code_level, n_stories,
                          normalized_strength (taken as Vy/W), yield_drift_pct,
                          archetype_name (only used for grouped CV)
        '''
        db = db.dropna(subset=["yield_drift_pct", "normalized_strength"]).reset_index(drop=True)
        y = np.log(db["yield_drift_pct"].to_numpy() / 100.0)
        # group = underlying building, so one building at several code levels
        # never straddles a train/test split
        groups = (db[group_col].astype(str).str.rsplit("_", n=1).str[0].to_numpy()
                  if group_col in db else np.arange(len(db)))
        self.n_groups_ = len(np.unique(groups))
        self.families_ = set(db["system_family"])
        self.codes_ = set(db["code_level"].astype(str))

        base = PriorOffsetRegressor(build_pipeline())
        # fit in n_split folds, if possible
        if self.n_groups_ >= 4:
            cv = GroupKFold(n_splits=min(self.n_splits, self.n_groups_))
            gs = GridSearchCV(base, {"model__ridge__alpha": list(self.alphas)},
                              scoring="neg_mean_squared_error", cv=cv)
            gs.fit(db, y, groups=groups)
            self.est_ = gs.best_estimator_
            self.alpha_ = gs.best_params_["model__ridge__alpha"]
            # test on out-of-fold
            oof = cross_val_predict(self.est_, db, y, cv=cv, groups=groups)
            self.cv_rmse_ = float(np.sqrt(np.mean((y - oof) ** 2)))
        else:
            self.est_ = base.fit(db, y)
            self.alpha_, self.cv_rmse_ = 1.0, np.nan
        self.sigma_ = max(MIN_SIGMA, 0 if np.isnan(self.cv_rmse_) else self.cv_rmse_,
                          float(np.sqrt(np.mean((y - self.est_.predict(db)) ** 2))))

        # rebuild covariance matrix
        # coefficient covariance (Bayesian-ridge view). No global intercept: the
        # system dummies act as per-system intercepts, so an unseen system -> prior only
        self.pre_ = self.est_.model_[:-1]
        Xt = self.pre_.transform(db)
        A = Xt.T @ Xt + self.alpha_ * np.eye(Xt.shape[1])
        self.cov_ = self.sigma_ ** 2 * np.linalg.inv(A)
        return self

    def coefficients(self) -> pd.Series:
        """Deviation coefficients in natural log units (numeric: per unit of ln)."""
        ct = self.pre_.named_steps["ct"]
        names = ct.get_feature_names_out()
        coef = self.est_.model_.named_steps["ridge"].coef_.copy()
        sc = ct.named_transformers_["num"].scale_
        for i, n in enumerate(names):
            if n.startswith("sys__"):
                coef[i] *= SYS_SCALE
            elif n.startswith("num__"):
                coef[i] /= sc[list(ct.transformers_[2][2]).index(n[5:])]
        return pd.Series(coef, index=names)

    def predict(self, inv: pd.DataFrame) -> pd.DataFrame:
        '''
        Predict yield drift (and statistics) of the inventory. 

        Required columns (inventory): system_family, code_level, n_stories,
                          normalized_strength (Vy/W), period (code T, optional)
                          
        '''
        inv = inv.copy()
        # if SEG typologies passed in, remap them to system_family
        if "system" in inv:
            inv["system_family"] = inv["system"].map(SEG_TYPOLOGY_TO_FAMILIES)
        unseen = ((set(inv["system_family"]) - self.families_)
                  | (set(inv["code_level"].astype(str)) - self.codes_))
        if unseen:
            print(f"[warn] unseen categories -> prior only for those effects: {unseen}")
        xc = self.pre_.transform(inv)

        # reconstruct variance from cov matrix
        s_tot = np.sqrt(self.sigma_ ** 2 + np.einsum("ij,jk,ik->i", xc, self.cov_, xc))

        prior = prior_drift(inv)
        th = np.exp(self.est_.predict(inv))             # median, fraction
        H = heights(inv).to_numpy()
        out = pd.DataFrame(index=inv.index)
        out["hybrid_theta_y_prior"] = prior 
        out["hybrid_theta_y"] = th 
        # out["hybrid_theta_y_16"] = th * np.exp(-s_tot) 
        out["hybrid_theta_y_84"] = th * np.exp(s_tot) 
        out["hybrid_theta_y_beta_ln"] = s_tot
        # out["delta_y_roof_m"] = th * H

        # implied SDOF yield period: Delta_sdof / a_y, a_y = (Vy/W) g
        # TODO: check the Ty_implied equation
        a_y = inv["normalized_strength"].to_numpy() * G
        out["T_y_hybrid"] = 2 * np.pi * np.sqrt(EFF_H_RATIO * th * H / a_y)
        # out["k_over_W"] = inv["normalized_strength"].to_numpy() / (th * H * EFF_H_RATIO)
        return out


# # ----------------------------------------------------------------------------
# # Demo
# # ----------------------------------------------------------------------------
# if __name__ == "__main__":
#     import sys
#     if len(sys.argv) > 1:
#         db = pd.read_csv(sys.argv[1])
#     else:  # synthetic data shaped like the database head
#         rng = np.random.default_rng(1)
#         rows = []
#         for sysname in ["Moment frame (RC)", "Concrete Wall", "Steel Braced frame"]:
#             for n in [2, 4, 8]:
#                 for s in [0.12, 0.20, 0.30]:
#                     base = {"Moment frame (RC)": 0.5, "Concrete Wall": 0.3 + 0.03 * n,
#                             "Steel Braced frame": 0.4}[sysname] * rng.lognormal(0, 0.2)
#                     for c in ["Pre-code", "First-code", "Moderate-code", "Benchmark-code"]:
#                         rows.append(dict(archetype_name=f"{sysname[:2]}_{n}_{s}_{c}",
#                                          n_stories=n, system_type=sysname,
#                                          code_level=c, normalized_strength=s,
#                                          period=0.1 * n ** 0.9, yield_drift_pct=base))
#         db = pd.DataFrame(rows)

#     m = YieldDriftModel().fit(db)
#     print(f"alpha={m.alpha_}, sigma={m.sigma_:.2f}, groups={m.n_groups_}, "
#           f"CV rmse(ln)={m.cv_rmse_:.2f}")
#     print(m.coefficients().round(3), "\n")

#     inv = pd.DataFrame({"n_stories": [2, 6], "system_type": ["Moment frame (RC)"] * 2,
#                         "code_level": ["Pre-code", "Benchmark-code"],
#                         "normalized_strength": [0.12, 0.25], "period": [0.99, 0.60]})
#     print(m.predict(inv).round(3).T)