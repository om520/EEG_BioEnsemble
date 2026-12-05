import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


FEATURE_NAMES = [
    "ensemble_prob",
    "A_norm",
    "strong_count",
    "B_stat",
    "S_ictal",
    "B_phys",
    "mean_z",
    "mean_d",
]


class CICalibrator:
    """
    Calibrates Branch-1 + Branch-2 episode audit features into a calibrated
    Confidence Index (CI in [0, 1]) and conformal operating thresholds
    (tau_confirmed, tau_probable).
    """

    def __init__(
        self,
        alpha_target_fpr=0.10,
        target_sensitivity=0.90,
        tau_confirmed=0.45,
        tau_probable=0.15,
    ):
        self.alpha_target_fpr = float(alpha_target_fpr)
        self.target_sensitivity = float(target_sensitivity)
        self.tau_confirmed = float(tau_confirmed)
        self.tau_probable = float(tau_probable)
        self.mode = "rule_fallback"
        self.mean_ = None
        self.scale_ = None
        self.coef_ = None
        self.intercept_ = 0.0
        self.n_cal_pos = 0
        self.n_cal_neg = 0

    @staticmethod
    def vectorize(feats):
        return np.array([float(feats.get(name, 0.0)) for name in FEATURE_NAMES], dtype=np.float64)

    def _fit_logistic_and_conformal(self, X_tr, y_tr, X_cal, y_cal):
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        clf = LogisticRegression(class_weight="balanced", C=1.0, max_iter=1000, random_state=42)
        clf.fit(X_tr_s, y_tr)

        self.mode = "logistic"
        self.mean_ = scaler.mean_.astype(np.float64)
        self.scale_ = np.where(scaler.scale_ < 1e-8, 1.0, scaler.scale_).astype(np.float64)
        self.coef_ = clf.coef_[0].astype(np.float64)
        self.intercept_ = float(clf.intercept_[0])

        X_cal_s = (X_cal - self.mean_) / self.scale_
        logits = X_cal_s @ self.coef_ + self.intercept_
        p_cal = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))

        neg_scores = p_cal[y_cal == 0]
        pos_scores = p_cal[y_cal == 1]
        self.n_cal_neg = int(len(neg_scores))
        self.n_cal_pos = int(len(pos_scores))

        if len(neg_scores) >= 1:
            n0 = len(neg_scores)
            q_level = min(1.0, np.ceil((n0 + 1) * (1.0 - self.alpha_target_fpr)) / n0)
            tau_conf = float(np.quantile(neg_scores, q_level, method="higher"))
        else:
            tau_conf = 0.50

        if len(pos_scores) >= 1:
            q_sens = max(0.0, 1.0 - self.target_sensitivity)
            tau_prob = float(np.quantile(pos_scores, q_sens, method="lower"))
        else:
            tau_prob = 0.5 * tau_conf

        self.tau_confirmed = float(np.clip(tau_conf, 0.05, 0.95))
        self.tau_probable = float(np.clip(min(tau_prob, self.tau_confirmed), 0.05, self.tau_confirmed))

    def fit(self, feature_dicts, labels, cal_fraction=0.35, random_state=42):
        if len(feature_dicts) == 0:
            self.mode = "rule_fallback"
            return self

        X = np.vstack([self.vectorize(d) for d in feature_dicts])
        y = np.asarray(labels, dtype=np.int64)
        unique_classes = np.unique(y)

        if len(unique_classes) < 2 or len(y) < 4:
            self.mode = "rule_fallback"
            return self

        n_pos = int(np.sum(y == 1))
        n_neg = int(np.sum(y == 0))

        # Use split-conformal calibration when both splits can hold >= 1 sample of each class
        if n_pos >= 2 and n_neg >= 2 and len(y) >= 8:
            try:
                X_tr, X_cal, y_tr, y_cal = train_test_split(
                    X, y, test_size=cal_fraction, stratify=y, random_state=random_state
                )
                if len(np.unique(y_tr)) == 2 and len(np.unique(y_cal)) == 2:
                    self._fit_logistic_and_conformal(X_tr, y_tr, X_cal, y_cal)
                    return self
            except ValueError:
                pass

        # Small-sample fallback: fit on available episodes without empty split
        self._fit_logistic_and_conformal(X, y, X, y)
        return self

    def predict_prob(self, feats):
        if self.mode == "logistic" and self.coef_ is not None:
            x = self.vectorize(feats)
            z = (x - self.mean_) / self.scale_
            logit = float(np.dot(self.coef_, z) + self.intercept_)
            return float(1.0 / (1.0 + np.exp(-np.clip(logit, -30.0, 30.0))))
        return float(
            feats.get("ensemble_prob", 0.0)
            * feats.get("A_norm", 0.0)
            * feats.get("B_phys", 0.0)
        )

    def predict_status(self, feats):
        ci = self.predict_prob(feats)
        if ci >= self.tau_confirmed:
            status = "CONFIRMED"
        elif ci >= self.tau_probable:
            status = "PROBABLE"
        else:
            status = "REJECTED"
        return float(ci), status

    def to_dict(self):
        return {
            "feature_names": FEATURE_NAMES,
            "mode": self.mode,
            "alpha_target_fpr": self.alpha_target_fpr,
            "target_sensitivity": self.target_sensitivity,
            "tau_confirmed": self.tau_confirmed,
            "tau_probable": self.tau_probable,
            "mean": None if self.mean_ is None else self.mean_.tolist(),
            "scale": None if self.scale_ is None else self.scale_.tolist(),
            "coef": None if self.coef_ is None else self.coef_.tolist(),
            "intercept": self.intercept_,
            "n_cal_pos": self.n_cal_pos,
            "n_cal_neg": self.n_cal_neg,
        }

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        cal = cls(
            alpha_target_fpr=payload["alpha_target_fpr"],
            target_sensitivity=payload["target_sensitivity"],
            tau_confirmed=payload["tau_confirmed"],
            tau_probable=payload["tau_probable"],
        )
        cal.mode = payload["mode"]
        cal.mean_ = None if payload["mean"] is None else np.array(payload["mean"], dtype=np.float64)
        cal.scale_ = None if payload["scale"] is None else np.array(payload["scale"], dtype=np.float64)
        cal.coef_ = None if payload["coef"] is None else np.array(payload["coef"], dtype=np.float64)
        cal.intercept_ = float(payload.get("intercept", 0.0))
        cal.n_cal_pos = int(payload.get("n_cal_pos", 0))
        cal.n_cal_neg = int(payload.get("n_cal_neg", 0))
        return cal
