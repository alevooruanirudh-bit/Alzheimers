"""
Future risk from the profile (registration data).

The profile holds what a person knows without any memory test: age, gender, ethnicity,
education, BMI, lifestyle, family and health history, and seven yes/no early warning
signs. This module scores those answers with the saved background-factor model
(models/pretest_no_scores.joblib, trained by src.pretest on the training set only;
nothing is retrained here) and explains the result with SHAP.

It answers "how strongly do this person's risk factors and early warning signs match
people diagnosed with Alzheimer's disease in the research data?", shown in the app as
the chance of developing Alzheimer's or a related memory-loss condition (dementia).
Whether the condition is present NOW is answered by the current-state test (home check
+ clinical report), which uses the hybrid model with memory and daily-life scores.
"""
import json
from functools import lru_cache

import pandas as pd
import shap

from src import config
from src.data import get_train
from src.models.bundle import ModelBundle
from src.pretest import NO_SCORE_FEATURES, _no_score_matrix
from src.profile import SIGN_FIELDS, age_on
from src.schema import FIELD_BY_NAME, display_value

MODEL_FILE = "pretest_no_scores.joblib"
assert set(SIGN_FIELDS) == set(config.SYMPTOM_FEATURES)


class FutureRiskModel:
    def __init__(self):
        self.bundle = ModelBundle.load(MODEL_FILE)
        self.explainer = shap.TreeExplainer(self.bundle.model)
        X_train, _ = get_train()
        self.medians = X_train[config.RAW_FEATURES].median()
        self.lo, self.hi = X_train[config.RAW_FEATURES].min(), X_train[config.RAW_FEATURES].max()
        res = config.REPORTS_DIR / "pretest_results.json"
        self.test_metrics = (json.loads(res.read_text())["scenarios"].get("E. No memory/daily-life information")
                             if res.exists() else None)

    def _row(self, profile: dict, age: float) -> tuple[pd.DataFrame, list[str], list[dict]]:
        values = {k: profile.get(k) for k in config.RAW_FEATURES}
        values["Age"], values["BMI"] = age, profile.get("bmi")
        missing, adjusted, row = [], [], {}
        for f in config.RAW_FEATURES:
            v = values.get(f)
            if v is None and f in NO_SCORE_FEATURES:
                if f in SIGN_FIELDS:
                    v = 0.0                       # warning sign not answered: treated as "No"
                else:
                    v = self.medians[f]           # typical training value (same rule as the hybrid predictor)
                missing.append(f)
            v = float(self.medians[f] if v is None else v)   # unused by this model (scores, BP, blood tests)
            used = float(min(max(v, self.lo[f]), self.hi[f]))
            if used != v and f in ("Age", "BMI"):
                adjusted.append({"feature": f, "label": FIELD_BY_NAME[f]["label"], "given": v, "used": used})
            row[f] = used
        return _no_score_matrix(pd.DataFrame([row])), missing, adjusted

    def _describe(self, feature: str, value: float, missing: set) -> str:
        if feature == "SymptomCount":
            n = int(value)
            return f"{n} early warning sign{'s' if n != 1 else ''} reported"
        label = FIELD_BY_NAME[feature]["label"]
        if feature in missing:
            return f"{label}: not given (typical value used)"
        if FIELD_BY_NAME[feature]["kind"] == "number":
            value = round(value, 1)
        return f"{label}: {display_value(feature, value)}"

    def predict(self, profile: dict, age: float) -> dict:
        X, missing, adjusted = self._row(profile, age)
        raw = self.bundle.model.predict_proba(X)[:, 1]
        prob = float(self.bundle.calibrator.transform(raw)[0] if self.bundle.calibrator is not None else raw[0])
        sv = self.explainer(X).values[0]
        miss = set(missing)
        factors = sorted(({"feature": f, "value": float(X.iloc[0][f]), "shap": float(s),
                           "text": self._describe(f, float(X.iloc[0][f]), miss)}
                          for f, s in zip(X.columns, sv) if abs(s) > 1e-4 and f not in miss),
                         key=lambda d: -abs(d["shap"]))
        signs = {f: profile.get(f) for f in SIGN_FIELDS}
        return {"probability": prob, "risk_level": config.risk_level(prob),
                "top_increasing": [f for f in factors if f["shap"] > 0][:5],
                "top_decreasing": [f for f in factors if f["shap"] < 0][:5],
                "signs": signs, "signs_answered": all(v is not None for v in signs.values()),
                "sign_count": sum(1 for v in signs.values() if v),
                "missing": [FIELD_BY_NAME[f]["label"] for f in missing if f not in SIGN_FIELDS],
                "adjusted": adjusted, "test_metrics": self.test_metrics}


@lru_cache(maxsize=1)
def get_model() -> FutureRiskModel:
    return FutureRiskModel()


def future_risk(profile: dict | None) -> dict | None:
    """Future-risk result for a saved profile, or None for twins without a profile."""
    if not profile:
        return None
    return get_model().predict(profile, age_on(profile))
