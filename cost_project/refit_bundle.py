"""Frozen weights of the single 2026-10-01 refit (Track A MLP ensemble, Track C LSTM ensemble), for the forward run.

Why: retraining a neural network on another machine (e.g. the GitHub Actions Linux runner) gives different weights
(Track A probabilities differed by 0.049 from the locked run), so the cloud must LOAD the weights trained on the
research PC instead of retraining. Saving happens once, on the PC, inside a full cost_forward run whose reproduction
checks against the locked review run must pass (Track A < 1e-5, Track C < 1e-6) - otherwise nothing is kept.

The two functions below are line-for-line copies of cost_pipeline.fit_ensemble and cost_trackc.fit_predict
(same scaler, same purging, same targets); the only difference is that the network weights are saved or loaded
instead of being fitted again. No parameter is chosen here.
"""
import hashlib
import json
import os

import joblib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DIR = os.path.join(HERE, "frozen", "forward_refit_2026-10-01")
MANIFEST = os.path.join(DIR, "MANIFEST.json")
MODE = {"value": None}            # "save" | "load"


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def available():
    return os.path.exists(MANIFEST)


def verify():
    man = json.load(open(MANIFEST))
    for name, sha in man["files"].items():
        if _sha(os.path.join(DIR, name)) != sha:
            raise SystemExit(f"refit bundle: {name} sha256 mismatch - stop")
    return man


def fit_ensemble(Xw, y, fit, va, seeds, cfg, epochs=100):
    """Track A (copy of cost_pipeline.fit_ensemble). The scaler is refitted (deterministic); networks saved/loaded."""
    import cost_pipeline as cp
    q = cp.q
    from sklearn.preprocessing import RobustScaler
    from tensorflow import keras
    from tensorflow.keras import callbacks
    sc = RobustScaler().fit(Xw[fit])
    models, ep = [], []
    if MODE["value"] == "load":
        man = verify()
        for i, s in enumerate(seeds):
            models.append(keras.models.load_model(os.path.join(DIR, f"trackA_seed{s}.keras")))
        return sc, models, man["trackA_epochs"]
    Xtr, Xva = sc.transform(Xw[fit]), sc.transform(Xw[va])
    cw = q.class_weights(y[fit])
    for s in seeds:
        keras.backend.clear_session(); keras.utils.set_random_seed(s)
        m = q.build_model(Xtr.shape[1], **cfg)
        h = m.fit(Xtr, y[fit], validation_data=(Xva, y[va]), epochs=epochs, batch_size=64, class_weight=cw,
                  verbose=0, callbacks=[callbacks.EarlyStopping(patience=10, restore_best_weights=True)])
        m.save(os.path.join(DIR, f"trackA_seed{s}.keras")); models.append(m); ep.append(len(h.history["loss"]))
    _pending["trackA_epochs"] = ep
    return sc, models, ep


def fit_predict(X, idx, fwd, out, boundary, te, cfg, seeds):
    """Track C (copy of cost_trackc.fit_predict). Scaler and target scaling recomputed; LSTM weights saved/loaded."""
    import pandas as pd
    import cost_pipeline as cp
    q = cp.q
    from sklearn.preprocessing import RobustScaler
    from tensorflow import keras
    from tensorflow.keras import callbacks
    import cost_trackc as TC
    tr = q.eligible_before(idx, fwd, out, boundary)
    assert (out[tr] < boundary).all(), "purging violated"
    fit, iva = q.purged_inner_split(tr, idx, out)
    nf = X.shape[2]
    sc = RobustScaler().fit(X[fit][:, -1, :])
    S = lambda A: sc.transform(A.reshape(-1, nf)).reshape(A.shape).astype("float32")
    mu, sd = float(np.mean(fwd[fit])), float(np.std(fwd[fit]))
    yz = ((fwd - mu) / sd).astype("float32")
    Xf, Xv, Xt = S(X[fit]), S(X[iva]), S(X[te])
    P, ep = [], []
    man = verify() if MODE["value"] == "load" else None
    for s in seeds:
        path = os.path.join(DIR, f"trackC_seed{s}.keras")
        if man is not None:
            m = keras.models.load_model(path)
        else:
            keras.backend.clear_session(); keras.utils.set_random_seed(s)
            m = TC.build(cfg["cell"], cfg["units"], cfg["lookback"], nf)
            h = m.fit(Xf, yz[fit], validation_data=(Xv, yz[iva]), epochs=60, batch_size=128, verbose=0,
                      callbacks=[callbacks.EarlyStopping(patience=8, restore_best_weights=True)])
            m.save(path); ep.append(len(h.history["loss"]))
        P.append(m.predict(Xt, verbose=0).ravel() * sd + mu)
    if man is not None:
        ep = man["trackC_epochs"]
    else:
        _pending["trackC_epochs"] = ep
    info = {"boundary": str(pd.Timestamp(boundary).date()), "train_rows": len(tr), "fit_rows": len(fit),
            "inner_val_rows": len(iva), "last_train_outcome": str(out[tr].max().date()), "train_mean": mu,
            "train_std": sd, "epochs": ep}
    return np.array(P), info


_pending = {}


def write_manifest(checks):
    files = {f: _sha(os.path.join(DIR, f)) for f in sorted(os.listdir(DIR)) if f.endswith(".keras")}
    man = {"refit_boundary": "2026-10-01", "created_by": "cost_forward.py --save-bundle (research PC)",
           "reproduction_checks_passed": checks, "trackA_epochs": _pending["trackA_epochs"],
           "trackC_epochs": _pending["trackC_epochs"], "files": files}
    with open(MANIFEST, "w") as f:
        json.dump(man, f, indent=1, default=str)
    return man


def install(mode):
    """Route the two training functions through this module (save on the PC once, load everywhere afterwards)."""
    import cost_pipeline as cp
    import cost_trackc as TC
    MODE["value"] = mode
    if mode == "save":
        os.makedirs(DIR, exist_ok=True)
    cp.fit_ensemble = fit_ensemble
    TC.fit_predict = fit_predict
