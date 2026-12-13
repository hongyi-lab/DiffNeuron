"""DiffNeuron on DCASE 2025 Task 2 and ECG5000 with three frozen backbones (Section 4).

Sample-level anomaly detection. Every recording or heartbeat is a Morlet
scalogram resized to 224 x 224 (audio_data.py, ecg_data.py, scalogram.py).
For every (cell, backbone) the script
  1. averages the native-neuron activations H at the operating layer over up
     to 256 normal training samples, token by token, to form the reference A,
     and stores |H_B - A| for every test sample B (Eq. (5)).
  2. runs ten calibration resamples. Each resample draws a stratified 40%
     calibration subset and evaluates on the remaining 60%. Every token of a
     sample takes the sample label (M_i(p) = y_i), the neurons are ranked by
     differential selectivity (DS, Eq. (6)) and K* maximizes the calibration
     sample AUROC (Eq. (7) with delta_K = 0). The sample score is the q = 0.9
     quantile over tokens of the l2 readout (Eq. (8)). AUROC, AP and the
     DCASE score components are computed from these continuous scores; no
     threshold is fitted.

Cells: Audio-<machine> for the seven DCASE machine types and ECG-ecg5000.
DCASE 2025 reports Omega, the harmonic mean of the source AUC, target AUC and
pAUC (FPR <= 0.1) of all machine types; overall DCASE AUROC is the mean over
machine types. ECG5000 reports beat AUROC. The DINOv3-L cells give Table 2
(DCASE 2025, ECG5000) and the 1-block column of Table 9; the DINOv2-L and
CLIP-L cells give the supplementary results.

Outputs, under $DIFFNEURON_ROOT/results/main:
  cache/<cell>_<backbone>_dz.npy    fp16 differences [samples, tokens, U]
  cache/<cell>_<backbone>_meta.npz  sample labels y and DCASE domains dom
  eval/<cell>_<backbone>.json       metrics of every resample
  eval/Audio_<backbone>.json        DCASE Omega and machine-mean AUROC of every resample
  summary_sample.csv                mean and std over resamples of the sample cells

Extraction and evaluation skip finished cells, so an interrupted run resumes.
Missing audio scalograms are built from the raw recordings on first use.

Usage:
  DIFFNEURON_ROOT=/path/to/root python main/run_audio_ecg.py
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback

import numpy as np
import torch
from scipy.stats import hmean
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.utils.extmath import randomized_svd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import audio_data  # noqa: E402
import ecg_data  # noqa: E402
import run_visual as R  # noqa: E402
from scalogram import ecg_scalogram  # noqa: E402

ROOT = R.ROOT
OUT = R.OUT
DEV = R.DEV

SIDE = 224                     # sample-level input resolution
SEEDS = 10                     # calibration resamples
POOL_FRAC = 0.4                # calibration fraction of each resample
Q = 0.9                        # token quantile of the sample score
KGRID = R.KGRID
# Same backbones and operating layers as run_visual.py (0-based blocks 23, 23
# and 18 are layers 24, 24 and 19 in the paper), at input side 224.
BACKBONES = [dict(b, side=SIDE) for b in R.BACKBONES]
MACHINES = audio_data.MACHINES
AUDIO_REP = "cwt_morlet"
ECG_SETS = ["ecg5000"]
MAX_ECG_TEST = 2000            # ECG5000 test beats, capped with the class ratio kept
MAX_REF = 256                  # normal training samples averaged into the reference


log = R.log


# ------------------------------------------------------------------ extraction
def make_extractor(spec):
    """Return neur(img01) -> native activations [tokens, U] and a release function."""
    model, block, fwd, (mean, std) = R.load_backbone(spec)
    store = {}
    R.down_proj(block.mlp).register_forward_pre_hook(
        lambda m, i: store.__setitem__("h", i[0].detach()))
    mn = torch.tensor(mean).view(1, 3, 1, 1).to(DEV)
    sd = torch.tensor(std).view(1, 3, 1, 1).to(DEV)
    patch = 16 if "v3" in spec.get("entry", "") else 14
    npatch = (SIDE // patch) ** 2               # 196 for DINOv3-L, 256 otherwise

    @torch.no_grad()
    def neur(img01):
        """img01: [H, W] or [3, H, W] in [0, 1] -> fp32 [patch tokens, U]."""
        x = img01
        if x.dim() == 2:
            x = x.unsqueeze(0).repeat(3, 1, 1)
        x = x.unsqueeze(0).float().to(DEV)
        if x.shape[-1] != SIDE or x.shape[-2] != SIDE:
            x = torch.nn.functional.interpolate(x, size=(SIDE, SIDE),
                                                mode="bilinear", align_corners=False)
        fwd(model, (x - mn) / sd)
        h = store["h"]
        if h.dim() == 3:
            h = h.squeeze(0) if h.shape[0] == 1 else (h.squeeze(1) if h.shape[1] == 1 else h)
        return h[-npatch:].float()              # drop class and register tokens

    def close():
        nonlocal model
        model = None
        torch.cuda.empty_cache()
    return neur, close


# ------------------------------------------------------------------ data cells
def audio_cell_data(machine):
    """Reference scalograms (at most MAX_REF), test scalograms, labels, domains."""
    d = torch.load(audio_data.cache_repimg(machine), map_location="cpu", weights_only=False)
    tr = d["train_img"].float()
    te = d["test_img"].float()
    y = np.asarray(d["test_is_anom"]).astype(np.int8)
    dom = np.asarray(d["test_domain"])
    if len(tr) > MAX_REF:
        tr = tr[np.random.default_rng(0).choice(len(tr), MAX_REF, replace=False)]
    return [tr[i] for i in range(len(tr))], [te[i] for i in range(len(te))], y, dom


def ecg_cell_data(dsname):
    """Reference beat scalograms (at most MAX_REF), test beat scalograms, labels."""
    tn, test_x, anom = ecg_data.beats(dsname, MAX_ECG_TEST)
    if len(tn) > MAX_REF:
        tn = [tn[i] for i in np.random.default_rng(0).choice(len(tn), MAX_REF, replace=False)]

    def to_img(b):
        return torch.from_numpy(np.ascontiguousarray(ecg_scalogram(b))).float()
    an = anom.astype(np.int8)
    return ([to_img(b) for b in tn], [to_img(b) for b in test_x], an,
            np.array(["source"] * len(an)))


CELLS = [dict(name=f"Audio-{m}", loader=(lambda m=m: audio_cell_data(m)))
         for m in MACHINES] + \
        [dict(name=f"ECG-{d}", loader=(lambda d=d: ecg_cell_data(d)))
         for d in ECG_SETS]


def extract_cell(cell, spec):
    """Store |H_B - A| of every test sample as fp16 plus a label file."""
    os.makedirs(f"{OUT}/cache", exist_ok=True)
    tag = f"{cell['name']}_{spec['key']}"
    meta = f"{OUT}/cache/{tag}_meta.npz"
    if os.path.exists(meta):
        return
    refs, tests, y, dom = cell["loader"]()
    neur, close = make_extractor(spec)
    ref_sum, n = None, 0
    for r in refs:
        g = neur(r)
        ref_sum = g if ref_sum is None else ref_sum + g
        n += 1
    ref = ref_sum / max(n, 1)                 # per-token mean of the normal samples
    dzs = []
    for i, t in enumerate(tests):
        dzs.append((neur(t) - ref).abs().half().cpu().numpy())
        if (i + 1) % 200 == 0:
            log(f"    {tag}: {i+1}/{len(tests)}")
    close()
    DZ = np.stack(dzs)
    np.save(f"{OUT}/cache/{tag}_dz.npy", DZ)
    np.savez_compressed(meta, n=len(DZ), T=DZ.shape[1], H=DZ.shape[2],
                        y=y[:len(DZ)], dom=dom[:len(DZ)].astype("U8"))
    log(f"    cached {tag} ({len(DZ)} samples, T={DZ.shape[1]})")


# ------------------------------------------------------------------ evaluation
def qscore(X, cols, T, mode="l2"):
    """Sample scores: q = 0.9 quantile over tokens of the readout over cols.

    X is [samples * tokens, U]; returns [samples]. mode "l2" is Eq. (8);
    "l1" and "linf" are the alternative distances.
    """
    S = X[:, cols]
    if mode == "l2":
        v = np.sqrt(np.square(S).sum(1))
    elif mode == "l1":
        v = np.abs(S).sum(1)
    else:
        v = np.abs(S).max(1)
    return np.quantile(v.reshape(-1, T), Q, axis=1)


def pack(ts, yt):
    """Test sample AUROC and AP from continuous scores, without a threshold."""
    return dict(auroc=float(roc_auc_score(yt, ts)),
                ap=float(average_precision_score(yt, ts)))


def eval_cell(cell, spec):
    """Run the calibration resamples of one cell and save their metrics."""
    os.makedirs(f"{OUT}/eval", exist_ok=True)
    tag = f"{cell['name']}_{spec['key']}"
    jpath = f"{OUT}/eval/{tag}.json"
    if os.path.exists(jpath):
        return
    meta = np.load(f"{OUT}/cache/{tag}_meta.npz")
    N, T, H = int(meta["n"]), int(meta["T"]), int(meta["H"])
    Y = meta["y"][:N]
    DOM = meta["dom"][:N] if "dom" in meta.files else np.array(["source"] * N)
    DZ = np.load(f"{OUT}/cache/{tag}_dz.npy", mmap_mode="r")[:N]
    res = {"n_test": N, "H": H, "fam": "AD", "protocol": "sample", "seeds": []}
    if len(np.unique(Y)) < 2:
        json.dump(res, open(jpath, "w")); return
    X = np.asarray(DZ).reshape(-1, H).astype(np.float32)   # sample cells fit in memory
    for sd in range(SEEDS):
        # Stratified calibration subset: POOL_FRAC of each class.
        rng = np.random.default_rng(sd)
        pos = rng.permutation(np.where(Y == 1)[0]); neg = rng.permutation(np.where(Y == 0)[0])
        ncp = max(2, int(len(pos) * POOL_FRAC)); ncn = max(2, int(len(neg) * POOL_FRAC))
        # ci must be sorted: Xc and Xt below follow the item order of X, so
        # labels built from ci and ti must follow it too.
        ci = np.sort(np.concatenate([pos[:ncp], neg[:ncn]]))
        ti = np.setdiff1d(np.arange(N), ci)
        if len(np.unique(Y[ti])) < 2:
            continue
        ctok = np.zeros(N, bool); ctok[ci] = True
        tokmask = np.repeat(ctok, T)
        Xc = X[tokmask]; Xt = X[~tokmask]
        yc_tok = np.repeat(Y[ci], T)            # every token takes its sample label
        fg = Xc[yc_tok == 1].mean(0); bg = Xc[yc_tok == 0].mean(0)
        ds_u = R.ds_score(fg, bg)
        # Rank by [S_u]_+ in decreasing order (Eq. (6)).
        order = np.argsort(np.maximum(ds_u, 0))[::-1].copy()
        yc, yt = Y[ci], Y[ti]
        # K* maximizes the calibration sample AUROC (Eq. (7), delta_K = 0);
        # ties go to the smaller K.
        csq = np.cumsum(np.square(Xc[:, order]), axis=1)
        aucs = {}
        for k in [k for k in KGRID if k <= H]:
            cs = np.quantile(np.sqrt(csq[:, k - 1]).reshape(-1, T), Q, axis=1)
            aucs[k] = roc_auc_score(yc, cs)
        K = max(aucs, key=aucs.get)
        sel = order[:K]
        del csq
        # Selection controls, as in run_visual.py.
        var = Xc.var(0)
        ranks = {"target_mean": np.argsort(fg)[::-1][:K],
                 "gap": np.argsort(fg - bg)[::-1][:K],
                 "unsigned_ds": np.argsort(np.abs(ds_u))[::-1][:K],
                 "energy": np.argsort(Xc.mean(0))[::-1][:K],
                 "variance": np.argsort(var)[::-1][:K],
                 "random": np.random.default_rng(1000 + sd).choice(H, K, replace=False)}
        pool = np.setdiff1d(np.arange(H), sel)
        used = np.zeros(len(pool), bool); vm = []
        for c in sel:
            # When K* approaches U the unselected pool runs out; the control
            # then keeps only the matched units found so far.
            if used.all():
                break
            j = np.argmin(np.abs(var[pool] - var[c]) + used * 1e18)
            vm.append(int(pool[j])); used[j] = True
        if vm:                                  # undefined when K* = U
            ranks["variance_matched"] = np.array(vm, dtype=np.int64)
        sub = Xc[np.random.default_rng(2000 + sd).choice(len(Xc), min(6000, len(Xc)), replace=False)]
        ncomp = int(min(K, 512, H - 1))
        _, _, Vt = randomized_svd(sub - sub.mean(0), n_components=ncomp, random_state=sd)

        S = {"seed": int(sd), "kstar": int(K)}
        ts_m = qscore(Xt, sel, T)
        S["main"] = pack(ts_m, yt)
        S["main"]["img_auroc"] = S["main"]["auroc"]     # sample (beat or recording) AUROC
        # DCASE score components of this machine: AUC on source-domain clips,
        # AUC on target-domain clips and pAUC (FPR <= 0.1) on all clips.
        # aggregate_audio() pools them over machine types into Omega.
        dt = DOM[ti]
        comp = {}
        try:
            src = dt == "source"; tgt = dt == "target"
            if src.sum() > 0 and len(np.unique(yt[src])) == 2:
                comp["auc_source"] = float(roc_auc_score(yt[src], ts_m[src]))
            if tgt.sum() > 0 and len(np.unique(yt[tgt])) == 2:
                comp["auc_target"] = float(roc_auc_score(yt[tgt], ts_m[tgt]))
            comp["pauc"] = float(roc_auc_score(yt, ts_m, max_fpr=0.1))
        except Exception:
            pass
        S["main"]["omega_components"] = comp
        if comp:
            vals = [v for v in comp.values() if np.isfinite(v) and v > 0]
            S["main"]["omega"] = float(hmean(vals)) if len(vals) >= 2 else float("nan")
        else:
            S["main"]["omega"] = float("nan")
        # Test sample AUROC of the top-K DS-ranked neurons for every K.
        csqT = np.cumsum(np.square(Xt[:, order]), axis=1)
        S["ksweep"] = {}
        for k in [k for k in KGRID if k <= H]:
            ts_k = np.quantile(np.sqrt(csqT[:, k - 1]).reshape(-1, T), Q, axis=1)
            S["ksweep"][str(k)] = float(roc_auc_score(yt, ts_k))
        del csqT
        abl = {nm: pack(qscore(Xt, cc, T), yt) for nm, cc in ranks.items()}
        ts_f = qscore(Xt, np.arange(H), T)
        abl["full"] = pack(ts_f, yt)
        prt = np.linalg.norm(Xt @ Vt.T, axis=1).reshape(-1, T)
        abl["pca"] = pack(np.quantile(prt, Q, axis=1), yt)
        S["select_abl"] = abl
        # l1 and l_inf distances over the same selected neurons.
        S["score_abl"] = {nm: pack(qscore(Xt, sel, T, nm), yt) for nm in ("l1", "linf")}
        unsel = np.setdiff1d(np.arange(H), sel)
        S["specificity"] = dict(
            sel_ratio=float(ts_m[yt == 1].mean() / max(ts_m[yt == 0].mean(), 1e-9)),
            full_ratio=float(ts_f[yt == 1].mean() / max(ts_f[yt == 0].mean(), 1e-9)),
            unselected_auroc=(float(roc_auc_score(yt, qscore(Xt, unsel, T)))
                              if len(unsel) else float("nan")))
        res["seeds"].append(S)
        log(f"    {tag} seed {sd}: K*={K} sample AUROC {S['main']['auroc']:.3f} "
            f"AP {S['main']['ap']:.3f}")
    if res["seeds"]:
        for key in ("auroc", "ap", "img_auroc", "omega"):
            v = [s["main"][key] for s in res["seeds"] if key in s["main"]]
            if v:
                res[f"{key}_mean"] = float(np.mean(v)); res[f"{key}_std"] = float(np.std(v))
        res["kstar_list"] = [s["kstar"] for s in res["seeds"]]
    json.dump(res, open(jpath, "w"), indent=1)
    log(f"  eval done -> {jpath}")


def aggregate_audio():
    """Write Audio_<backbone>.json with the DCASE 2025 scores of every resample.

    Omega is one harmonic mean of {AUC_source, AUC_target, pAUC} pooled over
    all machine types of a resample, not a mean of per-machine values. AUROC is
    the arithmetic mean over machine types. Resamples are paired by position
    in each machine's list of resamples.
    """
    for spec in BACKBONES:
        per_auc, comps, names, seed_ids = [], [], [], None
        for m in MACHINES:
            p = f"{OUT}/eval/Audio-{m}_{spec['key']}.json"
            if not os.path.exists(p):
                continue
            r = json.load(open(p))
            if not r.get("seeds"):
                continue
            names.append(m)
            per_auc.append([s_["main"]["auroc"] for s_ in r["seeds"]])
            comps.append([s_["main"].get("omega_components", {}) for s_ in r["seeds"]])
            if seed_ids is None:
                seed_ids = [s_["seed"] for s_ in r["seeds"]]
        if not per_auc:
            continue
        nmin = min(len(x) for x in per_auc)
        M = np.array([x[:nmin] for x in per_auc])           # [machines, resamples]
        seed_auroc = M.mean(0)
        seed_omega = []
        for si in range(nmin):
            vals = []
            for mi in range(len(comps)):
                for v in comps[mi][si].values():
                    if v is not None and np.isfinite(v) and v > 0:
                        vals.append(v)
            seed_omega.append(float(hmean(vals)) if len(vals) >= 2 else float("nan"))
        seed_omega = np.array(seed_omega, dtype=float)
        agg = {"n_test": len(names), "fam": "AD", "protocol": "sample-agg",
               "machines": len(names), "machine_names": names,
               "auroc_mean": float(seed_auroc.mean()),
               "auroc_std": float(seed_auroc.std()),
               "omega_mean": float(np.nanmean(seed_omega)),
               "omega_std": float(np.nanstd(seed_omega)),
               "omega_definition": "DCASE 2025 Task 2 score: harmonic mean of "
                                   "{AUC_source, AUC_target, pAUC(FPR<=0.1)} pooled "
                                   "over all machine types within each resample",
               "per_machine_auroc": {m: float(np.mean(x)) for m, x in zip(names, per_auc)},
               "seeds": [{"seed": int(sid), "main": {"auroc": float(a), "omega": float(o)}}
                         for sid, a, o in zip(seed_ids, seed_auroc, seed_omega)],
               "kstar_list": []}
        json.dump(agg, open(f"{OUT}/eval/Audio_{spec['key']}.json", "w"), indent=1)
        log(f"  wrote Audio_{spec['key']}.json: AUROC {agg['auroc_mean']:.3f} "
            f"Omega {agg['omega_mean']:.3f}")


def summarize_all():
    """Write summary_sample.csv: mean and std over resamples of the sample cells.

    The Audio row holds the DCASE 2025 scores of aggregate_audio(); its n_test
    is the number of machine types. Omega is written for the audio rows only.
    """
    order_ds = ["Audio"] + [c["name"] for c in CELLS]
    hdr = ("dataset,backbone,n_test,auroc_mean,auroc_std,ap_mean,ap_std,"
           "omega_mean,omega_std,kstar_median")
    rows = [hdr]
    for ds in order_ds:
        for spec in BACKBONES:
            p = f"{OUT}/eval/{ds}_{spec['key']}.json"
            if not os.path.exists(p):
                continue
            r = json.load(open(p))
            if not r.get("seeds"):
                continue

            def g(k):
                if k.startswith("omega") and not ds.startswith("Audio"):
                    return ""
                return f"{r[k]:.4f}" if k in r else ""
            km = int(np.median(r["kstar_list"])) if r.get("kstar_list") else ""
            rows.append(f"{ds},{spec['key']},{r.get('n_test', '')},"
                        f"{g('auroc_mean')},{g('auroc_std')},{g('ap_mean')},{g('ap_std')},"
                        f"{g('omega_mean')},{g('omega_std')},{km}")
    open(f"{OUT}/summary_sample.csv", "w").write("\n".join(rows) + "\n")
    log("wrote summary_sample.csv")
    for r in rows:
        print("  " + r, flush=True)


def main():
    t0 = time.time()
    log(f"start: {len(CELLS)} sample cells x {len(BACKBONES)} backbones x {SEEDS} resamples")
    for spec in BACKBONES:
        for cell in CELLS:
            tag = f"{cell['name']}/{spec['key']}"
            try:
                t = time.time()
                extract_cell(cell, spec)
                log(f"  [{tag}] extract ok ({time.time()-t:.0f}s)")
            except Exception as e:
                log(f"  [{tag}] extraction failed: {e}")
                traceback.print_exc()
    for spec in BACKBONES:
        for cell in CELLS:
            tag = f"{cell['name']}/{spec['key']}"
            try:
                eval_cell(cell, spec)
            except Exception as e:
                log(f"  [{tag}] evaluation failed: {e}")
                traceback.print_exc()
    aggregate_audio()
    summarize_all()
    log(f"done in {(time.time()-t0)/3600:.1f} h")


if __name__ == "__main__":
    main()
