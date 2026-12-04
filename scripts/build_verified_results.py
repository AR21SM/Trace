import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def compute_eer(y_true, y_score):
    fpr, tpr, _ = roc_curve(y_true, y_score)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fnr - fpr)))
    return float(0.5 * (fpr[idx] + fnr[idx]))


def paired_tests(a, b, n_boot=10000, seed=42):
    rng = np.random.default_rng(seed)
    diffs = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(diffs)
    obs = float(np.mean(diffs))
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diffs[idx].mean(axis=1)
    ci_low = float(np.percentile(boot_means, 2.5))
    ci_high = float(np.percentile(boot_means, 97.5))
    if np.allclose(diffs, 0.0):
        w_p = 1.0
    else:
        try:
            _, w_p = stats.wilcoxon(diffs, zero_method="wilcox")
            w_p = float(w_p)
        except Exception:
            w_p = 1.0
    return {"mean_diff": obs, "ci95": [ci_low, ci_high], "wilcoxon_p": w_p}


def exact_mcnemar(p_before, p_after, is_fake):
    p_before = np.asarray(p_before, dtype=np.float64)
    p_after = np.asarray(p_after, dtype=np.float64)
    if is_fake:
        new_err = int(((p_before >= 0.5) & (p_after < 0.5)).sum())
        fixed_err = int(((p_before < 0.5) & (p_after >= 0.5)).sum())
    else:
        new_err = int(((p_before < 0.5) & (p_after >= 0.5)).sum())
        fixed_err = int(((p_before >= 0.5) & (p_after < 0.5)).sum())
    n_disc = new_err + fixed_err
    p_val = 1.0 if n_disc == 0 else float(stats.binomtest(new_err, n_disc, 0.5).pvalue)
    return {"new_err": new_err, "fixed_err": fixed_err, "net_delta_err": new_err - fixed_err, "mcnemar_p": p_val}


def compute_single_ref_audit():
    df = pd.read_csv("results/v2_single_ref_audit.csv")
    piv_p = df.pivot(
        index=["identity", "target_sample_id", "fake_label", "target_category", "modify_type", "referee_split"],
        columns="condition",
        values="fake_prob",
    ).reset_index()
    piv_m = df.pivot(
        index=["identity", "target_sample_id", "fake_label", "target_category", "modify_type", "referee_split"],
        columns="condition",
        values="rf_logit_margin",
    ).reset_index()
    piv_id = df.pivot(
        index=["identity", "target_sample_id", "fake_label", "target_category", "modify_type", "referee_split"],
        columns="condition",
        values="same_id_prob",
    ).reset_index()
    piv = piv_p.merge(
        piv_m, on=["identity", "target_sample_id", "fake_label", "target_category", "modify_type", "referee_split"], suffixes=("_p", "_m")
    ).merge(
        piv_id, on=["identity", "target_sample_id", "fake_label", "target_category", "modify_type", "referee_split"]
    )
    for c in ["clean", "video_sham", "wav2lip", "audio_sham", "hifigan"]:
        piv.rename(columns={c: f"{c}_id"}, inplace=True)

    def summarize_subset(sub, is_fake):
        out = {"n": int(len(sub))}
        for cond in ["clean", "video_sham", "wav2lip", "audio_sham", "hifigan"]:
            probs = sub[f"{cond}_p"].values
            err = float((probs < 0.5).mean()) if is_fake else float((probs >= 0.5).mean())
            out[cond] = {
                "err": err,
                "n_err": int((probs < 0.5).sum()) if is_fake else int((probs >= 0.5).sum()),
                "mean_pfake": float(probs.mean()),
                "mean_margin": float(sub[f"{cond}_m"].mean()),
                "mean_sameid": float(sub[f"{cond}_id"].mean()),
            }
        contrasts = [
            ("clean_to_vsham", "clean", "video_sham"),
            ("vsham_to_w2l", "video_sham", "wav2lip"),
            ("clean_to_asham", "clean", "audio_sham"),
            ("asham_to_hifi", "audio_sham", "hifigan"),
        ]
        out["contrasts"] = {}
        for cname, c1, c2 in contrasts:
            out["contrasts"][cname] = {
                "margin": paired_tests(sub[f"{c2}_m"], sub[f"{c1}_m"]),
                "pfake": paired_tests(sub[f"{c2}_p"], sub[f"{c1}_p"]),
                "sameid": paired_tests(sub[f"{c2}_id"], sub[f"{c1}_id"]),
                "flips": exact_mcnemar(sub[f"{c1}_p"], sub[f"{c2}_p"], is_fake),
            }
        return out

    res = {
        "all_fake": summarize_subset(piv[piv["fake_label"] == 1], True),
        "all_real": summarize_subset(piv[piv["fake_label"] == 0], False),
        "rvfa_B": summarize_subset(piv[piv["target_category"] == "B"], True),
        "fvra_C": summarize_subset(piv[piv["target_category"] == "C"], True),
        "fvfa_D": summarize_subset(piv[piv["target_category"] == "D"], True),
        "heldout_fake": summarize_subset(piv[(piv["fake_label"] == 1) & (piv["referee_split"] == "test")], True),
        "heldout_rvfa": summarize_subset(piv[(piv["target_category"] == "B") & (piv["referee_split"] == "test")], True),
        "heldout_real": summarize_subset(piv[(piv["fake_label"] == 0) & (piv["referee_split"] == "test")], False),
    }

    y_all = piv["fake_label"].values
    piv_ho = piv[piv["referee_split"] == "test"]
    y_ho = piv_ho["fake_label"].values
    res["global_200"] = {}
    res["heldout_global"] = {}
    for cond in ["clean", "video_sham", "wav2lip", "audio_sham", "hifigan"]:
        p_all = piv[f"{cond}_p"].values
        res["global_200"][cond] = {
            "roc_auc": float(roc_auc_score(y_all, p_all)),
            "eer": compute_eer(y_all, p_all),
            "acc": float(((p_all >= 0.5).astype(int) == y_all).mean()),
        }
        p_ho = piv_ho[f"{cond}_p"].values
        res["heldout_global"][cond] = {
            "n": int(len(piv_ho)),
            "roc_auc": float(roc_auc_score(y_ho, p_ho)),
            "eer": compute_eer(y_ho, p_ho),
            "acc": float(((p_ho >= 0.5).astype(int) == y_ho).mean()),
        }
    return res


def compute_asymmetry_and_controls():
    df_w2l = pd.read_csv("results/v2_directed_pairs_w2l.csv")
    df_sham = pd.read_csv("results/v2_directed_pairs_sham.csv")
    df_hifi = pd.read_csv("results/v2_directed_pairs_hifi.csv")

    out = {"w2l_asymmetry": {}, "sham_control": {}, "hifi_asymmetry": {}}
    for (t1, t2), grp in df_w2l.groupby(["clip1_type", "clip2_type"]):
        out["w2l_asymmetry"][f"{t1}_vs_{t2}"] = {
            "count": int(len(grp)),
            "same_id_mean": float(grp["same_id_prob"].mean()),
            "same_id_median": float(grp["same_id_prob"].median()),
            "fake_prob_mean": float(grp["fake_prob"].mean()),
            "fake_prob_median": float(grp["fake_prob"].median()),
        }

    sham_meds = df_sham.groupby(["identity", "clip1_name"])["same_id_prob"].median()
    clean_vs_clean = df_w2l[(df_w2l["clip1_type"] == "clean") & (df_w2l["clip2_type"] == "clean")]
    clean_meds = clean_vs_clean.groupby(["identity", "clip1_name"])["same_id_prob"].median()
    out["sham_control"] = {
        "pair_count": int(len(df_sham)),
        "same_id_mean": float(df_sham["same_id_prob"].mean()),
        "same_id_median": float(df_sham["same_id_prob"].median()),
        "fake_prob_mean": float(df_sham["fake_prob"].mean()),
        "clip_retained_tau05_rate": float((sham_meds >= 0.5).mean()),
        "clean_clip_retained_tau05_rate": float((clean_meds >= 0.5).mean()),
    }

    for (t1, t2), grp in df_hifi.groupby(["clip1_type", "clip2_type"]):
        out["hifi_asymmetry"][f"{t1}_vs_{t2}"] = {
            "count": int(len(grp)),
            "same_id_mean": float(grp["same_id_prob"].mean()),
            "same_id_median": float(grp["same_id_prob"].median()),
            "fake_prob_mean": float(grp["fake_prob"].mean()),
            "fake_prob_median": float(grp["fake_prob"].median()),
        }
    return out


def compute_screening_and_defense():
    df_w2l = pd.read_csv("results/v2_directed_pairs_w2l.csv")
    df_hifi = pd.read_csv("results/v2_directed_pairs_hifi.csv")
    df_gal = pd.read_csv("results/v2_gallery_target_ref.csv")
    df_t = pd.read_csv("results/v2_verified_targets_manifest.csv")
    with open("results/phase3c_external_embeddings.json") as f:
        ext_embs = json.load(f)

    emb_map = {}
    for r in ext_embs:
        f_emb = np.asarray(r["face_embedding"], dtype=np.float32)
        s_emb = np.asarray(r["speaker_embedding"], dtype=np.float32)
        f_emb = f_emb / (np.linalg.norm(f_emb) + 1e-12)
        s_emb = s_emb / (np.linalg.norm(s_emb) + 1e-12)
        emb_map[(r["identity"], r["clip_name"])] = (f_emb, s_emb)

    dir_id = {}
    dir_rp = {}
    for r in df_w2l.itertuples():
        dir_id[(r.identity, r.clip1_name, r.clip2_name)] = float(r.same_id_prob)
        dir_rp[(r.identity, r.clip1_name, r.clip2_name)] = float(1.0 - r.fake_prob)

    hifi_id = {}
    for r in df_hifi.itertuples():
        hifi_id[(r.identity, r.clip1_name, r.clip2_name)] = float(r.same_id_prob)

    tr_map = {}
    for r in df_gal.itertuples():
        tr_map[(r.target_sample_id, r.ref_name)] = (float(r.fake_prob), float(r.rf_logit_margin))

    tmeta = {}
    for r in df_t.itertuples():
        tmeta.setdefault(r.identity, {})[r.target_type] = {
            "sid": r.target_sample_id,
            "fake_label": int(r.fake_label),
            "cat": r.target_category,
            "split": r.referee_split,
        }

    unique_ids = sorted(tmeta.keys())
    placements_by_pct = {
        0: [()],
        20: list(itertools.combinations(range(1, 6), 1)),
        40: list(itertools.combinations(range(1, 6), 2)),
        60: list(itertools.combinations(range(1, 6), 3)),
        80: list(itertools.combinations(range(1, 6), 4)),
    }

    def get_trusts(ident, members, method, pair_dict=dir_id):
        k = len(members)
        out = []
        for i in range(k):
            ci = members[i][0]
            if method == "trace_1peer":
                cj = members[(i + 1) % k][0]
                out.append(pair_dict[(ident, ci, cj)])
                continue
            vals = []
            for j in range(k):
                if i == j:
                    continue
                cj = members[j][0]
                if method in ("trace_sameid_med", "trace_sameid_mean"):
                    vals.append(pair_dict[(ident, ci, cj)])
                elif method == "trace_realprob_med":
                    vals.append(dir_rp[(ident, ci, cj)])
                elif method == "sym_avg_med":
                    vals.append(0.5 * (pair_dict[(ident, ci, cj)] + pair_dict[(ident, cj, ci)]))
                elif method == "naive_undir_med":
                    if i < j:
                        vals.append(pair_dict[(ident, ci, cj)])
                    else:
                        vals.append(pair_dict[(ident, cj, ci)])
                elif method == "face_med":
                    vals.append(float(np.dot(emb_map[(ident, ci)][0], emb_map[(ident, cj)][0])))
                elif method == "speaker_med":
                    vals.append(float(np.dot(emb_map[(ident, ci)][1], emb_map[(ident, cj)][1])))
                elif method == "multimodal_med":
                    vf = float(np.dot(emb_map[(ident, ci)][0], emb_map[(ident, cj)][0]))
                    vs = float(np.dot(emb_map[(ident, ci)][1], emb_map[(ident, cj)][1]))
                    vals.append(0.5 * vf + 0.5 * vs)
            out.append(float(np.mean(vals)) if method.endswith("_mean") else float(np.median(vals)))
        return out

    screen_methods = [
        "face_med",
        "speaker_med",
        "multimodal_med",
        "naive_undir_med",
        "sym_avg_med",
        "trace_1peer",
        "trace_sameid_med",
        "trace_sameid_mean",
        "trace_realprob_med",
    ]
    screening = {}
    slot_inv_20 = {}
    clean_0pct_recall = {}

    for m in ["trace_sameid_med", "trace_realprob_med", "trace_1peer", "sym_avg_med"]:
        kept_tot, fallbacks = 0, 0
        for ident in unique_ids:
            members = [(f"R{r}_clean", 0) for r in range(1, 6)]
            ts = get_trusts(ident, members, m)
            kept = [i for i in range(5) if ts[i] >= 0.5]
            if not kept:
                fallbacks += 1
                kept = [int(np.argmax(ts))]
            kept_tot += len(kept)
        clean_0pct_recall[m] = {"clean_recall": kept_tot / 500.0, "fallback_rate": fallbacks / 100.0}

    for pct in [20, 40, 60, 80]:
        screening[f"{pct}%"] = {}
        n_clean_true = 5 - (pct // 20)
        for m in screen_methods:
            y_c, s_a = [], []
            top3_excl, top3_pure, adapt_excl, adapt_pure, adapt_clean, fb_cnt = 0, 0, 0, 0, 0, 0
            c_tot, cl_tot, g_tot = 0, 0, 0
            slot_pure = {r: [] for r in range(1, 6)}

            for ident in unique_ids:
                for crank in placements_by_pct[pct]:
                    cset = set(crank)
                    members = [(f"R{r}_w2l" if r in cset else f"R{r}_clean", int(r in cset)) for r in range(1, 6)]
                    ts = get_trusts(ident, members, m)
                    g_tot += 1
                    for (_, is_c), v in zip(members, ts):
                        y_c.append(is_c)
                        s_a.append(-v)

                    order = np.argsort(ts)[::-1]
                    top3_c = sum(members[i][1] for i in order[:3])
                    bot2_c = sum(members[i][1] for i in order[3:])
                    top3_excl += bot2_c
                    c_tot += len(cset)
                    cl_tot += n_clean_true
                    if top3_c == 0:
                        top3_pure += 1
                    if pct == 20:
                        slot_pure[crank[0]].append(int(top3_c == 0))

                    a_idx = [i for i in order if ts[i] >= 0.5]
                    if not a_idx:
                        fb_cnt += 1
                        a_idx = [order[0]]
                    a_c = sum(members[i][1] for i in a_idx)
                    a_cl = sum(1 - members[i][1] for i in a_idx)
                    adapt_excl += (len(cset) - a_c)
                    adapt_clean += a_cl
                    if a_c == 0:
                        adapt_pure += 1

            screening[f"{pct}%"][m] = {
                "roc_auc": float(roc_auc_score(y_c, s_a)),
                "ap": float(average_precision_score(y_c, s_a)),
                "top3_excl": float(top3_excl / c_tot),
                "top3_pure": float(top3_pure / g_tot),
                "adapt_excl": float(adapt_excl / c_tot),
                "adapt_clean_recall": float(adapt_clean / cl_tot),
                "adapt_pure": float(adapt_pure / g_tot),
                "fallback_rate": float(fb_cnt / g_tot),
            }
            if pct == 20 and m in ("naive_undir_med", "sym_avg_med", "trace_sameid_med"):
                slot_inv_20[m] = {f"slot_{r}": float(np.mean(slot_pure[r])) for r in range(1, 6)}

    hifi_screening = {}
    for pct in [20, 40, 60, 80]:
        y_c, s_a = [], []
        a_excl, a_cl, a_pure, c_tot, cl_tot, g_tot = 0, 0, 0, 0, 0, 0
        n_clean_true = 5 - (pct // 20)
        for ident in unique_ids:
            for crank in placements_by_pct[pct]:
                cset = set(crank)
                members = [(f"R{r}_hifi" if r in cset else f"R{r}_clean", int(r in cset)) for r in range(1, 6)]
                ts = get_trusts(ident, members, "trace_sameid_med", pair_dict=hifi_id)
                g_tot += 1
                c_tot += len(cset)
                cl_tot += n_clean_true
                for (_, is_c), v in zip(members, ts):
                    y_c.append(is_c)
                    s_a.append(-v)
                order = np.argsort(ts)[::-1]
                a_idx = [i for i in order if ts[i] >= 0.5] or [order[0]]
                ac = sum(members[i][1] for i in a_idx)
                a_excl += (len(cset) - ac)
                a_cl += sum(1 - members[i][1] for i in a_idx)
                if ac == 0:
                    a_pure += 1
        hifi_screening[f"{pct}%"] = {
            "roc_auc": float(roc_auc_score(y_c, s_a)),
            "adapt_excl": float(a_excl / c_tot),
            "adapt_clean_recall": float(a_cl / cl_tot),
            "adapt_pure": float(a_pure / g_tot),
        }

    systems = [
        "blind_mean",
        "blind_median",
        "random_top3",
        "face_top3",
        "sym_avg_top3",
        "sym_avg_adapt",
        "trace_top3",
        "trace_top1",
        "trace_adapt",
        "trace_1peer_adapt",
        "trace_realprob_adapt",
        "trace_mean_adapt",
        "oracle_clean",
    ]

    rng_rand = np.random.default_rng(12345)
    rand_combos = [rng_rand.choice(5, size=3, replace=False) for _ in range(50)]

    id_rows = []
    for ident in unique_ids:
        for tgt_type in ["real", "fake"]:
            ti = tmeta[ident][tgt_type]
            sid, flabel, cat, sp = ti["sid"], ti["fake_label"], ti["cat"], ti["split"]

            for pct in [0, 20, 40, 60, 80]:
                sys_p = {s: [] for s in systems}
                sys_m = {s: [] for s in systems}
                sys_err = {s: [] for s in systems}

                for crank in placements_by_pct[pct]:
                    cset = set(crank)
                    members = [(f"R{r}_w2l" if r in cset else f"R{r}_clean", int(r in cset)) for r in range(1, 6)]
                    all_p = np.array([tr_map[(sid, m[0])][0] for m in members])
                    all_m = np.array([tr_map[(sid, m[0])][1] for m in members])

                    t_tr = get_trusts(ident, members, "trace_sameid_med")
                    t_tr_mean = get_trusts(ident, members, "trace_sameid_mean")
                    t_tr_rp = get_trusts(ident, members, "trace_realprob_med")
                    t_tr_1p = get_trusts(ident, members, "trace_1peer")
                    t_sym = get_trusts(ident, members, "sym_avg_med")
                    t_face = get_trusts(ident, members, "face_med")

                    def agg(indices, use_mean=False):
                        ps = all_p[indices]
                        ms = all_m[indices]
                        pv = float(np.mean(ps)) if use_mean else float(np.median(ps))
                        mv = float(np.mean(ms)) if use_mean else float(np.median(ms))
                        ev = float(pv < 0.5) if flabel == 1 else float(pv >= 0.5)
                        return pv, mv, ev

                    def topk(sc, k):
                        return np.argsort(sc)[::-1][:k]

                    def adapt(sc, thr=0.5):
                        order = np.argsort(sc)[::-1]
                        kept = [i for i in order if sc[i] >= thr]
                        return kept if kept else [order[0]]

                    clean_idx = [i for i, m in enumerate(members) if m[1] == 0]
                    rp_l, rm_l, re_l = [], [], []
                    for rc in rand_combos:
                        pr, mr, er = agg(rc)
                        rp_l.append(pr)
                        rm_l.append(mr)
                        re_l.append(er)

                    res_here = {
                        "blind_mean": agg(np.arange(5), use_mean=True),
                        "blind_median": agg(np.arange(5)),
                        "random_top3": (float(np.mean(rp_l)), float(np.mean(rm_l)), float(np.mean(re_l))),
                        "face_top3": agg(topk(t_face, 3)),
                        "sym_avg_top3": agg(topk(t_sym, 3)),
                        "sym_avg_adapt": agg(adapt(t_sym, 0.5)),
                        "trace_top3": agg(topk(t_tr, 3)),
                        "trace_top1": agg(topk(t_tr, 1)),
                        "trace_adapt": agg(adapt(t_tr, 0.5)),
                        "trace_1peer_adapt": agg(adapt(t_tr_1p, 0.5)),
                        "trace_realprob_adapt": agg(adapt(t_tr_rp, 0.5)),
                        "trace_mean_adapt": agg(adapt(t_tr_mean, 0.5)),
                        "oracle_clean": agg(clean_idx),
                    }
                    for s, (pv, mv, ev) in res_here.items():
                        sys_p[s].append(pv)
                        sys_m[s].append(mv)
                        sys_err[s].append(ev)

                row = {
                    "identity": ident,
                    "target_type": tgt_type,
                    "fake_label": flabel,
                    "target_category": cat,
                    "referee_split": sp,
                    "contamination_pct": pct,
                }
                for s in systems:
                    row[f"avg_p_{s}"] = float(np.mean(sys_p[s]))
                    row[f"avg_m_{s}"] = float(np.mean(sys_m[s]))
                    row[f"avg_err_{s}"] = float(np.mean(sys_err[s]))
                    row[f"worst_m_{s}"] = float(np.min(sys_m[s])) if flabel == 1 else float(np.max(sys_m[s]))
                    row[f"worst_err_{s}"] = float(np.max(sys_err[s]))
                id_rows.append(row)

    df_id = pd.DataFrame(id_rows)
    df_id.to_csv("results/v2_directed_identity_summary.csv", index=False)

    defense = {}
    paired_stats = {}
    for pct in [0, 20, 40, 60, 80]:
        sub_all = df_id[df_id["contamination_pct"] == pct]
        sub_f = sub_all[sub_all["fake_label"] == 1]
        sub_r = sub_all[sub_all["fake_label"] == 0]
        sub_b = sub_f[sub_f["target_category"] == "B"]
        sub_f_ho = sub_f[sub_f["referee_split"] == "test"]
        defense[f"{pct}%"] = {}
        y_all = sub_all["fake_label"].values
        for s in systems:
            p_all = sub_all[f"avg_p_{s}"].values
            defense[f"{pct}%"][s] = {
                "avg_fake_fnr": float(sub_f[f"avg_err_{s}"].mean()),
                "worst_fake_fnr": float(sub_f[f"worst_err_{s}"].mean()),
                "avg_rvfa_fnr": float(sub_b[f"avg_err_{s}"].mean()),
                "heldout_fake_fnr": float(sub_f_ho[f"avg_err_{s}"].mean()),
                "avg_real_fpr": float(sub_r[f"avg_err_{s}"].mean()),
                "avg_fake_margin": float(sub_f[f"avg_m_{s}"].mean()),
                "worst_fake_margin": float(sub_f[f"worst_m_{s}"].mean()),
                "roc_auc": float(roc_auc_score(y_all, p_all)),
            }

        paired_stats[f"{pct}%"] = {
            "trace_adapt_vs_blind_median_fnr": paired_tests(sub_f["avg_err_trace_adapt"], sub_f["avg_err_blind_median"]),
            "trace_adapt_vs_blind_median_margin": paired_tests(sub_f["avg_m_trace_adapt"], sub_f["avg_m_blind_median"]),
            "trace_top1_vs_blind_median_fnr": paired_tests(sub_f["avg_err_trace_top1"], sub_f["avg_err_blind_median"]),
            "trace_top1_vs_blind_median_margin": paired_tests(sub_f["avg_m_trace_top1"], sub_f["avg_m_blind_median"]),
            "trace_adapt_vs_oracle_margin": paired_tests(sub_f["avg_m_trace_adapt"], sub_f["avg_m_oracle_clean"]),
        }

    return {
        "clean_0pct_recall": clean_0pct_recall,
        "screening": screening,
        "slot_invariance_20pct": slot_inv_20,
        "hifi_screening": hifi_screening,
        "defense": defense,
        "paired_stats": paired_stats,
    }


def main():
    single = compute_single_ref_audit()
    asym = compute_asymmetry_and_controls()
    sd = compute_screening_and_defense()
    report = {
        "single_ref_audit": single,
        "asymmetry_and_controls": asym,
        **sd,
    }
    out_path = Path("results/v2_paper_verified_results.json")
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")

    s = single["all_fake"]
    sr = single["all_real"]
    sb = single["rvfa_B"]
    print("\n=== V2 VERIFIED SINGLE-REF AUDIT (100% SPEAKER-MATCHED) ===")
    print(f"All Fakes (100): Clean={s['clean']['err']*100:.1f}%, VSham={s['video_sham']['err']*100:.1f}%, W2L={s['wav2lip']['err']*100:.1f}% (flips={s['contrasts']['vsham_to_w2l']['flips']}, dM={s['contrasts']['vsham_to_w2l']['margin']['mean_diff']:.3f}, p={s['contrasts']['vsham_to_w2l']['margin']['wilcoxon_p']:.2e})")
    print(f"RVFA (33):       Clean={sb['clean']['err']*100:.1f}%, VSham={sb['video_sham']['err']*100:.1f}%, W2L={sb['wav2lip']['err']*100:.1f}% (flips={sb['contrasts']['vsham_to_w2l']['flips']}, dM={sb['contrasts']['vsham_to_w2l']['margin']['mean_diff']:.3f})")
    print(f"Held-out Fakes ({single['heldout_fake']['n']}): Clean={single['heldout_fake']['clean']['err']*100:.1f}%, W2L={single['heldout_fake']['wav2lip']['err']*100:.1f}% (flips={single['heldout_fake']['contrasts']['vsham_to_w2l']['flips']})")
    print(f"Held-out RVFA ({single['heldout_rvfa']['n']}):  Clean={single['heldout_rvfa']['clean']['err']*100:.1f}%, W2L={single['heldout_rvfa']['wav2lip']['err']*100:.1f}% (flips={single['heldout_rvfa']['contrasts']['vsham_to_w2l']['flips']})")
    print(f"All Reals (100): Clean={sr['clean']['err']*100:.1f}%, VSham={sr['video_sham']['err']*100:.1f}%, W2L={sr['wav2lip']['err']*100:.1f}% (flips={sr['contrasts']['vsham_to_w2l']['flips']})")
    print(f"Audio Fakes:     ASham={s['audio_sham']['err']*100:.1f}%, HiFi={s['hifigan']['err']*100:.1f}% (flips={s['contrasts']['asham_to_hifi']['flips']}, dM={s['contrasts']['asham_to_hifi']['margin']['mean_diff']:.3f}, p={s['contrasts']['asham_to_hifi']['margin']['wilcoxon_p']:.2e})")
    print(f"Global ROC-AUC:  Clean={single['global_200']['clean']['roc_auc']:.4f}, VSham={single['global_200']['video_sham']['roc_auc']:.4f}, W2L={single['global_200']['wav2lip']['roc_auc']:.4f}")
    print("\n=== V2 SHAM SCREENING CONTROL & HIFI-GAN OOD ===")
    print("Sham control:", asym["sham_control"])
    print("HiFi screening:", {k: round(v["roc_auc"], 4) for k, v in sd["hifi_screening"].items()})
    print("\n=== V2 SCREENING AUC (20/40/60/80%) ===")
    for m in ["face_med", "speaker_med", "multimodal_med", "naive_undir_med", "sym_avg_med", "trace_1peer", "trace_sameid_med", "trace_realprob_med"]:
        aucs = "/".join(f"{sd['screening'][p][m]['roc_auc']:.4f}" for p in ["20%", "40%", "60%", "80%"])
        print(f"  {m:20s}: {aucs}")
    print("\n=== V2 DEFENSE FNR / FPR (0/20/40/60/80%) ===")
    for sys_name in ["blind_mean", "blind_median", "face_top3", "sym_avg_adapt", "trace_top3", "trace_top1", "trace_adapt", "trace_1peer_adapt", "oracle_clean"]:
        fnrs = "/".join(f"{sd['defense'][p][sys_name]['avg_fake_fnr']*100:.1f}" for p in ["0%", "20%", "40%", "60%", "80%"])
        fprs = "/".join(f"{sd['defense'][p][sys_name]['avg_real_fpr']*100:.1f}" for p in ["0%", "20%", "40%", "60%", "80%"])
        print(f"  {sys_name:18s}: FNR=[{fnrs}]  FPR=[{fprs}]")


if __name__ == "__main__":
    main()
