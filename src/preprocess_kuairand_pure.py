# -*- coding: utf-8 -*-
"""
Preprocess KuaiRand-Pure into the CSRec / CADSRec input format (v2).

Design (strict temporal split + real random-intervention main task)
-------------------------------------------------------------------
KuaiRand-Pure records real *randomized* exposures.  This gives us a genuine
intervention arm for causal sequential recommendation:

    observation  (obs) : standard / organic feed (is_rand=0), tab=1, POSITIVE only
    intervention (rec) : randomly exposed video       (is_rand=1), tab=1
    decision     (dec) : is_click on that exposure    (is_rand=1)

The observational sequence must encode *positive feedback* (the videos the user
actually engaged with), NOT the full exposure stream.  Otherwise "seen but not
clicked" videos would be treated as preferences.  Main label = is_click;
long_view is kept as a robustness variant (--obs_label / the long_view column).

Global calendar split (NOT per-user percentile):
    obs (Frozen)   : standard 20220408 -- 20220421
    obs (Rolling)  : standard positive feedback STRICTLY BEFORE each target t
    train          : random   20220422 -- 20220502
    valid          : random   20220503 -- 20220505
    test           : random   20220506 -- 20220508

Item space (cold-start avoidance):
    The backbone is pretrained ONLY on the early-standard *positive* obs.  A
    random exposure whose item was never positively engaged in the pretraining
    obs is "cold" for the frozen backbone.

      --item_space early      : vocab = I_random  ∩ clicked(I_early)       (Frozen)
      --item_space early_late : vocab = I_random  ∩ clicked(I_early ∪ I_late)

Outputs (all under output_dir):
    meta.json           : mappings + statistics
    obs_frozen.txt      : per-user CLICK-ONLY early-standard sequence
                          (for run_rec.py pretraining and the Frozen stage-2 version)
    standard_clicks.csv : event-level positive feedback, columns
                          user_id,item_id,timestamp
                          (for the Rolling loader to truncate to timestamp < t)
    random_events.csv   : event-level random exposure, columns
                          user_id,item_id,timestamp,date,is_click,long_view,split,session_id
                          (split assigned by date; session_id computed on the FULL
                           per-user timeline so sessions crossing split boundaries
                           are NOT truncated)

The per-split rec/dec/session files from v1 are dropped: a single per-user
"rolling" sequence is inherently leaky, and per-split session boundaries
truncate sessions that cross a split.  The event-level files above are the
single source of truth for stage-2 (both Frozen and Rolling).
"""

import os
import csv
import json
import argparse
from collections import defaultdict

# ----------------------------------------------------------------------------
# Date boundaries (YYYYMMDD).  Fixed by the KuaiRand-Pure files.
# ----------------------------------------------------------------------------
DATE_OBS_EARLY_START = 20220408
DATE_OBS_EARLY_END   = 20220421

DATE_TRAIN_START = 20220422
DATE_TRAIN_END   = 20220502
DATE_VALID_START = 20220503
DATE_VALID_END   = 20220505
DATE_TEST_START  = 20220506
DATE_TEST_END    = 20220508

# ----------------------------------------------------------------------------
# CSV column names (from the header of every KuaiRand-Pure log csv)
# ----------------------------------------------------------------------------
COL_USER     = "user_id"
COL_VIDEO    = "video_id"
COL_DATE     = "date"
COL_TIME     = "time_ms"
COL_CLICK    = "is_click"
COL_LONGVIEW = "long_view"
COL_IS_RAND  = "is_rand"
COL_TAB      = "tab"


def parse_args():
    p = argparse.ArgumentParser(description="Preprocess KuaiRand-Pure for CSRec/CADSRec")
    p.add_argument("--random_log", type=str,
                   default="data/KuaiRand/KuaiRand-Pure/data/log_random_4_22_to_5_08_pure.csv")
    p.add_argument("--standard_early_log", type=str,
                   default="data/KuaiRand/KuaiRand-Pure/data/log_standard_4_08_to_4_21_pure.csv")
    p.add_argument("--standard_late_log", type=str,
                   default="data/KuaiRand/KuaiRand-Pure/data/log_standard_4_22_to_5_08_pure.csv")
    p.add_argument("--output_dir", type=str,
                   default="src/data/KuaiRand-Pure")
    p.add_argument("--item_space", type=str, default="early",
                   choices=["early", "early_late"],
                   help="vocab = random ∩ clicked(early)  or  random ∩ clicked(early∪late)")
    p.add_argument("--obs_label", type=str, default="click",
                   choices=["click", "longview"],
                   help="positive-feedback label for the observational sequence")
    p.add_argument("--tab", type=int, default=1, help="only keep this feed tab (1 = recommend feed)")
    p.add_argument("--min_obs_len", type=int, default=5,
                   help="min POSITIVE (click) organic items per user")
    p.add_argument("--min_interv_len", type=int, default=5,
                   help="min random exposures per user")
    p.add_argument("--session_gap_hours", type=int, default=24,
                   help="session boundary gap in hours")
    return p.parse_args()


def _iter_rows(filepath, tab):
    """Yield (video_id, user_id, date, time_ms, is_click, long_view) for tab-matched rows."""
    with open(filepath, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if int(row[COL_TAB]) != tab:
                continue
            yield (
                int(row[COL_VIDEO]),
                int(row[COL_USER]),
                int(row[COL_DATE]),
                int(row[COL_TIME]),
                int(row[COL_CLICK]),
                int(row[COL_LONGVIEW]),
            )


def _is_positive(is_click, long_view, obs_label):
    return (is_click == 1) if obs_label == "click" else (long_view == 1)


def collect_item_sets(args):
    """First pass: collect the (positive) item universe from each arm + basic counts."""
    random_items = set()
    clicked_early = set()
    clicked_late = set()
    stats = {
        "random_total": 0, "random_click": 0,
        "early_positive_total": 0, "late_positive_total": 0,
        "early_exposure_total": 0, "late_exposure_total": 0,
    }

    print("[1/4] collecting item sets ...")
    for vid, _u, _d, _t, clk, _l in _iter_rows(args.random_log, args.tab):
        random_items.add(vid)
        stats["random_total"] += 1
        stats["random_click"] += clk

    for vid, _u, _d, _t, clk, lv in _iter_rows(args.standard_early_log, args.tab):
        stats["early_exposure_total"] += 1
        if _is_positive(clk, lv, args.obs_label):
            clicked_early.add(vid)
            stats["early_positive_total"] += 1

    for vid, _u, _d, _t, clk, lv in _iter_rows(args.standard_late_log, args.tab):
        stats["late_exposure_total"] += 1
        if _is_positive(clk, lv, args.obs_label):
            clicked_late.add(vid)
            stats["late_positive_total"] += 1

    stats["random_items"] = len(random_items)
    stats["clicked_early_items"] = len(clicked_early)
    stats["clicked_late_items"] = len(clicked_late)
    stats["clicked_early_union_late_items"] = len(clicked_early | clicked_late)

    return random_items, clicked_early, clicked_late, stats


def build_vocab(random_items, clicked_early, clicked_late, item_space):
    """vocab = random ∩ positive-standard, where positive-standard is early or early∪late."""
    standard = clicked_early if item_space == "early" else (clicked_early | clicked_late)
    vocab = random_items & standard
    item2idx = {vid: i + 1 for i, vid in enumerate(sorted(vocab))}
    dropped = len(random_items) - len(vocab)
    return vocab, item2idx, dropped


def collect_user_data(args, vocab):
    """Second pass: build per-user time-ordered data, filtered to vocab.

    obs_pos:        user -> [(time_ms, vid)]  positive early-standard
    late_pos:       user -> [(time_ms, vid)]  positive late-standard
    random_events:  user -> [(date, time_ms, vid, click, longview)]  all random exposures
    """
    obs_pos = defaultdict(list)
    late_pos = defaultdict(list)
    random_events = defaultdict(list)

    print("[2/4] building per-user sequences ...")
    for vid, user, _d, time_ms, clk, lv in _iter_rows(args.standard_early_log, args.tab):
        if vid in vocab and _is_positive(clk, lv, args.obs_label):
            obs_pos[user].append((time_ms, vid))

    for vid, user, _d, time_ms, clk, lv in _iter_rows(args.standard_late_log, args.tab):
        if vid in vocab and _is_positive(clk, lv, args.obs_label):
            late_pos[user].append((time_ms, vid))

    for vid, user, date, time_ms, clk, lv in _iter_rows(args.random_log, args.tab):
        if vid in vocab:
            random_events[user].append((date, time_ms, vid, clk, lv))

    return obs_pos, late_pos, random_events


def compute_session_ids(times, gap_ms):
    """Return session id (0,1,2,...) per event, boundaries at > gap_ms gaps."""
    ids = []
    sid = 0
    for i, t in enumerate(times):
        if i > 0 and t - times[i - 1] > gap_ms:
            sid += 1
        ids.append(sid)
    return ids


def split_of(date):
    if DATE_TRAIN_START <= date <= DATE_TRAIN_END:
        return "train"
    if DATE_VALID_START <= date <= DATE_VALID_END:
        return "valid"
    if DATE_TEST_START <= date <= DATE_TEST_END:
        return "test"
    return None


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # --- item universe & vocab -------------------------------------------------
    random_items, clicked_early, clicked_late, stats = collect_item_sets(args)
    vocab, item2idx, dropped = build_vocab(random_items, clicked_early, clicked_late, args.item_space)
    print(f"  vocab size: {len(vocab)}  (dropped {dropped} cold random items)")

    # --- per-user sequences ----------------------------------------------------
    obs_pos, late_pos, random_events = collect_user_data(args, vocab)

    # --- user filtering (positive obs length + random exposure count) ----------
    keep_users = set(
        u for u in random_events
        if len(obs_pos.get(u, [])) >= args.min_obs_len
        and len(random_events[u]) >= args.min_interv_len
    )
    user2idx = {u: i for i, u in enumerate(sorted(keep_users))}
    num_users = len(user2idx)
    print(f"  users kept: {num_users}  (min_obs_len={args.min_obs_len}, "
          f"min_interv_len={args.min_interv_len})")

    # --- obs_frozen.txt (per-user click-only early-standard, time-ordered) -----
    print("[3/4] writing obs_frozen.txt ...")
    with open(os.path.join(args.output_dir, "obs_frozen.txt"), "w", encoding="utf-8") as f:
        for u in sorted(keep_users):
            seq = [item2idx[v] for _t, v in sorted(obs_pos.get(u, []))]
            f.write(str(user2idx[u]) + "," + ",".join(str(x) for x in seq) + "\n")

    # --- standard_clicks.csv (event-level positive feedback, early + late) -----
    print("      writing standard_clicks.csv ...")
    std_path = os.path.join(args.output_dir, "standard_clicks.csv")
    with open(std_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["user_id", "item_id", "timestamp"])
        for u in sorted(keep_users):
            mid = user2idx[u]
            events = sorted(obs_pos.get(u, []) + late_pos.get(u, []))  # (time_ms, vid)
            for time_ms, vid in events:
                w.writerow([mid, item2idx[vid], time_ms])

    # --- random_events.csv (event-level, global session_id + split) ------------
    print("      writing random_events.csv ...")
    rnd_path = os.path.join(args.output_dir, "random_events.csv")
    split_counts = {s: {"events": 0, "click": 0, "sessions": set()} for s in ["train", "valid", "test"]}
    with open(rnd_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["user_id", "item_id", "timestamp", "date", "is_click", "long_view", "split", "session_id"])
        for u in sorted(keep_users):
            mid = user2idx[u]
            evs = sorted(random_events[u], key=lambda e: e[1])  # sort by time_ms
            times = [e[1] for e in evs]
            sids = compute_session_ids(times, args.session_gap_hours * 3600 * 1000)
            for (date, time_ms, vid, clk, lv), sid in zip(evs, sids):
                sp = split_of(date)
                assert sp is not None, (u, date)
                w.writerow([mid, item2idx[vid], time_ms, date, clk, lv, sp, sid])
                split_counts[sp]["events"] += 1
                split_counts[sp]["click"] += clk
                split_counts[sp]["sessions"].add((mid, sid))

    # --- meta -------------------------------------------------------------------
    print("[4/4] writing meta.json ...")
    split_stats = {}
    for s in ["train", "valid", "test"]:
        n = split_counts[s]["events"]
        split_stats[s] = {
            "num_events": n,
            "click_rate": round(split_counts[s]["click"] / n, 6) if n else 0.0,
            "num_sessions": len(split_counts[s]["sessions"]),
            "num_users": len(set(mid for mid, _sid in split_counts[s]["sessions"])),
        }

    meta = {
        "item_space": args.item_space,
        "obs_label": args.obs_label,
        "vocab_size": len(vocab),
        "dropped_cold_items": dropped,
        "num_users": num_users,
        "min_obs_len": args.min_obs_len,
        "min_interv_len": args.min_interv_len,
        "session_gap_hours": args.session_gap_hours,
        "tab": args.tab,
        "item_universe": {
            "random_items": stats["random_items"],
            "clicked_early_items": stats["clicked_early_items"],
            "clicked_late_items": stats["clicked_late_items"],
            "clicked_early_union_late_items": stats["clicked_early_union_late_items"],
        },
        "random_arm": {
            "total": stats["random_total"],
            "click": stats["random_click"],
            "click_rate": round(stats["random_click"] / stats["random_total"], 6),
        },
        "standard_arm": {
            "early_exposure_total": stats["early_exposure_total"],
            "early_positive_total": stats["early_positive_total"],
            "late_exposure_total": stats["late_exposure_total"],
            "late_positive_total": stats["late_positive_total"],
        },
        "date_boundaries": {
            "obs_early": [DATE_OBS_EARLY_START, DATE_OBS_EARLY_END],
            "train": [DATE_TRAIN_START, DATE_TRAIN_END],
            "valid": [DATE_VALID_START, DATE_VALID_END],
            "test": [DATE_TEST_START, DATE_TEST_END],
        },
        "splits": split_stats,
        "files": {
            "obs_frozen": "obs_frozen.txt",
            "standard_clicks": "standard_clicks.csv",
            "random_events": "random_events.csv",
        },
        "item2idx": {str(k): v for k, v in item2idx.items()},
        "user2idx": {str(k): v for k, v in user2idx.items()},
    }
    with open(os.path.join(args.output_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    # --- summary -----------------------------------------------------------------
    print("\n================ KuaiRand-Pure preprocessing summary (v2) ================")
    print(f"  obs_label          : {args.obs_label}")
    print(f"  item_space         : {args.item_space}")
    print(f"  vocab size         : {len(vocab)}")
    print(f"  dropped cold items : {dropped}")
    print(f"  users kept         : {num_users}")
    print(f"  random arm         : {stats['random_total']} exposures, "
          f"click_rate={meta['random_arm']['click_rate']:.4f}")
    print(f"  standard early     : {stats['early_positive_total']} positive / "
          f"{stats['early_exposure_total']} exposures")
    print(f"  standard late      : {stats['late_positive_total']} positive / "
          f"{stats['late_exposure_total']} exposures")
    for s in ["train", "valid", "test"]:
        ss = split_stats[s]
        print(f"  {s:<5}             : {ss['num_events']} events, {ss['num_users']} users, "
              f"{ss['num_sessions']} sessions, click_rate={ss['click_rate']:.4f}")
    print("  output_dir         :", os.path.abspath(args.output_dir))
    print("==========================================================================")


if __name__ == "__main__":
    main()
