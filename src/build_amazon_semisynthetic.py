#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build a large, auditable semi-synthetic CSRec dataset from Amazon reviews.

The observational history is real (verified Amazon reviews with rating >= 4).
Recommendation exposures, binary decisions, propensities, and potential outcomes
are generated from a frozen implicit-feedback SVD environment.  No future Amazon
interaction is used to define a synthetic decision label.

Primary outputs
---------------
  observations/amazon_electronics_semisyn_obs.txt
  interventions/amazon_electronics_semisyn_rec.txt
  interventions/amazon_electronics_semisyn_dec.txt
  events.csv.gz                 event-level train/valid/test data (preferred)
  meta.json                    statistics and provenance
  generation_config.json       complete locked generation protocol
  user_mapping.json / item_mapping.json

The three text files retain compatibility with the legacy CSRec format.  They
contain the full intervention trajectory and therefore must NOT be used with a
loader that trains on the full trajectory before evaluating its tail.  Use the
event-level split for leakage-free experiments.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD


DATASET_NAME = "amazon_electronics_semisyn"
SCHEMA_VERSION = 1


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build Amazon Electronics semi-synthetic CSRec data")
    parser.add_argument(
        "--input", default="data/amazon/Electronics_5.json.gz",
        help="Amazon review JSONL.GZ file")
    parser.add_argument(
        "--output", default="src/data/Amazon-Electronics-SemiSyn",
        help="Output dataset directory")
    parser.add_argument("--target_users", type=int, default=20000)
    parser.add_argument("--target_items", type=int, default=10000)
    parser.add_argument("--candidate_item_multiplier", type=int, default=2)
    parser.add_argument("--min_user_interactions", type=int, default=20)
    parser.add_argument("--min_item_interactions", type=int, default=10)
    parser.add_argument("--positive_rating", type=float, default=4.0)
    parser.add_argument("--verified_only", action=argparse.BooleanOptionalAction,
                        default=True)
    parser.add_argument("--obs_fraction", type=float, default=0.60)
    parser.add_argument("--latent_dim", type=int, default=32)
    parser.add_argument("--events_per_user", type=int, default=80)
    parser.add_argument("--preference_topk", type=int, default=500)
    parser.add_argument("--policy_temperature", type=float, default=0.8)
    parser.add_argument("--policy_score_clip", type=float, default=5.0)
    parser.add_argument("--response_score_clip", type=float, default=3.0)
    parser.add_argument("--preference_weight", type=float, default=0.60)
    parser.add_argument("--popularity_weight", type=float, default=0.25)
    parser.add_argument("--uniform_weight", type=float, default=0.15)
    parser.add_argument("--popularity_power", type=float, default=0.75)
    parser.add_argument("--target_positive_rate", type=float, default=0.25)
    parser.add_argument("--theta_score", type=float, default=1.20)
    parser.add_argument("--theta_history", type=float, default=0.50)
    parser.add_argument("--theta_previous_decision", type=float, default=0.30)
    parser.add_argument("--theta_novelty", type=float, default=0.20)
    parser.add_argument("--theta_fatigue", type=float, default=-0.30)
    parser.add_argument("--user_effect_std", type=float, default=0.20)
    parser.add_argument("--fatigue_window", type=int, default=5)
    parser.add_argument("--pilot_users", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--progress_every", type=int, default=500000)
    parser.add_argument("--force", action="store_true",
                        help="Replace an existing output directory")
    return parser.parse_args()


def validate_args(args):
    if args.target_users <= 0 or args.target_items <= 1:
        raise ValueError("target_users must be >0 and target_items must be >1")
    if args.min_user_interactions < 10:
        raise ValueError("min_user_interactions must be >=10")
    if not 0.0 < args.obs_fraction < 1.0:
        raise ValueError("obs_fraction must be in (0,1)")
    if args.events_per_user < 10:
        raise ValueError("events_per_user must be >=10")
    if args.policy_temperature <= 0:
        raise ValueError("policy_temperature must be >0")
    if args.policy_score_clip <= 0 or args.response_score_clip <= 0:
        raise ValueError("score clipping thresholds must be >0")
    weights = (args.preference_weight, args.popularity_weight,
               args.uniform_weight)
    if any(w < 0 for w in weights) or not math.isclose(sum(weights), 1.0,
                                                        abs_tol=1e-9):
        raise ValueError("policy weights must be non-negative and sum to 1")
    if not 0.0 < args.target_positive_rate < 1.0:
        raise ValueError("target_positive_rate must be in (0,1)")


def stable_rank(value: str, seed: int) -> bytes:
    return hashlib.sha256(f"{seed}:{value}".encode("utf-8")).digest()


def sha256_file(path: Path, chunk_size=8 * 1024 * 1024):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def iter_reviews(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            try:
                row = json.loads(line)
                yield {
                    "user": row["reviewerID"],
                    "item": row["asin"],
                    "timestamp": int(row.get("unixReviewTime", 0)),
                    "rating": float(row.get("overall", 0.0)),
                    "verified": bool(row.get("verified", False)),
                }
            except (ValueError, TypeError, KeyError, json.JSONDecodeError):
                continue


def eligible_positive(row, args):
    return (row["rating"] >= args.positive_rating and
            (row["verified"] or not args.verified_only) and
            row["timestamp"] > 0)


def print_progress(label, count, started):
    elapsed = max(time.time() - started, 1e-9)
    print(f"[{label}] {count:,} rows ({count / elapsed:,.0f} rows/s)",
          flush=True)


def select_real_histories(input_path: Path, args):
    """Three streaming passes followed by an in-memory final k-core cleanup."""
    print("Pass 1/3: counting verified positive items", flush=True)
    item_counts = Counter()
    n_raw = n_positive = 0
    started = time.time()
    for row in iter_reviews(input_path):
        n_raw += 1
        if eligible_positive(row, args):
            item_counts[row["item"]] += 1
            n_positive += 1
        if n_raw % args.progress_every == 0:
            print_progress("pass1", n_raw, started)

    preliminary_n = min(len(item_counts),
                        args.target_items * args.candidate_item_multiplier)
    preliminary_items = {
        item for item, count in item_counts.most_common(preliminary_n)
        if count >= args.min_item_interactions
    }
    del item_counts
    if len(preliminary_items) < 2:
        raise RuntimeError("Too few candidate items after pass 1")

    print("Pass 2/3: counting users inside the candidate catalog", flush=True)
    user_counts = Counter()
    n_raw2 = 0
    started = time.time()
    for row in iter_reviews(input_path):
        n_raw2 += 1
        if eligible_positive(row, args) and row["item"] in preliminary_items:
            user_counts[row["user"]] += 1
        if n_raw2 % args.progress_every == 0:
            print_progress("pass2", n_raw2, started)

    eligible_users = [
        user for user, count in user_counts.items()
        if count >= args.min_user_interactions
    ]
    eligible_users.sort(key=lambda u: stable_rank(u, args.seed))
    # Keep a reserve because deduplication and the final item cut remove events.
    selected_users = set(eligible_users[:max(args.target_users * 2,
                                             args.target_users)])
    del user_counts, eligible_users
    if not selected_users:
        raise RuntimeError("No users satisfy min_user_interactions")

    print("Pass 3/3: collecting selected chronological histories", flush=True)
    histories = defaultdict(list)
    n_raw3 = 0
    started = time.time()
    for row in iter_reviews(input_path):
        n_raw3 += 1
        if (row["user"] in selected_users and
                row["item"] in preliminary_items and
                eligible_positive(row, args)):
            histories[row["user"]].append(
                (row["timestamp"], row["item"], row["rating"]))
        if n_raw3 % args.progress_every == 0:
            print_progress("pass3", n_raw3, started)

    # Deduplicate user-item pairs by their earliest positive interaction.
    deduped = {}
    for user, events in histories.items():
        earliest = {}
        for ts, item, rating in events:
            old = earliest.get(item)
            if old is None or (ts, item) < (old[0], item):
                earliest[item] = (ts, rating)
        seq = sorted((ts, item, rating)
                     for item, (ts, rating) in earliest.items())
        if len(seq) >= args.min_user_interactions:
            deduped[user] = seq
    histories = deduped

    # Final catalog is based only on selected real interactions.
    final_item_counts = Counter(
        item for seq in histories.values() for _ts, item, _rating in seq)
    final_items = {
        item for item, count in final_item_counts.most_common(args.target_items)
        if count >= args.min_item_interactions
    }
    filtered = {}
    for user, seq in histories.items():
        seq2 = [event for event in seq if event[1] in final_items]
        if len(seq2) >= args.min_user_interactions:
            filtered[user] = seq2

    users = sorted(filtered, key=lambda u: stable_rank(u, args.seed))
    users = users[:args.target_users]
    histories = {u: filtered[u] for u in users}

    # Drop items no longer represented after the final user sample.
    represented = Counter(
        item for seq in histories.values() for _ts, item, _rating in seq)
    final_items = [item for item, count in represented.most_common()
                   if count >= args.min_item_interactions]
    final_item_set = set(final_items)
    histories = {
        u: [event for event in seq if event[1] in final_item_set]
        for u, seq in histories.items()
    }
    histories = {u: seq for u, seq in histories.items()
                 if len(seq) >= args.min_user_interactions}
    users = sorted(histories, key=lambda u: stable_rank(u, args.seed))

    if len(users) < max(100, args.target_users // 4):
        raise RuntimeError(
            f"Only {len(users)} users survived; loosen filters or reduce targets")
    print(f"Selected {len(users):,} users and {len(final_items):,} items; "
          f"raw={n_raw:,}, positive={n_positive:,}", flush=True)
    return histories, users, final_items, {"raw": n_raw,
                                           "eligible_positive": n_positive}


def build_observational_prefixes(histories, users, item_to_id, obs_fraction):
    obs = []
    obs_timestamps = []
    ratings = []
    for user in users:
        seq = histories[user]
        cutoff = max(10, int(math.floor(len(seq) * obs_fraction)))
        cutoff = min(cutoff, len(seq))
        prefix = seq[:cutoff]
        obs.append([item_to_id[item] for _ts, item, _rating in prefix])
        obs_timestamps.append([ts for ts, _item, _rating in prefix])
        ratings.append([rating for _ts, _item, rating in prefix])
    return obs, obs_timestamps, ratings


def finalize_catalog_from_observational_prefixes(histories, users, items, args):
    """Ensure every retained item is actually observed by the Stage-1 backbone.

    The simulator and intervention policy must not introduce catalog items that
    only occur in the unused real-data suffix.  Two deterministic cleanup rounds
    are enough because each round can only remove items/users.
    """
    retained_items = list(items)
    retained_users = list(users)
    retained_histories = dict(histories)
    previous_signature = None
    for _ in range(100):
        obs_counts = Counter()
        for user in retained_users:
            seq = retained_histories[user]
            cutoff = max(10, int(math.floor(len(seq) * args.obs_fraction)))
            cutoff = min(cutoff, len(seq))
            obs_counts.update(item for _ts, item, _rating in seq[:cutoff])
        retained_items = [
            item for item, count in obs_counts.most_common(args.target_items)
            if count >= args.min_item_interactions
        ]
        item_set = set(retained_items)
        cleaned = {}
        for user in retained_users:
            seq = [event for event in retained_histories[user]
                   if event[1] in item_set]
            if len(seq) < args.min_user_interactions:
                continue
            cutoff = max(10, int(math.floor(len(seq) * args.obs_fraction)))
            if cutoff >= 10:
                cleaned[user] = seq
        retained_users = [u for u in retained_users if u in cleaned]
        retained_histories = cleaned
        # Ordering may change when equal-frequency items swap positions; only
        # membership affects the cleanup fixed point.
        signature = (frozenset(retained_items), frozenset(retained_users))
        if signature == previous_signature:
            break
        previous_signature = signature
    else:
        raise RuntimeError("Observational-prefix catalog cleanup did not converge")
    if not retained_items or not retained_users:
        raise RuntimeError("Observational-prefix catalog cleanup removed all data")
    print(f"Stage-1-safe catalog: {len(retained_users):,} users, "
          f"{len(retained_items):,} items", flush=True)
    return retained_histories, retained_users, retained_items


def fit_frozen_environment(obs, ratings, num_items, latent_dim, seed):
    rows, cols, values = [], [], []
    popularity = np.zeros(num_items, dtype=np.float64)
    for user_id, (items, user_ratings) in enumerate(zip(obs, ratings)):
        for item_id, rating in zip(items, user_ratings):
            rows.append(user_id)
            cols.append(item_id - 1)
            values.append(1.0 + max(0.0, rating - 4.0) * 0.25)
            popularity[item_id - 1] += 1.0
    matrix = sparse.csr_matrix(
        (np.asarray(values, dtype=np.float32), (rows, cols)),
        shape=(len(obs), num_items), dtype=np.float32)
    rank = min(latent_dim, max(2, min(matrix.shape) - 1))
    print(f"Fitting frozen TruncatedSVD environment: {matrix.shape}, rank={rank}",
          flush=True)
    svd = TruncatedSVD(n_components=rank, algorithm="randomized",
                       n_iter=7, random_state=seed)
    user_factors = svd.fit_transform(matrix).astype(np.float32)
    item_factors = svd.components_.T.astype(np.float32)
    explained = float(svd.explained_variance_ratio_.sum())
    return user_factors, item_factors, popularity, explained


def sigmoid(value):
    value = np.clip(value, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-value))


def softmax(values):
    values = values - np.max(values)
    exp = np.exp(np.clip(values, -30.0, 30.0))
    return exp / exp.sum()


def per_user_rng(seed, user_id):
    digest = hashlib.sha256(f"events:{seed}:{user_id}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def prepare_user_policy(user_id, obs_items, user_factor, item_factors,
                        popularity, args):
    rng = per_user_rng(args.seed, user_id)
    n_items = item_factors.shape[0]
    observed_idx = np.asarray(sorted({x - 1 for x in obs_items}), dtype=np.int64)
    allowed = np.ones(n_items, dtype=bool)
    allowed[observed_idx] = False
    candidates = np.flatnonzero(allowed)
    if len(candidates) < 2:
        raise RuntimeError(f"User {user_id} has fewer than two candidates")

    raw_scores = item_factors @ user_factor
    candidate_scores = raw_scores[candidates]
    mean = float(candidate_scores.mean())
    std = max(float(candidate_scores.std()), 1e-6)
    z_scores_raw = (raw_scores - mean) / std
    # Sparse SVD can assign very large standardized scores to a small number of
    # candidates.  Clipping prevents a nearly deterministic behavior policy and
    # a saturated response simulator while preserving the rank ordering.
    z_scores_policy = np.clip(
        z_scores_raw, -args.policy_score_clip, args.policy_score_clip)

    k = min(args.preference_topk, len(candidates))
    top_local = np.argpartition(candidate_scores, -k)[-k:]
    pref_items = candidates[top_local]
    pref_probs = softmax(
        z_scores_policy[pref_items] / args.policy_temperature)
    pref_lookup = {int(item): float(prob)
                   for item, prob in zip(pref_items, pref_probs)}

    pop = np.power(popularity, args.popularity_power)
    pop[~allowed] = 0.0
    if pop.sum() <= 0:
        pop[allowed] = 1.0
    pop /= pop.sum()

    history_vectors = item_factors[observed_idx]
    history_center = history_vectors.mean(axis=0)
    history_norm = float(np.linalg.norm(history_center))
    item_norms = np.linalg.norm(item_factors, axis=1)
    return {
        "rng": rng,
        "candidates": candidates,
        "z_scores_raw": z_scores_raw,
        "pref_items": pref_items,
        "pref_probs": pref_probs,
        "pref_lookup": pref_lookup,
        "pop_probs": pop,
        "history_center": history_center,
        "history_norm": history_norm,
        "item_norms": item_norms,
    }


def sample_recommendation(policy, args):
    rng = policy["rng"]
    component = int(rng.choice(3, p=[args.preference_weight,
                                     args.popularity_weight,
                                     args.uniform_weight]))
    if component == 0:
        item = int(rng.choice(policy["pref_items"], p=policy["pref_probs"]))
        component_name = "preference"
    elif component == 1:
        item = int(rng.choice(len(policy["pop_probs"]),
                              p=policy["pop_probs"]))
        component_name = "popularity"
    else:
        item = int(rng.choice(policy["candidates"]))
        component_name = "uniform"

    propensity = (
        args.preference_weight * policy["pref_lookup"].get(item, 0.0) +
        args.popularity_weight * float(policy["pop_probs"][item]) +
        args.uniform_weight / len(policy["candidates"])
    )
    return item, component_name, propensity


def user_base_features(user_id, obs_items, user_factor, item_factors,
                       popularity, args):
    """Generate exposure-dependent features without using future interactions."""
    policy = prepare_user_policy(user_id, obs_items, user_factor, item_factors,
                                 popularity, args)
    rng = policy["rng"]
    user_effect = float(rng.normal(0.0, args.user_effect_std))
    previous_recs = []
    rec_counts = Counter()
    rows = []
    eps = 1e-8
    for event_idx in range(args.events_per_user):
        item_idx, component, propensity = sample_recommendation(policy, args)
        item_vec = item_factors[item_idx]
        denom = policy["history_norm"] * float(policy["item_norms"][item_idx])
        history_cos = (float(np.dot(policy["history_center"], item_vec)) /
                       max(denom, eps))
        history_match = (np.clip(history_cos, -1.0, 1.0) + 1.0) / 2.0
        novelty = 1.0 / (1.0 + rec_counts[item_idx])

        recent = previous_recs[-args.fatigue_window:]
        if recent:
            cur_norm = max(float(policy["item_norms"][item_idx]), eps)
            sims = []
            for old_idx in recent:
                denom2 = cur_norm * max(float(policy["item_norms"][old_idx]), eps)
                cosine = float(np.dot(item_vec, item_factors[old_idx])) / denom2
                sims.append((np.clip(cosine, -1.0, 1.0) + 1.0) / 2.0)
            fatigue = float(np.mean(sims))
        else:
            fatigue = 0.0

        response_score = float(np.clip(
            policy["z_scores_raw"][item_idx],
            -args.response_score_clip, args.response_score_clip))
        base_without_intercept = (
            args.theta_score * response_score +
            args.theta_history * float(history_match) +
            args.theta_novelty * float(novelty) +
            args.theta_fatigue * float(fatigue) +
            user_effect
        )
        rows.append({
            "event_idx": event_idx,
            "item_idx": item_idx,
            "policy_component": component,
            "propensity": float(propensity),
            "preference_score": response_score,
            "history_match": float(history_match),
            "novelty": float(novelty),
            "fatigue": float(fatigue),
            "base_logit": float(base_without_intercept),
            "draw": float(rng.random()),
        })
        previous_recs.append(item_idx)
        rec_counts[item_idx] += 1
    return rows


def calibrate_intercept(obs, user_factors, item_factors, popularity, args):
    n_pilot = min(args.pilot_users, len(obs))
    if n_pilot <= 0:
        raise RuntimeError("No users available for intercept calibration")
    print(f"Calibrating response intercept on {n_pilot:,} training users", flush=True)
    base_values = []
    for user_id in range(n_pilot):
        features = user_base_features(
            user_id, obs[user_id], user_factors[user_id], item_factors,
            popularity, args)
        base_values.extend(row["base_logit"] for row in features)
    base_values = np.asarray(base_values, dtype=np.float64)
    # Approximate the stationary previous-decision contribution by its target
    # rate.  The final realized rate is reported and validated independently.
    previous_offset = args.theta_previous_decision * args.target_positive_rate
    def expected_rate(value):
        return float(sigmoid(base_values + value + previous_offset).mean())

    low, high = -1.0, 1.0
    while expected_rate(low) > args.target_positive_rate:
        low *= 2.0
        if low < -1024:
            raise RuntimeError("Could not bracket response intercept from below")
    while expected_rate(high) < args.target_positive_rate:
        high *= 2.0
        if high > 1024:
            raise RuntimeError("Could not bracket response intercept from above")
    for _ in range(80):
        mid = (low + high) / 2.0
        rate = expected_rate(mid)
        if rate < args.target_positive_rate:
            low = mid
        else:
            high = mid
    intercept = (low + high) / 2.0
    estimated = expected_rate(intercept)
    print(f"Calibrated intercept={intercept:.6f}; pilot expected rate={estimated:.4f}",
          flush=True)
    return intercept, estimated


def split_name(event_idx, n_events):
    train_end = int(math.floor(n_events * 0.60))
    valid_end = int(math.floor(n_events * 0.80))
    if event_idx < train_end:
        return "train"
    if event_idx < valid_end:
        return "valid"
    return "test"


def write_dataset(output: Path, input_path: Path, histories, users, items,
                  obs, obs_timestamps, user_factors, item_factors, popularity,
                  intercept, pilot_rate, explained_variance, raw_stats, args):
    obs_dir = output / "observations"
    int_dir = output / "interventions"
    obs_dir.mkdir(parents=True, exist_ok=True)
    int_dir.mkdir(parents=True, exist_ok=True)

    user_to_id = {user: idx for idx, user in enumerate(users)}
    item_to_id = {item: idx + 1 for idx, item in enumerate(items)}
    # obs was created with the same mapping, but assert this invariant explicitly.
    if max(max(seq) for seq in obs) > len(item_to_id):
        raise AssertionError("Observation item mapping is inconsistent")

    obs_path = obs_dir / f"{DATASET_NAME}_obs.txt"
    rec_path = int_dir / f"{DATASET_NAME}_rec.txt"
    dec_path = int_dir / f"{DATASET_NAME}_dec.txt"
    events_path = output / "events.csv.gz"

    fieldnames = [
        "user_id", "item_id", "timestamp", "event_idx", "split",
        "policy_component", "propensity", "preference_score",
        "history_match", "previous_decision", "novelty", "fatigue",
        "p_y0", "p_y1", "y0", "y1", "decision", "ite",
    ]
    split_stats = {
        name: {"events": 0, "positives": 0, "users": set(),
               "propensity_sum": 0.0, "ite_sum": 0.0}
        for name in ("train", "valid", "test")
    }
    all_rec_sequences = []
    all_dec_sequences = []

    with obs_path.open("w", encoding="utf-8", newline="") as obs_file, \
            gzip.open(events_path, "wt", encoding="utf-8", newline="") as event_file:
        writer = csv.DictWriter(event_file, fieldnames=fieldnames)
        writer.writeheader()
        for user_id, user in enumerate(users):
            obs_file.write(f"user_{user_id}," +
                           ",".join(map(str, obs[user_id])) + "\n")
            features = user_base_features(
                user_id, obs[user_id], user_factors[user_id], item_factors,
                popularity, args)
            previous_decision = 0
            rec_sequence, dec_sequence = [], []
            base_timestamp = max(obs_timestamps[user_id])
            for row in features:
                p_y0 = float(sigmoid(intercept + row["base_logit"]))
                p_y1 = float(sigmoid(intercept + row["base_logit"] +
                                     args.theta_previous_decision))
                draw = row["draw"]
                y0 = int(draw < p_y0)
                y1 = int(draw < p_y1)
                decision = y1 if previous_decision else y0
                item_id = row["item_idx"] + 1
                split = split_name(row["event_idx"], args.events_per_user)
                timestamp = base_timestamp + (row["event_idx"] + 1) * 86400
                writer.writerow({
                    "user_id": user_id,
                    "item_id": item_id,
                    "timestamp": timestamp,
                    "event_idx": row["event_idx"],
                    "split": split,
                    "policy_component": row["policy_component"],
                    "propensity": f'{row["propensity"]:.12g}',
                    "preference_score": f'{row["preference_score"]:.9g}',
                    "history_match": f'{row["history_match"]:.9g}',
                    "previous_decision": previous_decision,
                    "novelty": f'{row["novelty"]:.9g}',
                    "fatigue": f'{row["fatigue"]:.9g}',
                    "p_y0": f"{p_y0:.9g}",
                    "p_y1": f"{p_y1:.9g}",
                    "y0": y0,
                    "y1": y1,
                    "decision": decision,
                    "ite": f"{(p_y1 - p_y0):.9g}",
                })
                stats = split_stats[split]
                stats["events"] += 1
                stats["positives"] += decision
                stats["users"].add(user_id)
                stats["propensity_sum"] += row["propensity"]
                stats["ite_sum"] += p_y1 - p_y0
                rec_sequence.append(item_id)
                dec_sequence.append(decision)
                previous_decision = decision
            all_rec_sequences.append(rec_sequence)
            all_dec_sequences.append(dec_sequence)
            if (user_id + 1) % 1000 == 0:
                print(f"Generated {user_id + 1:,}/{len(users):,} users", flush=True)

    with rec_path.open("w", encoding="utf-8") as rec_file, \
            dec_path.open("w", encoding="utf-8") as dec_file:
        for user_id, (rec_seq, dec_seq) in enumerate(
                zip(all_rec_sequences, all_dec_sequences)):
            rec_file.write(f"user_{user_id}," +
                           ",".join(map(str, rec_seq)) + "\n")
            dec_file.write(f"user_{user_id}," +
                           ",".join(map(str, dec_seq)) + "\n")

    serializable_splits = {}
    for name, stats in split_stats.items():
        n = stats["events"]
        serializable_splits[name] = {
            "events": n,
            "users": len(stats["users"]),
            "positive_rate": stats["positives"] / n if n else None,
            "mean_propensity": stats["propensity_sum"] / n if n else None,
            "mean_ite": stats["ite_sum"] / n if n else None,
        }

    input_hash = sha256_file(input_path)
    config = {
        "schema_version": SCHEMA_VERSION,
        "dataset_name": DATASET_NAME,
        "source": {
            "path": str(input_path.resolve()),
            "sha256": input_hash,
            "size_bytes": input_path.stat().st_size,
        },
        "selection": {
            "target_users": args.target_users,
            "target_items": args.target_items,
            "candidate_item_multiplier": args.candidate_item_multiplier,
            "min_user_interactions": args.min_user_interactions,
            "min_item_interactions": args.min_item_interactions,
            "positive_rating": args.positive_rating,
            "verified_only": args.verified_only,
            "obs_fraction": args.obs_fraction,
        },
        "environment": {
            "type": "TruncatedSVD",
            "latent_dim": args.latent_dim,
            "explained_variance_ratio_sum": explained_variance,
            "trained_on": "observational prefixes only",
        },
        "policy": {
            "events_per_user": args.events_per_user,
            "preference_topk": args.preference_topk,
            "temperature": args.policy_temperature,
            "policy_score_clip": args.policy_score_clip,
            "mixture": {
                "preference": args.preference_weight,
                "popularity": args.popularity_weight,
                "uniform": args.uniform_weight,
            },
            "popularity_power": args.popularity_power,
        },
        "response": {
            "target_positive_rate": args.target_positive_rate,
            "intercept": intercept,
            "pilot_expected_rate": pilot_rate,
            "theta_score": args.theta_score,
            "response_score_clip": args.response_score_clip,
            "theta_history": args.theta_history,
            "theta_previous_decision": args.theta_previous_decision,
            "theta_novelty": args.theta_novelty,
            "theta_fatigue": args.theta_fatigue,
            "user_effect_std": args.user_effect_std,
            "common_random_numbers_for_potential_outcomes": True,
        },
        "split": {"train": 0.60, "valid": 0.20, "test": 0.20,
                  "unit": "within-user chronological intervention index"},
        "seed": args.seed,
        "leakage_policy": {
            "synthetic_labels_use_future_real_interactions": False,
            "simulator_fit_uses_validation_or_test": False,
            "preferred_loader": "event-level split in events.csv.gz",
            "legacy_sequence_files_warning": (
                "Full rec/dec trajectories are compatibility exports only; "
                "do not train on them with a loader that sees validation/test tails.")
        },
    }

    meta = {
        "schema_version": SCHEMA_VERSION,
        "dataset_name": DATASET_NAME,
        "num_users": len(users),
        "num_items": len(items),
        "item_size": len(items) + 1,
        "padding_id": 0,
        "observational_events": sum(map(len, obs)),
        "intervention_events": len(users) * args.events_per_user,
        "obs_length": {
            "min": min(map(len, obs)),
            "max": max(map(len, obs)),
            "mean": float(np.mean(list(map(len, obs)))),
        },
        "intervention_length": args.events_per_user,
        "splits": serializable_splits,
        "raw_source_counts": raw_stats,
        "files": {
            "obs": str(obs_path.relative_to(output)).replace("\\", "/"),
            "rec_compat": str(rec_path.relative_to(output)).replace("\\", "/"),
            "dec_compat": str(dec_path.relative_to(output)).replace("\\", "/"),
            "events": str(events_path.relative_to(output)).replace("\\", "/"),
        },
    }

    with (output / "generation_config.json").open("w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)
    with (output / "meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    with (output / "user_mapping.json").open("w", encoding="utf-8") as f:
        json.dump(user_to_id, f, ensure_ascii=False)
    with (output / "item_mapping.json").open("w", encoding="utf-8") as f:
        json.dump(item_to_id, f, ensure_ascii=False)
    np.savez_compressed(
        output / "frozen_environment.npz",
        user_factors=user_factors,
        item_factors=item_factors,
        popularity=popularity,
    )
    return meta


def main():
    args = parse_args()
    validate_args(args)
    input_path = Path(args.input)
    output = Path(args.output)
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    if output.exists():
        if not args.force:
            raise FileExistsError(
                f"Output exists: {output}. Pass --force to replace it.")
        resolved_output = output.resolve()
        resolved_root = Path("src/data").resolve()
        if resolved_output == resolved_root or resolved_root not in resolved_output.parents:
            raise RuntimeError(f"Refusing to remove unsafe output path: {output}")
        shutil.rmtree(output)
    output.mkdir(parents=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    histories, users, selected_items, raw_stats = select_real_histories(
        input_path, args)
    histories, users, selected_items = finalize_catalog_from_observational_prefixes(
        histories, users, selected_items, args)
    # Stable integer mappings: user order is seeded hash; item order is frequency
    # order returned by the final selection.
    item_to_id = {item: idx + 1 for idx, item in enumerate(selected_items)}
    obs, obs_timestamps, ratings = build_observational_prefixes(
        histories, users, item_to_id, args.obs_fraction)
    user_factors, item_factors, popularity, explained = fit_frozen_environment(
        obs, ratings, len(selected_items), args.latent_dim, args.seed)
    intercept, pilot_rate = calibrate_intercept(
        obs, user_factors, item_factors, popularity, args)
    meta = write_dataset(
        output, input_path, histories, users, selected_items, obs,
        obs_timestamps, user_factors, item_factors, popularity, intercept,
        pilot_rate, explained, raw_stats, args)
    print(json.dumps(meta, ensure_ascii=False, indent=2), flush=True)
    print(f"Dataset written to {output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
