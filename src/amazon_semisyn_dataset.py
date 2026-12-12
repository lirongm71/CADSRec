# -*- coding: utf-8 -*-
"""Leakage-free event loader for Amazon-Electronics-SemiSyn.

The event table is generated in contiguous per-user chronological order.  This
loader stores compact NumPy arrays and constructs histories lazily, avoiding a
large list of Python dictionaries for 1.5M events.
"""

from __future__ import annotations

import csv
import gzip
import json
import os

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, RandomSampler, SequentialSampler


MIN_HISTORY = 2


def _read_meta(root):
    with open(os.path.join(root, "meta.json"), "r", encoding="utf-8") as f:
        return json.load(f)


def _read_obs(path, num_users):
    obs = [None] * num_users
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 2:
                continue
            user_id = int(parts[0].removeprefix("user_"))
            obs[user_id] = [int(x) for x in parts[1:]]
    if any(seq is None for seq in obs):
        raise ValueError("Observation file does not contain every user")
    return obs


def load_event_data(args):
    root = args.semisyn_dir
    meta = _read_meta(root)
    num_users = int(meta["num_users"])
    max_item = int(meta["num_items"])
    events_per_user = int(meta["intervention_length"])
    expected = int(meta["intervention_events"])

    obs_path = os.path.join(root, meta["files"]["obs"])
    obs = _read_obs(obs_path, num_users)
    event_path = os.path.join(root, meta["files"]["events"])

    users = np.empty(expected, dtype=np.int32)
    items = np.empty(expected, dtype=np.int32)
    decisions = np.empty(expected, dtype=np.int8)
    split_codes = np.empty(expected, dtype=np.int8)
    event_indices = np.empty(expected, dtype=np.int16)
    split_to_code = {"train": 0, "valid": 1, "test": 2}
    with gzip.open(event_path, "rt", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        count = 0
        for count, row in enumerate(reader, 1):
            idx = count - 1
            if idx >= expected:
                raise ValueError("events.csv.gz contains more rows than meta.json")
            users[idx] = int(row["user_id"])
            items[idx] = int(row["item_id"])
            decisions[idx] = int(row["decision"])
            split_codes[idx] = split_to_code[row["split"]]
            event_indices[idx] = int(row["event_idx"])
    if count != expected:
        raise ValueError(f"Expected {expected} events, read {count}")

    expected_users = np.repeat(np.arange(num_users, dtype=np.int32),
                               events_per_user)
    expected_indices = np.tile(np.arange(events_per_user, dtype=np.int16),
                               num_users)
    if not np.array_equal(users, expected_users):
        raise ValueError("Events are not contiguous and ordered by user")
    if not np.array_equal(event_indices, expected_indices):
        raise ValueError("Events are not chronological within each user")
    return meta, max_item, obs, items, decisions, split_codes, events_per_user


class AmazonSemiSynEventDataset(Dataset):
    def __init__(self, args, obs, items, decisions, target_indices,
                 events_per_user, data_type):
        self.max_len = args.max_seq_length
        self.obs = obs
        self.items = items
        self.decisions = decisions
        self.target_indices = target_indices
        self.events_per_user = events_per_user
        self.data_type = data_type

    def __len__(self):
        return len(self.target_indices)

    @staticmethod
    def _left_pad(values, length):
        values = list(values)[-length:]
        return [0] * (length - len(values)) + values

    def __getitem__(self, index):
        target = int(self.target_indices[index])
        user_id = target // self.events_per_user
        user_start = user_id * self.events_per_user

        # rec_ids contains the target S_t; dec_input contains decisions strictly
        # before t.  Separate left-padding creates the required one-step shift.
        rec_items = self._left_pad(self.items[user_start:target + 1],
                                   self.max_len)
        dec_input = self._left_pad(self.decisions[user_start:target],
                                   self.max_len)
        obs_items = self.obs[user_id]
        last_seq = obs_items[-1]
        user_seq = self._left_pad(obs_items[:-1], self.max_len)
        answer = int(self.decisions[target])
        rec_quest = int(self.items[target])

        if self.data_type == "train":
            return (
                torch.tensor(user_id, dtype=torch.long),
                torch.tensor(rec_items, dtype=torch.long),
                torch.tensor(dec_input, dtype=torch.long),
                torch.tensor(user_seq, dtype=torch.long),
                torch.tensor([answer], dtype=torch.long),
                torch.zeros(0, dtype=torch.long),
            )
        return (
            torch.tensor(user_id, dtype=torch.long),
            torch.tensor(rec_items, dtype=torch.long),
            torch.tensor([rec_quest], dtype=torch.long),
            torch.tensor(dec_input, dtype=torch.long),
            torch.tensor(user_seq, dtype=torch.long),
            torch.tensor([answer], dtype=torch.long),
            torch.tensor(last_seq, dtype=torch.long),
        )


def get_seq_dic(args):
    (meta, max_item, obs, items, decisions, split_codes,
     events_per_user) = load_event_data(args)
    num_users = int(meta["num_users"])
    rec_seq = [items[u * events_per_user:(u + 1) * events_per_user].tolist()
               for u in range(num_users)]
    dec_seq = [decisions[u * events_per_user:(u + 1) * events_per_user].tolist()
               for u in range(num_users)]
    seq_dic = {
        "user_seq": obs,
        "rec_seq": rec_seq,
        "dec_seq": dec_seq,
        "num_users": num_users,
        "_items": items,
        "_decisions": decisions,
        "_split_codes": split_codes,
        "_events_per_user": events_per_user,
    }
    return seq_dic, max_item, num_users


def get_dataloder(args, seq_dic):
    split_codes = seq_dic["_split_codes"]
    events_per_user = seq_dic["_events_per_user"]
    all_indices = np.arange(len(split_codes), dtype=np.int64)
    event_positions = all_indices % events_per_user
    eligible = event_positions >= MIN_HISTORY
    targets = {
        "train": all_indices[(split_codes == 0) & eligible],
        "valid": all_indices[(split_codes == 1) & eligible],
        "test": all_indices[(split_codes == 2) & eligible],
    }

    datasets = {
        name: AmazonSemiSynEventDataset(
            args, seq_dic["user_seq"], seq_dic["_items"],
            seq_dic["_decisions"], targets[name], events_per_user, name)
        for name in targets
    }
    train_sampler = RandomSampler(datasets["train"])
    valid_sampler = SequentialSampler(datasets["valid"])
    test_sampler = SequentialSampler(datasets["test"])
    nw = args.num_workers
    train_loader = DataLoader(datasets["train"], sampler=train_sampler,
                              batch_size=args.batch_size, num_workers=nw)
    valid_loader = DataLoader(datasets["valid"], sampler=valid_sampler,
                              batch_size=args.batch_size, num_workers=nw)
    test_loader = DataLoader(datasets["test"], sampler=test_sampler,
                             batch_size=args.batch_size, num_workers=nw)
    print("[amazon_semisyn_dataset] train=%d valid=%d test=%d users=%d items=%d" % (
        len(datasets["train"]), len(datasets["valid"]),
        len(datasets["test"]), seq_dic["num_users"],
        max(max(seq) for seq in seq_dic["rec_seq"])))
    return train_loader, valid_loader, test_loader
