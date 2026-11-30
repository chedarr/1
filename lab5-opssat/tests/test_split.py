# -*- coding: utf-8 -*-
from __future__ import annotations

import numpy as np

from src.split import channel_split, split_train


def test_split_train_returns_disjoint_tail():
    train = np.arange(1000).reshape(-1, 1)
    fit, val = split_train(train, window=32, val_fraction=0.15)
    assert len(fit) + len(val) == len(train)
    assert np.array_equal(fit[-1], train[len(fit) - 1])
    assert np.array_equal(val[0], train[len(fit)])
    assert len(val) >= 64


def test_channel_split_lengths():
    train = np.zeros((500, 3))
    test = np.zeros((200, 3))
    split = channel_split(train, test, window=32, val_fraction=0.15)
    assert split["n_train"] == 500
    assert split["n_test"] == 200
    assert split["val_start"] + split["n_val"] == 500
    assert len(split["fit"]) == split["n_fit"]


def test_short_train_still_has_two_windows():
    train = np.zeros((300, 2))
    fit, val = split_train(train, window=64, val_fraction=0.15)
    assert len(val) >= 128
    assert len(fit) >= 64
