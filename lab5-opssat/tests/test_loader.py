# -*- coding: utf-8 -*-
from __future__ import annotations

import numpy as np

from src import config
from src.loader import (
    class_list, evaluated_channels, load_channel, load_labels, parse_sequences, point_labels,
)


def test_labels_deduplicated_to_81():
    frame = load_labels()
    assert len(frame) == 81
    assert frame["chan_id"].is_unique
    assert len(evaluated_channels()) == 81


def test_p2_keeps_first_row():
    frame = load_labels()
    row = frame[frame["chan_id"] == "P-2"].iloc[0]
    assert row["sequences"] == [(5350, 6575)]


def test_t10_not_evaluated():
    assert "T-10" not in evaluated_channels()


def test_parse_sequences_and_class_list():
    assert parse_sequences("[[1, 5], [10, 12]]") == [(1, 5), (10, 12)]
    assert class_list("[point, contextual]") == ["point", "contextual"]


def test_point_labels_clip_bounds():
    labels = point_labels(20, [(18, 25)])
    assert labels.sum() == 2
    assert labels[18] == 1 and labels[19] == 1


def test_channel_shapes():
    train, test = load_channel("A-1")
    assert train.shape[1] == 25
    assert test.shape[1] == 25
    assert np.isfinite(train).all()


def test_ablation_channels_are_not_tiny():
    assert len(config.ABLATION_CHANNELS) == 10
    assert not set(config.ABLATION_CHANNELS) & set(config.TINY_TRAIN)
