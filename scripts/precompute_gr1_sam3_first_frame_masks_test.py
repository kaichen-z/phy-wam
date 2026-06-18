from types import SimpleNamespace

import pytest

from scripts.precompute_gr1_sam3_first_frame_masks import (
    build_sam3_text_prompt_groups,
    choose_threshold_trial,
    extract_gr1_action_slots,
    parse_confidence_thresholds,
)


def test_extract_gr1_action_slots_from_task_prompt():
    prompt = (
        "The robot arm is performing a task. Use the right hand to pick up "
        "green bok choy from tan table right side to bottom level of wire basket."
    )

    assert extract_gr1_action_slots(prompt) == {
        "hand": "right hand",
        "picked_object": "green bok choy",
        "source": "tan table right side",
        "destination": "wire basket",
    }


def test_build_sam3_text_prompt_groups_keeps_grasp_and_place_targets_only():
    prompt = (
        "The robot arm is performing a task. Use the right hand to pick up "
        "green bok choy from tan table right side to bottom level of wire basket."
    )

    prompt_groups = build_sam3_text_prompt_groups(prompt)

    assert prompt_groups == [["green bok choy"], ["wire basket", "basket"]]
    assert "vegetable" not in {prompt for group in prompt_groups for prompt in group}
    assert "fruit" not in {prompt for group in prompt_groups for prompt in group}


def test_build_sam3_text_prompt_groups_drops_table_destination_and_broad_aliases():
    prompt = (
        "The robot arm is performing a task. Use the left hand to pick up "
        "banana from teal plate to wooden table."
    )

    assert build_sam3_text_prompt_groups(prompt) == [["banana", "yellow banana"]]


def test_parse_confidence_thresholds_uses_single_value_by_default():
    args = SimpleNamespace(confidence_threshold=0.2, confidence_thresholds=None)

    assert parse_confidence_thresholds(args) == [0.2]


def test_parse_confidence_thresholds_reads_candidate_list():
    args = SimpleNamespace(confidence_threshold=0.2, confidence_thresholds="0.2, 0.5")

    assert parse_confidence_thresholds(args) == [0.2, 0.5]


def test_choose_threshold_trial_prefers_coverage_band():
    trials = [
        {"threshold": 0.2, "status": "ok", "coverage": 0.35},
        {"threshold": 0.5, "status": "ok", "coverage": 0.08},
    ]

    chosen = choose_threshold_trial(
        trials,
        low_coverage_threshold=0.01,
        high_coverage_threshold=0.2,
    )

    assert chosen["threshold"] == pytest.approx(0.5)
