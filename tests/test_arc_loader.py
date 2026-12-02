"""CPU-only tests for dataset handling, augmentation and text formatting."""
import json

import numpy as np
import pytest

from arc_loader import ArcDataset, ArcFormatter_premix_3, permute_mod


def make_dataset():
    queries = {
        "aaa": {
            "train": [
                {"input": [[0, 1], [2, 3]], "output": [[3, 2], [1, 0]]},
                {"input": [[4, 5, 6]], "output": [[6, 5, 4]]},
            ],
            "test": [{"input": [[7, 8], [9, 0]]}, {"input": [[1, 1, 2]]}],
        },
        "bbb": {
            "train": [{"input": [[1, 2, 3], [4, 5, 6]], "output": [[1, 4], [2, 5], [3, 6]]}],
            "test": [{"input": [[0, 9, 8], [7, 6, 5]]}],
        },
    }
    replies = {"aaa": [[[0, 9], [8, 7]], [[2, 1, 1]]], "bbb": [[[0, 7], [9, 6], [8, 5]]]}
    return ArcDataset(queries=queries, replies=replies)


def test_color_permutation_round_trip():
    grid = np.arange(12).reshape(3, 4) % 10
    descriptor = "permute" + "".join(map(str, [3, 1, 4, 0, 9, 2, 6, 5, 8, 7]))
    permuted = permute_mod(grid, descriptor)
    assert not np.array_equal(permuted, grid)
    assert np.array_equal(permute_mod(permuted, descriptor, invert=True), grid)


def test_augmentation_can_be_inverted():
    dataset = make_dataset().split_multi_replies()
    augmented = dataset.augment(tp=True, rot=True, perm="rnd_all", n=2, shfl_ex=True, seed=1, quiet=True)
    assert augmented.length() == dataset.length() * 2 * 4 * 2
    for key in augmented.keys:
        base_key = key.split(".")[0]
        restored = ArcDataset.invert_mod(np.array(augmented.replies[key][0]), key)
        assert np.array_equal(restored, dataset.replies[base_key][0]), key


def test_forward_and_inverse_transforms_agree():
    dataset = make_dataset().split_multi_replies()
    augmented = dataset.augment(tp=True, rot=True, perm="rnd_all", seed=3, quiet=True)
    for key in augmented.keys:
        original = np.array(dataset.replies[key.split(".")[0]][0])
        assert np.array_equal(ArcDataset.forward_mod(original, key), augmented.replies[key][0]), key


def test_submission_round_trip():
    dataset = make_dataset()
    dataset.is_orig = True
    results = {f"{key}_{i}": [np.array(reply)] for key, replies in dataset.replies.items() for i, reply in enumerate(replies)}
    submission = dataset.get_submission(results)
    assert set(submission) == {"aaa", "bbb"}
    assert len(submission["aaa"]) == 2
    assert submission["bbb"][0]["attempt_2"] == [[0]]
    assert dataset.validate_submission(submission) == pytest.approx(2.0)
    submission["aaa"][1]["attempt_1"] = [[5]]
    assert dataset.validate_submission(submission) == pytest.approx(1.5)


def test_formatter_encodes_and_decodes_grids():
    formatter = ArcFormatter_premix_3(tokenizer=None)
    grid = [[0, 1, 2], [3, 4, 5]]
    text = formatter.fmt_array(grid)
    assert text == "012\n345\n"
    scores = np.zeros((6, 10))
    decoded = formatter.decode_to_array(text, scores)[0]
    assert np.array_equal(decoded["output"], grid)
    assert decoded["score"].shape == (2, 3)
    assert formatter.is_valid_solution(decoded["output"])
    assert not formatter.is_valid_solution(np.zeros((31, 2), dtype=int))


@pytest.mark.parametrize("rerun,expected_fake", [(None, True), ("1", False)])
def test_placeholder_test_set_detection(tmp_path, monkeypatch, rerun, expected_fake):
    path = tmp_path / "challenges.json"
    path.write_text(json.dumps(make_dataset().queries), encoding="utf-8")
    if rerun is None:
        monkeypatch.delenv("KAGGLE_IS_COMPETITION_RERUN", raising=False)
    else:
        monkeypatch.setenv("KAGGLE_IS_COMPETITION_RERUN", rerun)
    dataset = ArcDataset.from_file(str(path))
    assert dataset.is_fake is expected_fake
    assert dataset.is_orig is True
    assert dataset.keys == ["aaa", "bbb"]
