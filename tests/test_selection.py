"""CPU-only tests for the candidate selection algorithms."""
import numpy as np

from selection import keep_order_unique, make_unique, score_all_probsum, score_full_probmul_3, selection_algorithms


def guess(grid, score_val, aug_scores=(-1.0,)):
    return {"output": np.array(grid), "score_val": score_val, "score_multi_nl": list(aug_scores)}


A = [[1, 2], [3, 4]]
B = [[1, 2], [3, 5]]
C = [[9]]


def test_make_unique_keeps_first_occurrence():
    unique, indices = make_unique([A, B, A, C], indices=[10, 11, 12, 13])
    assert [u.tolist() for u in unique] == [A, B, C]
    assert indices == [10, 11, 13]


def test_keep_order_unique_removes_duplicates():
    guesses = {"k0": guess(A, -1.0), "k1": guess(A, -2.0), "k2": guess(B, -0.5)}
    assert [g.tolist() for g in keep_order_unique(guesses)] == [A, B]


def test_probability_sum_prefers_repeated_candidates():
    guesses = {
        "k0": guess(A, np.log(0.3)),
        "k1": guess(A, np.log(0.3)),
        "k2": guess(B, np.log(0.5)),
    }
    assert [g.tolist() for g in score_all_probsum(guesses)] == [A, B]


def test_probability_sum_prefers_the_most_common_shape():
    guesses = {
        "k0": guess(A, np.log(0.2)),
        "k1": guess(B, np.log(0.3)),
        "k2": guess(C, np.log(0.4)),
    }
    assert [g.tolist() for g in score_all_probsum(guesses)] == [B, A, C]


def test_augmented_score_ranks_by_inference_and_augmentation_likelihood():
    guesses = {
        "k0": guess(A, -1.0, aug_scores=(-9.0, -9.0)),
        "k1": guess(B, -1.5, aug_scores=(-0.5, -0.5)),
    }
    assert [g.tolist() for g in score_full_probmul_3(guesses)] == [B, A]


def test_all_algorithms_return_valid_candidates():
    guesses = {"k0": guess(A, -1.0), "k1": guess(B, -2.0), "k2": guess(A, -3.0)}
    for algorithm in selection_algorithms:
        ranked = algorithm(guesses)
        assert ranked, algorithm.__name__
        assert all(np.asarray(g).ndim == 2 for g in ranked), algorithm.__name__
