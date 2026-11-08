"""The split of the 250 words between the 5 voice recorders (asl.voice) and the saved assignment."""

import pytest

from asl import config, voice
from asl.vocab import load_vocab


def make_words(n=250):
    signs = [f"w{i:03d}" for i in range(n)]
    accuracy = {s: 1 - i / n for i, s in enumerate(signs)}
    defense = signs[:7]
    order = voice.importance_order(signs[::-1], defense, accuracy)
    return signs, defense, accuracy, order, voice.assign(order, defense, accuracy)


def test_snake_order():
    assert [voice.snake(i, 5) for i in range(12)] == [1, 2, 3, 4, 5, 5, 4, 3, 2, 1, 1, 2]


def test_importance_order_defense_first_then_accuracy():
    order = voice.importance_order(["a", "b", "c", "d"], ["c"], {"a": 0.2, "b": 0.9, "d": 0.5})
    assert order == ["c", "b", "d", "a"]


def test_every_participant_gets_two_full_blocks_and_every_word_once():
    signs, defense, accuracy, order, words = make_words()
    assert sorted(w.sign for w in words) == sorted(signs)
    for p in range(1, 6):
        blocks = voice.participant_blocks(p)
        assert blocks == [2 * p - 1, 2 * p]
        for b in blocks:
            got = voice.block_words(words, b)
            assert [w.position for w in got] == list(range(1, 26)) and {w.participant for w in got} == {p}


def test_defense_words_and_accuracy_are_spread():
    _, defense, _, _, words = make_words()
    per = [sum(w.defense for w in words if w.participant == p) for p in range(1, 6)]
    assert sum(per) == len(defense) and max(per) - min(per) <= 1
    mean = [sum(w.val_accuracy for w in words if w.participant == p) / 50 for p in range(1, 6)]
    assert max(mean) - min(mean) < 0.02


def test_wrong_number_of_words_is_refused():
    with pytest.raises(ValueError):
        voice.assign(["a", "b"], [], {})


def test_assignment_round_trip(tmp_path):
    vocab = {f"w{i:03d}": {"hy": f"հ{i}", "en": f"e{i}"} for i in range(250)}
    _, _, _, _, words = make_words()
    voice.write_assignment(words, vocab, tmp_path / "a.csv")
    back = voice.load_assignment(tmp_path / "a.csv")
    assert {(w.sign, w.block, w.position) for w in back} == {(w.sign, w.block, w.position) for w in words}


def test_saved_assignment_covers_the_whole_vocabulary():
    if not config.VOICE_ASSIGNMENT_CSV.exists():
        pytest.skip("reports/voice_lists/assignment.csv not made yet")
    words = voice.load_assignment()
    assert sorted(w.sign for w in words) == sorted(load_vocab())
    assert {w.block for w in words} == set(range(1, 11))
