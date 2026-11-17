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


# --- import of phone recordings ------------------------------------------------------------------
import numpy as np  # noqa: E402

from asl import audio  # noqa: E402

RATE = 16000


def synthetic_block(lengths, pause_s=0.8, click_every=3, seed=0):
    """Tone bursts ("words") of the given lengths, pauses with faint noise and 10 ms clicks in some pauses."""
    rng = np.random.default_rng(seed)
    parts = [0.002 * rng.standard_normal(int(0.6 * RATE))]
    for i, n in enumerate(lengths):
        t = np.arange(int(n * RATE)) / RATE
        parts.append(0.3 * np.sin(2 * np.pi * 180 * t) * np.hanning(len(t)) ** 0.3)
        pause = 0.002 * rng.standard_normal(int(pause_s * RATE))
        if i % click_every == 0:
            pause[len(pause) // 2: len(pause) // 2 + int(0.01 * RATE)] += 0.5
        parts.append(pause)
    return np.concatenate(parts).astype(np.float32)


def test_parse_inbox_names():
    assert voice.parse_inbox_name("block_03.m4a") == (3, 0)
    assert voice.parse_inbox_name("Nune Baboyan  Блок 3.m4a") == (3, 0)
    assert voice.parse_inbox_name("Arshakyan Блок 5 (1).m4a") == (5, 0)  # "(1)" is a copy suffix, not a word
    assert voice.parse_inbox_name("block_06_08.ogg") == (6, 8)
    assert voice.parse_inbox_name("Блок 6 слово 8.m4a") == (6, 8)
    assert voice.parse_inbox_name("բլոկ 10 բառ 25.amr") == (10, 25)
    assert voice.parse_inbox_name("voice message.m4a") is None


def test_inbox_files_only_audio(tmp_path):
    for name in ("block_01.m4a", "notes.txt", "hello.mp3", "Harut Блок 9"):
        (tmp_path / name).write_bytes(b"")
    found, unknown = voice.inbox_files(tmp_path)
    assert {(f.path.name, f.block, f.position) for f in found} == {("Harut Блок 9", 9, 0), ("block_01.m4a", 1, 0)}
    assert unknown == ["hello.mp3"]


def test_find_words_ignores_clicks_and_counts_words():
    lengths = [0.4 + 0.05 * (i % 7) for i in range(25)]
    words = voice.find_words(synthetic_block(lengths), RATE)
    assert len(words) == 25
    durations = [e - s for s, e in words]
    assert np.allclose(durations, lengths, atol=0.12)
    assert voice.length_agreement(words, ["x" * int(n * 20) for n in lengths]) > 0.9


def test_a_word_said_without_a_pause_changes_the_count():
    x = synthetic_block([0.5] * 25)
    gap_start = int((0.6 + 0.5) * RATE)  # the first pause
    x[gap_start: gap_start + int(0.8 * RATE)] = 0.3  # filled: words 1 and 2 run together
    assert len(voice.find_words(x, RATE)) == 24


def test_cut_word_stays_between_its_neighbours():
    words = [(1.0, 1.5), (1.7, 2.2), (4.0, 4.4)]
    x = np.zeros(5 * RATE, dtype=np.float32)
    # a short pause: the previous word keeps up to 1.5 + pad after (past 1.7), so the piece starts at the
    # word itself (postprocess adds the lead as silence) and ends at its own pad after
    piece = voice.cut_word(x, RATE, words, 1)
    assert len(piece) / RATE == pytest.approx(0.5 + config.VOICE_PAD_AFTER_S, abs=0.01)
    third = voice.cut_word(x, RATE, words, 2)  # a long pause: the whole VOICE_PAD_BEFORE_S
    assert len(third) / RATE == pytest.approx(0.4 + config.VOICE_PAD_BEFORE_S + config.VOICE_PAD_AFTER_S, abs=0.01)


def test_decode_reads_a_file_with_ffmpeg(tmp_path):
    x = synthetic_block([0.5, 0.6, 0.7])
    audio.write_wav(tmp_path / "block_01.wav", x, RATE)
    y = voice.decode(tmp_path / "block_01.wav", RATE)
    assert len(y) == len(x) and np.abs(y - x).max() < 1e-3
    assert len(voice.find_words(y, RATE)) == 3
    (tmp_path / "broken.m4a").write_bytes(b"not audio")
    with pytest.raises(ValueError):
        voice.decode(tmp_path / "broken.m4a", RATE)


def test_rerecord_list_and_messenger_text(tmp_path):
    rows = {"cow": {"sign": "cow", "hy": "կով", "participant": 3, "block": 6, "position": 8, "source": "a.m4a",
                    "marked": "t"},
            "hat": {"sign": "hat", "hy": "գլխարկ", "participant": 3, "block": 5, "position": 1, "source": "b.m4a",
                    "marked": "t"}}
    voice.save_rerecord(rows, tmp_path / "r.csv")
    back = voice.load_rerecord(tmp_path / "r.csv")
    assert set(back) == {"cow", "hat"} and back["cow"]["block"] == "6"
    text = voice.rerecord_text(back)
    assert text.splitlines()[0] == "Участник 3" and "Блок 05, 1. գլխարկ" in text and "Блок 06, 8. կով" in text
    assert text.index("Блок 05") < text.index("Блок 06")
