"""Who records which Armenian word (the team voices all 250 signs, each member on their own phone).

The words are sorted by importance (the defense set first, then by validation accuracy, best first) and
dealt out in a snake (1, 2, 3, 4, 5, 5, 4, 3, 2, 1, 1, 2, ...) so that every participant gets about the
same number of defense words, good words and hard ones. Each participant's 50 words are split into two
blocks of 25 by alternating down their own list, so that both blocks are mixed as well. Block b of
participant p: blocks 2p-1 and 2p (participant 1: 01, 02; ... participant 5: 09, 10).

The assignment is saved to reports/voice_lists/assignment.csv; the import (scripts/import_voice.py) and the
listening window read the block of each word from there, so the lists sent to the team never change by
accident when the model or the defense set changes: rerunning scripts/make_voice_lists.py is a decision.
"""

import csv
from dataclasses import dataclass
from pathlib import Path

from asl import config

FIELDS = ["sign", "hy", "en", "participant", "block", "position", "rank", "defense", "val_accuracy"]


@dataclass(frozen=True)
class VoiceWord:
    sign: str
    participant: int  # 1..VOICE_PARTICIPANTS
    block: int  # 1..VOICE_PARTICIPANTS * VOICE_BLOCKS_PER_PARTICIPANT
    position: int  # 1..VOICE_BLOCK_SIZE: the order in which the word is read inside its block
    rank: int  # 1..250 in the importance order
    defense: bool
    val_accuracy: float


def importance_order(signs, defense_signs, accuracy: dict) -> list:
    """The defense words first (in the order of the defense file), then the others by accuracy, best first."""
    signs = set(signs)
    first = [s for s in defense_signs if s in signs]
    rest = sorted(signs - set(first), key=lambda s: (-accuracy.get(s, 0.0), s))
    return first + rest


def snake(index: int, n: int) -> int:
    """Participant (1..n) of the word at `index` (0-based) in the importance order: 1..n, n..1, 1..n, ..."""
    round_, pos = divmod(index, n)
    return pos + 1 if round_ % 2 == 0 else n - pos


def assign(order: list, defense_signs, accuracy: dict, n: int = config.VOICE_PARTICIPANTS,
           blocks: int = config.VOICE_BLOCKS_PER_PARTICIPANT) -> list:
    """List of VoiceWord in the importance order. Needs len(order) = n * blocks * VOICE_BLOCK_SIZE."""
    size = config.VOICE_BLOCK_SIZE
    if len(order) != n * blocks * size:
        raise ValueError(f"{len(order)} words cannot fill {n} participants x {blocks} blocks x {size}")
    defense = set(defense_signs)
    own = {p: [] for p in range(1, n + 1)}  # the participant's words, in importance order
    for rank, sign in enumerate(order, 1):
        own[snake(rank - 1, n)].append((rank, sign))
    words = []
    for p, items in own.items():
        for k, (rank, sign) in enumerate(items):  # alternate: even places -> first block, odd -> second, ...
            block_in_p, place = k % blocks, k // blocks
            words.append(VoiceWord(sign, p, (p - 1) * blocks + block_in_p + 1, place + 1, rank, sign in defense,
                                   float(accuracy.get(sign, 0.0))))
    return sorted(words, key=lambda w: w.rank)


def block_words(words: list, block: int) -> list:
    """The words of one block in reading order."""
    return sorted((w for w in words if w.block == block), key=lambda w: w.position)


def participant_blocks(participant: int, blocks: int = config.VOICE_BLOCKS_PER_PARTICIPANT) -> list:
    return [(participant - 1) * blocks + i for i in range(1, blocks + 1)]


def write_assignment(words: list, vocab: dict, path=config.VOICE_ASSIGNMENT_CSV) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        for v in sorted(words, key=lambda v: (v.block, v.position)):
            w.writerow({"sign": v.sign, "hy": vocab[v.sign]["hy"], "en": vocab[v.sign]["en"],
                        "participant": v.participant, "block": v.block, "position": v.position, "rank": v.rank,
                        "defense": int(v.defense), "val_accuracy": round(v.val_accuracy, 4)})


def load_assignment(path=config.VOICE_ASSIGNMENT_CSV) -> list:
    """The saved assignment as VoiceWord, sorted by (block, position)."""
    with open(path, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    return sorted((VoiceWord(r["sign"], int(r["participant"]), int(r["block"]), int(r["position"]), int(r["rank"]),
                             bool(int(r["defense"])), float(r["val_accuracy"])) for r in rows),
                  key=lambda v: (v.block, v.position))


def block_name(block: int) -> str:
    return f"{block:02d}"
