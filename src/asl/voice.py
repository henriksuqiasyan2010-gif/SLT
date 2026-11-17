"""Who records which Armenian word (the team voices all 250 signs, each member on their own phone).

The words are sorted by importance (the defense set first, then by validation accuracy, best first) and
dealt out in a snake (1, 2, 3, 4, 5, 5, 4, 3, 2, 1, 1, 2, ...) so that every participant gets about the
same number of defense words, good words and hard ones. Each participant's 50 words are split into two
blocks of 25 by alternating down their own list, so that both blocks are mixed as well. Block b of
participant p: blocks 2p-1 and 2p (participant 1: 01, 02; ... participant 5: 09, 10).

The assignment is saved to reports/voice_lists/assignment.csv; the import (scripts/import_voice.py) and the
listening window read the block of each word from there, so the lists sent to the team never change by
accident when the model or the defense set changes: rerunning scripts/make_voice_lists.py is a decision.

Import (scripts/import_voice.py): a phone recording of a block is decoded with ffmpeg (imageio-ffmpeg,
no manual install), cut into words at the pauses (find_words), and the n-th piece becomes the n-th word
of the block. A file of one word (re-recorded) is named with the block and word number. The manifest
(assets/audio/hy/manifest.json) remembers where every word's file came from; the re-record list
(reports/voice_lists/rerecord.csv) holds the words marked bad in the listening window.
"""

import csv
import json
import re
import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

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


# --- Import of the phone recordings ------------------------------------------------------------
_BLOCK = r"(?:block|блок|բլոկ)"
_WORD = r"(?:word|слово|բառ)"


@dataclass(frozen=True)
class InboxFile:
    path: Path
    block: int
    position: int = 0  # 0 = the whole block; 1..25 = one re-recorded word


def parse_inbox_name(name: str):
    """InboxFile fields from a file name, or None if it names no block.

    block_03.m4a, "Nune Блок 3.m4a", "Блок 5 (1).m4a" (a copy suffix, not a word) -> the whole block;
    block_03_12.m4a, "Блок 3 слово 12.m4a", "բլոկ 3 բառ 12.ogg" -> word 12 of block 3."""
    stem = Path(name).stem
    m = re.search(_BLOCK + r"[\s_\-]*0*(\d{1,2})[_\-]0*(\d{1,2})(?!\d)", stem, re.I)
    if m:
        return int(m.group(1)), int(m.group(2))
    m = re.search(_BLOCK + r"[\s_\-]*0*(\d{1,2})(?!\d)", stem, re.I)
    if not m:
        return None
    w = re.search(_WORD + r"[\s_\-]*0*(\d{1,2})(?!\d)", stem, re.I)
    return int(m.group(1)), int(w.group(1)) if w else 0


def inbox_files(folder=config.VOICE_INBOX_DIR) -> tuple:
    """(recognised InboxFile list, names that name no block), sorted by name: audio formats and files
    without an extension ("Harut Блок 9" from a messenger is an m4a)."""
    found, unknown = [], []
    for path in sorted(Path(folder).iterdir()) if Path(folder).exists() else []:
        if not path.is_file() or (path.suffix and path.suffix.lower() not in config.VOICE_FORMATS):
            continue  # a file without an extension (saved from a messenger) is tried: ffmpeg reads the content
        parsed = parse_inbox_name(path.name)
        if parsed is None:
            unknown.append(path.name)
        else:
            found.append(InboxFile(path, *parsed))
    return found, unknown


def decode(path, rate: int = config.AUDIO_SAMPLE_RATE) -> np.ndarray:
    """Any phone format -> mono float32 samples at `rate`, through the ffmpeg of imageio-ffmpeg."""
    import imageio_ffmpeg  # only the import needs it; the app and its build do not

    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(rate),
           "-f", "s16le", "-"]
    run = subprocess.run(cmd, capture_output=True)
    if run.returncode != 0:
        raise ValueError(f"{Path(path).name}: ffmpeg cannot read it: {run.stderr.decode(errors='replace').strip()}")
    return np.frombuffer(run.stdout, dtype="<i2").astype(np.float32) / 32768.0


def frame_levels(samples, rate: int) -> np.ndarray:
    """Loudness in dB per VOICE_FRAME_S frame, smoothed over VOICE_SMOOTH_S."""
    n = max(1, int(rate * config.VOICE_FRAME_S))
    frames = np.asarray(samples, dtype=np.float32)[: len(samples) // n * n].reshape(-1, n)
    db = 20.0 * np.log10(np.sqrt((frames.astype(np.float64) ** 2).mean(axis=1)) + 1e-9)
    k = max(1, int(round(config.VOICE_SMOOTH_S / config.VOICE_FRAME_S)))
    return np.convolve(db, np.ones(k) / k, mode="same") if len(db) >= k else db


def find_words(samples, rate: int) -> list:
    """[(start_s, end_s)] of the spoken words, in order: frames above the speech level, pieces closer
    than VOICE_MERGE_GAP_S glued into one word, clicks (short or quiet pieces) dropped."""
    db = frame_levels(samples, rate)
    if len(db) == 0:
        return []
    floor, peak = np.percentile(db, config.VOICE_FLOOR_PCT), np.percentile(db, config.VOICE_PEAK_PCT)
    loud = np.concatenate([[False], db > floor + config.VOICE_LEVEL * (peak - floor), [False]])
    edges = np.flatnonzero(np.diff(loud.astype(np.int8)))
    pieces = [[int(s), int(e)] for s, e in zip(edges[::2], edges[1::2])]
    f = config.VOICE_FRAME_S

    def glue(items, gap_s):
        out = []
        for s, e in items:
            if out and (s - out[-1][1]) * f < gap_s:
                out[-1][1] = e
            else:
                out.append([s, e])
        return out

    return [(s * f, e * f) for s, e in glue(pieces, config.VOICE_MERGE_GAP_S)
            if (e - s) * f >= config.VOICE_MIN_WORD_S and db[s:e].max() >= peak + config.VOICE_MIN_PEAK_DB]


def cut_word(samples, rate: int, words: list, i: int) -> np.ndarray:
    """Word i with VOICE_PAD_BEFORE_S / VOICE_PAD_AFTER_S around it, never reaching into its neighbours:
    before it at most up to where the previous word's own piece ends (its end + VOICE_PAD_AFTER_S)."""
    start, end = words[i]
    prev_end = words[i - 1][1] + config.VOICE_PAD_AFTER_S if i else 0.0
    lo = max(start - config.VOICE_PAD_BEFORE_S, min(prev_end, start))
    hi = min(end + config.VOICE_PAD_AFTER_S, (end + words[i + 1][0]) / 2 if i + 1 < len(words) else len(samples) / rate)
    return np.asarray(samples[int(lo * rate): int(hi * rate)], dtype=np.float32)


def length_agreement(words: list, texts: list) -> float:
    """Correlation of the pieces' durations with the words' lengths in letters. A block read in order is
    ~0.8-0.9; a low value means the pieces may not match the words (a word skipped and a noise counted)."""
    d = np.array([e - s for s, e in words], dtype=float)
    n = np.array([len(t) for t in texts], dtype=float)
    if len(d) != len(n) or len(d) < 3 or d.std() == 0 or n.std() == 0:
        return float("nan")
    return float(np.corrcoef(d, n)[0, 1])


# --- Manifest (where each file came from) and the re-record list --------------------------------
def load_manifest(path=config.VOICE_MANIFEST) -> dict:
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def save_manifest(manifest: dict, path=config.VOICE_MANIFEST) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(sorted(manifest.items())), ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def manifest_entry(source: Path, word: VoiceWord, start_s=None, end_s=None, check: bool = False) -> dict:
    """check: the block's pieces agree badly with the words' lengths, so this word should be listened to."""
    stat = source.stat() if source.exists() else None
    return {"source": source.name, "source_size": stat.st_size if stat else None, "participant": word.participant,
            "block": word.block, "position": word.position,
            "start_s": None if start_s is None else round(start_s, 2), "end_s": None if end_s is None else round(end_s, 2),
            "check": bool(check), "imported": datetime.now().isoformat(timespec="seconds")}


RERECORD_FIELDS = ["sign", "hy", "participant", "block", "position", "source", "marked"]


def load_rerecord(path=config.VOICE_RERECORD_CSV) -> dict:
    """sign -> row of the re-record list."""
    path = Path(path)
    if not path.exists():
        return {}
    with open(path, encoding="utf-8-sig") as f:
        return {r["sign"]: r for r in csv.DictReader(f)}


def save_rerecord(rows: dict, path=config.VOICE_RERECORD_CSV) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = sorted(rows.values(), key=lambda r: (int(r["block"]), int(r["position"])))
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, RERECORD_FIELDS)
        w.writeheader()
        w.writerows(rows)


REREQUEST_HY = ("Խնդրում ենք նորից ձայնագրել այս բառերը՝ յուրաքանչյուրը առանձին ֆայլով, "
                "և հաղորդագրության մեջ գրել բլոկի ու բառի համարը։")


def rerecord_text(rows: dict) -> str:
    """The re-record list per participant, ready to paste into a messenger (Armenian words only)."""
    by_p = {}
    for r in sorted(rows.values(), key=lambda r: (int(r["block"]), int(r["position"]))):
        by_p.setdefault(int(r["participant"]), []).append(r)
    out = []
    for p, items in sorted(by_p.items()):
        out += [f"Участник {p}", REREQUEST_HY]
        out += [f"Блок {block_name(int(r['block']))}, {int(r['position'])}. {r['hy']}" for r in items]
        out.append("")
    return "\n".join(out)
