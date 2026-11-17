"""Import the team's phone recordings into assets/audio/hy/<sign>.wav.

    python scripts/import_voice.py              # every file in audio_inbox/ that is not imported yet
    python scripts/import_voice.py --dry-run    # only cut and count, write nothing
    python scripts/import_voice.py --force      # import again files that were imported before
    python scripts/import_voice.py FILE ...     # only these files
    python scripts/import_voice.py FILE --drop 26   # after listening: piece 26 is not a word (a remark, a cough)

File names (any phone format: m4a, mp3, aac, ogg/opus, amr, 3gp, wav):
    block_03.m4a, "Nune Блок 3.m4a"            the whole block 03: 25 words read in the order of the list
    block_03_12.m4a, "Блок 3 слово 12.m4a"      one re-recorded word: word 12 of block 03

A block recording is cut at the pauses (asl.voice.find_words); the n-th piece becomes the n-th word of the
block (reports/voice_lists/assignment.csv). If the number of pieces is not the number of words, nothing
of that block is saved and the report lists the pieces with their times, so the file can be listened to
at the right place; if a piece turns out not to be a word, --drop N imports the block without it. Every
saved word is trimmed and normalised
(asl.audio.postprocess). Blocks can be imported one at a time, as they arrive.
"""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from asl import audio, config, voice  # noqa: E402
from asl.vocab import load_vocab  # noqa: E402

RATE = config.AUDIO_SAMPLE_RATE


def already_imported(manifest: dict, signs, source: Path) -> bool:
    size = source.stat().st_size
    return all(manifest.get(s, {}).get("source") == source.name and manifest[s].get("source_size") == size
               for s in signs)


def save_word(word, samples, source: Path, manifest: dict, rerecord: dict, start_s=None, end_s=None,
              check: bool = False) -> float:
    y = audio.postprocess(samples, RATE)
    path = audio.audio_path(word.sign)
    path.parent.mkdir(parents=True, exist_ok=True)
    audio.write_wav(path, y, RATE)
    manifest[word.sign] = voice.manifest_entry(source, word, start_s, end_s, check)
    marked = rerecord.get(word.sign)
    if marked is not None and marked.get("source") != source.name:  # a new take replaces the bad one
        del rerecord[word.sign]
    return len(y) / RATE


def pieces_text(found: list, words: list, vocab: dict) -> str:
    """The pieces with their times next to the words they would be, to know where to listen."""
    lines = []
    for i, (s, e) in enumerate(found):
        gap = s - found[i - 1][1] if i else 0.0
        word = vocab[words[i].sign]["hy"] if i < len(words) else "-"
        lines.append(f"    piece {i + 1:2d}: {s:6.2f}-{e:6.2f} s (pause before {gap:.2f} s)  {word}")
    return "\n".join(lines)


def import_block(f, words: list, vocab: dict, manifest: dict, rerecord: dict, dry_run: bool,
                 drop=()) -> tuple:
    """(ok, message); drop: 1-based numbers of pieces that are not words (decided by listening)."""
    x = voice.decode(f.path, RATE)
    found = voice.find_words(x, RATE)
    found = [p for i, p in enumerate(found, 1) if i not in set(drop)]
    if len(found) != len(words):
        return False, (f"REFUSED: {len(found)} pieces for {len(words)} words; nothing of block "
                       f"{voice.block_name(f.block)} was saved (a word skipped, repeated or said together "
                       "with the next one, or something said that is not in the list). Listen to the file; if "
                       "a piece is not a word, import again with --drop N:\n" + pieces_text(found, words, vocab))
    agree = voice.length_agreement(found, [vocab[w.sign]["hy"] for w in words])
    note = f"length agreement {agree:.2f}"
    check = not agree >= config.VOICE_MIN_CORR
    if check:
        note += f" < {config.VOICE_MIN_CORR}: LISTEN to this block in the review window"
    if dry_run:
        return True, f"would import {len(words)} words ({len(x) / RATE:.0f} s, {note})"
    for i, w in enumerate(words):
        save_word(w, voice.cut_word(x, RATE, found, i), f.path, manifest, rerecord, *found[i], check=check)
    return True, f"imported {len(words)} words ({len(x) / RATE:.0f} s, {note})"


def import_word(f, word, manifest: dict, rerecord: dict, dry_run: bool) -> tuple:
    x = voice.decode(f.path, RATE)
    found = voice.find_words(x, RATE)
    if not found:
        return False, "REFUSED: no speech found in the file"
    span = [(found[0][0], found[-1][1])]  # the whole take, from the first sound to the last
    if dry_run:
        return True, f"would import word {f.position} ({span[0][1] - span[0][0]:.1f} s)"
    save_word(word, voice.cut_word(x, RATE, span, 0), f.path, manifest, rerecord, *span[0])
    return True, f"imported word {f.position}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", type=Path, help="files to import (default: everything in audio_inbox/)")
    ap.add_argument("--inbox", type=Path, default=config.VOICE_INBOX_DIR)
    ap.add_argument("--dry-run", action="store_true", help="cut and count only, write nothing")
    ap.add_argument("--force", action="store_true", help="import again files that were imported before")
    ap.add_argument("--drop", type=int, nargs="+", default=[], metavar="N",
                    help="with one block FILE: piece numbers that are not words (after listening)")
    args = ap.parse_args()

    vocab, words = load_vocab(), voice.load_assignment()
    by_pos = {(w.block, w.position): w for w in words}
    if args.files:
        files, unknown = [], []
        for p in args.files:
            parsed = voice.parse_inbox_name(p.name)
            (files.append(voice.InboxFile(p, *parsed)) if parsed else unknown.append(p.name))
    else:
        files, unknown = voice.inbox_files(args.inbox)
    if args.drop and (len(files) != 1 or files[0].position):
        ap.error("--drop needs exactly one block file")
    for name in unknown:
        print(f"SKIPPED {name}: no block number in the name (rename it, e.g. block_03.m4a)")

    whole = defaultdict(list)
    for f in files:
        if f.position == 0:
            whole[f.block].append(f)
    manifest, rerecord = voice.load_manifest(), voice.load_rerecord()
    refused = []
    for f in files:
        tag = f"block {voice.block_name(f.block)}" + (f" word {f.position}" if f.position else "")
        if f.position == 0 and len(whole[f.block]) > 1:
            msg = (f"REFUSED: {len(whole[f.block])} files for this block "
                   f"({', '.join(g.path.name for g in whole[f.block])}); keep one")
            print(f"{f.path.name} [{tag}]: {msg}")
            refused.append(f.block)
            continue
        if f.position == 0:
            targets = voice.block_words(words, f.block)
        else:
            targets = [by_pos[(f.block, f.position)]] if (f.block, f.position) in by_pos else []
        if not targets:
            print(f"{f.path.name} [{tag}]: REFUSED: there is no such block or word")
            refused.append(f.block)
            continue
        if not args.force and already_imported(manifest, [w.sign for w in targets], f.path):
            print(f"{f.path.name} [{tag}]: already imported (--force to import again)")
            continue
        participant = targets[0].participant
        try:
            if f.position == 0:
                ok, msg = import_block(f, targets, vocab, manifest, rerecord, args.dry_run, args.drop)
            else:
                ok, msg = import_word(f, targets[0], manifest, rerecord, args.dry_run)
        except ValueError as e:
            ok, msg = False, f"REFUSED: {e}"
        print(f"{f.path.name} [{tag}, participant {participant}]: {msg}")
        if not ok:
            refused.append(f.block)
    if not args.dry_run:
        voice.save_manifest(manifest)
        voice.save_rerecord(rerecord)

    missing = audio.missing_signs(vocab)
    have = len(vocab) - len(missing)
    blocks_missing = sorted({w.block for w in words if w.sign in set(missing)})
    print(f"\nArmenian recordings: {have} of {len(vocab)} words"
          + (f"; blocks with missing words: {', '.join(voice.block_name(b) for b in blocks_missing)}"
             if blocks_missing else ""))
    if rerecord:
        print(f"marked for re-recording: {len(rerecord)} (reports/voice_lists/rerecord.csv)")
    return 1 if refused else 0


if __name__ == "__main__":
    sys.exit(main())
