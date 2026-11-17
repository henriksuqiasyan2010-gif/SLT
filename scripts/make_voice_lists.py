"""Distribute the 250 Armenian words between the 5 team members and make what they need to record.

    python scripts/make_voice_lists.py             # first time: assignment + lists + pictures + guide
    python scripts/make_voice_lists.py --redraw    # keep reports/voice_lists/assignment.csv, redo the texts and pictures
    python scripts/make_voice_lists.py --reassign  # deal the words out again (only before the lists are sent!)

Output:
  reports/voice_lists/assignment.csv        sign, hy, en, participant, block, position, rank, defense, val_accuracy
  reports/voice_lists/participant_N.txt     text to copy into a messenger: instruction (hy) + the participant's blocks
  reports/voice_lists/block_NN.png          the same block as a picture for reading from a phone
(the lists and pictures show only the Armenian word; assignment.csv keeps the sign and its English name)
  docs/VOICE_GUIDE.md                       the instruction in Armenian and Russian

The assignment is made once and then kept (asl.voice): the import and the listening window rely on it.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from asl import config, voice  # noqa: E402
from asl.vocab import load_vocab  # noqa: E402

GUIDE_MD = config.ROOT / "docs" / "VOICE_GUIDE.md"

INSTRUCTION_HY = (
    "Ձայնագրության հրահանգ",
    ("Գտեք հանգիստ տեղ, որտեղ աղմուկ չկա։",
     f"Հեռախոսը պահեք բերանից 20–30 սմ հեռավորության վրա։",
     "Բառերը կարդացեք խիստ հերթականությամբ՝ ինչպես գրված է ցանկում։",
     f"Յուրաքանչյուր բառից հետո դադար արեք՝ մոտ {config.VOICE_PAUSE_S} վայրկյան։",
     "Եթե սխալվեցիք՝ մի ուղղեք, կարդացեք հաջորդ բառը։ Այդ բառերը հետո առանձին կվերագրանցենք։",
     "Մեկ բլոկ՝ մեկ ֆայլ։ Ուղարկեք որպես ֆայլ (ոչ թե ձայնային հաղորդագրություն), եթե հնարավոր է, "
     "և հաղորդագրության մեջ գրեք բլոկի համարը։"),
)
INSTRUCTION_RU = (
    "Инструкция по записи",
    ("Найдите тихое место, где нет шума.",
     "Держите телефон на расстоянии 20–30 см от рта.",
     "Читайте слова строго по порядку, как они написаны в списке.",
     f"После каждого слова делайте паузу около {config.VOICE_PAUSE_S} секунд.",
     "Если ошиблись, не исправляйтесь, а читайте дальше. Такие слова мы перезапишем отдельно.",
     "Один блок — один файл. Присылайте файлом, а не голосовым сообщением, если получается, "
     "и в сообщении пишите номер блока."),
)
HINT_HY = f"Կարդացեք հերթականությամբ, յուրաքանչյուր բառից հետո՝ {config.VOICE_PAUSE_S} վայրկյան դադար"

# Picture (a phone screen, portrait). Colours: the app's palette (asl.app.theme).
IMG_W, MARGIN = 1080, 44
ROW_H, HEAD_H, FOOT_H = 92, 350, 40
BG, BAND, INK, ACCENT, SUN = "#FFFFFF", "#F1ECFF", "#2A1460", "#6B3FF2", "#FFD23F"
HY_PX, NUM_PX = 60, 38
HY_FONT = config.FONTS_DIR / "NotoSansArmenian[wdth,wght].ttf"
LATIN_FONT = config.FONTS_DIR / "Rubik[wght].ttf"


def font(path: Path, px: int, weight: int) -> ImageFont.FreeTypeFont:
    f = ImageFont.truetype(str(path), px)
    axes = [a["name"] for a in f.get_variation_axes()]
    f.set_variation_by_axes([weight if (n in (b"Weight", "Weight")) else 100 for n in axes])  # width stays normal
    return f


def load_accuracy() -> dict:
    preset = json.loads((config.MODELS_DIR / "metrics.json").read_text(encoding="utf-8"))["preset"]
    path = config.REPORTS_DIR / preset / f"{preset}_T32" / "per_sign_accuracy.csv"
    with open(path, encoding="utf-8-sig") as f:
        return {r["sign"]: float(r["accuracy"]) for r in csv.DictReader(f)}


def load_defense() -> list:
    with open(config.DEFENSE_SET_CSV, encoding="utf-8-sig") as f:
        return [r["sign"] for r in csv.DictReader(f)]


def make_assignment(vocab: dict) -> list:
    accuracy, defense = load_accuracy(), load_defense()
    order = voice.importance_order(vocab, defense, accuracy)
    words = voice.assign(order, defense, accuracy)
    voice.write_assignment(words, vocab)
    return words


# --- texts -------------------------------------------------------------------------------------
def instruction_text(title: str, lines) -> str:
    return "\n".join([title] + [f"{i}. {t}" for i, t in enumerate(lines, 1)])


def participant_text(p: int, words: list, vocab: dict) -> str:
    out = [f"Участник {p}", "", instruction_text(*INSTRUCTION_HY)]
    for b in voice.participant_blocks(p):
        out += ["", f"Блок {voice.block_name(b)}"]
        out += [f"{w.position}. {vocab[w.sign]['hy']}" for w in voice.block_words(words, b)]
    return "\n".join(out) + "\n"


def guide_md() -> str:
    def part(title, lines, name_hint):
        body = "\n".join(f"{i}. {t}" for i, t in enumerate(lines, 1))
        return f"## {title}\n\n{body}\n\n{name_hint}\n"

    hy = part(INSTRUCTION_HY[0] + " (հայերեն)", INSTRUCTION_HY[1],
              "Ֆայլի անունը՝ `block_01.m4a` (բլոկի համարը երկու թվանշանով, ձևաչափը կարևոր չէ)։")
    ru = part(INSTRUCTION_RU[0] + " (русский)", INSTRUCTION_RU[1],
              "Имя файла: `block_01.m4a` (номер блока двумя цифрами; формат любой: m4a, mp3, aac, ogg, amr, 3gp, wav).")
    return (
        "# Озвучка слов командой / Team voice recording\n\n"
        "Все 250 слов озвучивает команда: 5 участников, каждый на своём телефоне, по 2 блока по 25 слов "
        "(участник 1: блоки 01 и 02, участник 2: 03 и 04, участник 3: 05 и 06, участник 4: 07 и 08, "
        "участник 5: 09 и 10). Кто какой участник, решает организатор.\n\n"
        "Тексты для отправки: `reports/voice_lists/participant_N.txt`. Картинки блоков для чтения с телефона: "
        "`reports/voice_lists/block_NN.png`. Распределение слов: `reports/voice_lists/assignment.csv`.\n\n"
        + hy + "\n" + ru + ORGANIZER_RU
    )


ORGANIZER_RU = """
## Для организатора: импорт и проверка

1. Присланные файлы кладутся в `audio_inbox/`. В имени должен быть номер блока: `block_03.m4a`,
   `Nune Блок 3.m4a` и т. п. Формат любой (m4a, mp3, aac, ogg/opus, amr, 3gp, wav); ffmpeg ставить не нужно.
2. `.venv\\Scripts\\python scripts\\import_voice.py` режет каждую запись по паузам, сопоставляет кусочки со
   словами блока по порядку, обрезает тишину, выравнивает громкость и сохраняет `assets/audio/hy/<sign>.wav`.
   Уже импортированные файлы пропускаются, так что блоки можно добавлять по мере поступления.
   - Если кусочков не столько, сколько слов (слово пропущено, повторено или сказано слитно со следующим),
     из этого блока ничего не сохраняется, и блок назван в отчёте. Надо послушать запись и попросить
     переписать блок или нужные слова.
   - Если длительности кусочков плохо совпадают с длиной слов, блок сохраняется, но его слова помечены
     «проверить на слух».
3. `.venv\\Scripts\\python scripts\\review_voice.py`: окно со всеми словами, номером участника, кнопкой
   «прослушать» и отметкой «на перезапись» (Пробел — прослушать, Enter — отметить, ↑/↓ — дальше).
   Отмеченные слова попадают в `reports/voice_lists/rerecord.csv`, а текст для участников, по-армянски
   и по участникам, в `reports/voice_lists/rerecord.txt`.
4. Перезапись отдельного слова:
   - на ноутбуке: `.venv\\Scripts\\python scripts\\record_audio.py --rerecord`;
   - или файлом с телефона: в имени номер блока и слова (`block_06_08.m4a` или `Блок 6 слово 8.m4a`) →
     в `audio_inbox/` → `import_voice.py`.
   Новая запись заменяет старую и снимает слово со списка на перезапись.
5. После изменений озвучки пересобрать программу: `build.bat`. Проверка звука в собранной программе:
   `SLT.exe --say sick`.
"""


# --- pictures ----------------------------------------------------------------------------------
def draw_block(p: int, block: int, words: list, vocab: dict, path: Path) -> None:
    n = len(words)
    img = Image.new("RGB", (IMG_W, HEAD_H + n * ROW_H + FOOT_H), BG)
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((0, -60, IMG_W, HEAD_H - 20), radius=48, fill=INK)  # the night header, like the app
    d.text((MARGIN, 38), f"Участник {p}", font=font(LATIN_FONT, 70, 600), fill="#CFC2FF")
    d.text((MARGIN, 120), f"Блок {voice.block_name(block)}", font=font(LATIN_FONT, 130, 800), fill=SUN)
    hint_px = 30
    while d.textlength(HINT_HY, font=font(HY_FONT, hint_px, 500)) > IMG_W - 2 * MARGIN:
        hint_px -= 1  # the Armenian line is long: shrink it to the picture's width
    d.text((MARGIN, 270), HINT_HY, font=font(HY_FONT, hint_px, 500), fill="#CFC2FF")
    f_num, f_hy = font(LATIN_FONT, NUM_PX, 700), font(HY_FONT, HY_PX, 600)
    for i, w in enumerate(words):
        y = HEAD_H + i * ROW_H
        if i % 2 == 0:
            d.rounded_rectangle((MARGIN // 2, y + 4, IMG_W - MARGIN // 2, y + ROW_H - 4), radius=28, fill=BAND)
        mid = y + ROW_H // 2
        d.text((MARGIN, mid), f"{w.position}.", font=f_num, fill=ACCENT, anchor="lm")
        d.text((MARGIN + 100, mid), vocab[w.sign]["hy"], font=f_hy, fill=INK, anchor="lm")
    img.save(path, optimize=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--redraw", action="store_true", help="keep the saved assignment, redo texts and pictures")
    ap.add_argument("--reassign", action="store_true", help="deal the words out again (before the lists are sent)")
    args = ap.parse_args()
    vocab = load_vocab()
    if config.VOICE_ASSIGNMENT_CSV.exists() and not args.reassign:
        if not args.redraw:
            print(f"{config.VOICE_ASSIGNMENT_CSV} exists: the lists may already be sent. "
                  "Use --redraw to redo texts and pictures, --reassign to deal the words out again.")
            return 1
        words = voice.load_assignment()
    else:
        words = make_assignment(vocab)
    out = config.VOICE_DIR
    out.mkdir(parents=True, exist_ok=True)
    for p in range(1, config.VOICE_PARTICIPANTS + 1):
        (out / f"participant_{p}.txt").write_text(participant_text(p, words, vocab), encoding="utf-8-sig")
        for b in voice.participant_blocks(p):
            draw_block(p, b, voice.block_words(words, b), vocab, out / f"block_{voice.block_name(b)}.png")
    GUIDE_MD.parent.mkdir(exist_ok=True)
    GUIDE_MD.write_text(guide_md(), encoding="utf-8")
    print(f"{len(words)} words -> {out}")
    for p in range(1, config.VOICE_PARTICIPANTS + 1):
        mine = [w for w in words if w.participant == p]
        print(f"participant {p}: {len(mine)} words, defense {sum(w.defense for w in mine)}, "
              f"mean validation accuracy {sum(w.val_accuracy for w in mine) / len(mine):.1%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
