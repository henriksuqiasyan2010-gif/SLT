"""Listen to the team's Armenian recordings and mark the bad ones for re-recording.

    python scripts/review_voice.py

Every word of the 10 blocks: block, number, the Armenian word, the participant, the state and a play
button. Marking a word ("на перезапись") adds it to reports/voice_lists/rerecord.csv at once, and
reports/voice_lists/rerecord.txt gets the text to send to the participants (per participant, Armenian).

Keys: Space play the selected word, Enter mark / unmark it, Up / Down move (with "play on move" the next
word plays by itself, so a block can be checked with the arrow keys only).

A marked word is re-recorded either on the laptop (python scripts/record_audio.py --rerecord) or by the
participant on the phone: a file named with the block and the word number (block_06_08.m4a, "Блок 6
слово 8.m4a") goes to audio_inbox/ and python scripts/import_voice.py replaces the word.
"""

import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtGui import QColor  # noqa: E402
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QHBoxLayout, QLabel, QPushButton,  # noqa: E402
                               QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from asl import audio, config, voice  # noqa: E402
from asl.app import theme  # noqa: E402
from asl.vocab import load_vocab  # noqa: E402

COLUMNS = ["Блок", "№", "Слово", "Участник", "Состояние", "", "На перезапись"]
COL_BLOCK, COL_POS, COL_WORD, COL_PART, COL_STATE, COL_PLAY, COL_BAD = range(7)
FILTERS = [("all", "Все слова"), ("recorded", "Записанные"), ("check", "Проверить на слух"),
           ("bad", "На перезапись"), ("missing", "Нет записи")]
WORD_PX, ROW_H = 22, 44
STATE_COLORS = {"missing": "#9A1458", "check": "#B26B00", "bad": "#9A1458", "ok": "#0A6644"}
PLAY_QSS = ("QPushButton { background: #6B3FF2; color: white; border-radius: 15px; padding: 0 14px;"
            " min-height: 30px; max-height: 30px; } QPushButton:disabled { background: #F1ECFF; color: #CFC2FF; }")
MARK_QSS = ("QCheckBox::indicator { width: 22px; height: 22px; border-radius: 6px; border: 2px solid #6B3FF2;"
            " background: white; } QCheckBox::indicator:checked { background: #9A1458; border-color: #9A1458; }"
            " QCheckBox::indicator:disabled { border-color: #E2D8FF; }")
STATE_TEXT = {"missing": "нет записи", "check": "проверить на слух", "bad": "на перезапись", "ok": "записано"}


def play(path) -> None:
    import winsound

    winsound.PlaySound(str(path), winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT)


class Review(QWidget):
    def __init__(self):
        super().__init__()
        self.vocab, self.words = load_vocab(), voice.load_assignment()
        self.manifest, self.rerecord = voice.load_manifest(), voice.load_rerecord()
        self.setObjectName("root")  # the app's window background (theme stylesheet)
        self.setWindowTitle("SLT — проверка армянской озвучки")
        self.resize(900, 760)
        self.filter = QComboBox()
        for key, text in FILTERS:
            self.filter.addItem(text, key)
        self.autoplay = QCheckBox("Играть при переходе")
        self.autoplay.setChecked(True)
        self.summary = QLabel()
        top = QHBoxLayout()
        top.addWidget(QLabel("Показать:"))
        top.addWidget(self.filter)
        top.addWidget(self.autoplay)
        top.addStretch(1)
        top.addWidget(self.summary)
        self.table = QTableWidget(len(self.words), len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(ROW_H)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setStyleSheet("QTableWidget { background: white; color: #2A1460; gridline-color: #E2D8FF; }"
                                 "QTableWidget::item:selected { background: #E2D8FF; color: #2A1460; }"
                                 "QHeaderView::section { background: #F1ECFF; color: #2A1460; border: none;"
                                 " padding: 6px; }")
        hint = QLabel("Пробел — прослушать, Enter — отметить на перезапись, ↑/↓ — следующее слово")
        lay = QVBoxLayout(self)
        lay.addLayout(top)
        lay.addWidget(self.table, 1)
        lay.addWidget(hint)
        self.fill()
        self.filter.currentIndexChanged.connect(self.apply_filter)
        self.table.currentCellChanged.connect(self.on_move)
        self.apply_filter()

    # --- rows -------------------------------------------------------------------------------
    def state(self, w) -> str:
        if w.sign in self.rerecord:
            return "bad"
        if not audio.audio_path(w.sign).exists():
            return "missing"
        return "check" if self.manifest.get(w.sign, {}).get("check") else "ok"

    def fill(self) -> None:
        word_font = theme.font(WORD_PX, 600)
        for row, w in enumerate(self.words):
            cells = [voice.block_name(w.block), str(w.position), self.vocab[w.sign]["hy"], str(w.participant)]
            for col, text in enumerate(cells):
                item = QTableWidgetItem(text)
                item.setData(Qt.ItemDataRole.UserRole, row)
                if col == COL_WORD:
                    item.setFont(word_font)
                self.table.setItem(row, col, item)
            btn = QPushButton("▶ прослушать")
            btn.setStyleSheet(PLAY_QSS)
            btn.clicked.connect(lambda _=False, r=row: self.play_row(r))
            self.table.setCellWidget(row, COL_PLAY, btn)
            box = QCheckBox()
            box.setStyleSheet(MARK_QSS)
            box.toggled.connect(lambda on, r=row: self.mark(r, on))
            holder = QWidget()
            hl = QHBoxLayout(holder)
            hl.setContentsMargins(0, 0, 0, 0)
            hl.addWidget(box, 0, Qt.AlignmentFlag.AlignCenter)
            self.table.setCellWidget(row, COL_BAD, holder)
            self.refresh_row(row)
        self.table.resizeColumnsToContents()
        self.table.setColumnWidth(COL_WORD, 300)

    def checkbox(self, row) -> QCheckBox:
        return self.table.cellWidget(row, COL_BAD).findChild(QCheckBox)

    def refresh_row(self, row) -> None:
        w = self.words[row]
        st = self.state(w)
        item = QTableWidgetItem(STATE_TEXT[st])
        item.setForeground(QColor(STATE_COLORS[st]))
        self.table.setItem(row, COL_STATE, item)
        recorded = audio.audio_path(w.sign).exists()
        self.table.cellWidget(row, COL_PLAY).setEnabled(recorded)
        box = self.checkbox(row)
        box.blockSignals(True)
        box.setChecked(w.sign in self.rerecord)
        box.setEnabled(recorded or w.sign in self.rerecord)
        box.blockSignals(False)

    def apply_filter(self) -> None:
        key = self.filter.currentData()
        for row, w in enumerate(self.words):
            st = self.state(w)
            show = key == "all" or (key == "recorded" and st != "missing") or key == st
            self.table.setRowHidden(row, not show)
        self.update_summary()

    def update_summary(self) -> None:
        states = [self.state(w) for w in self.words]
        self.summary.setText(f"записано {len(states) - states.count('missing')} из {len(states)} · "
                             f"проверить {states.count('check')} · на перезапись {states.count('bad')}")

    # --- actions ----------------------------------------------------------------------------
    def play_row(self, row) -> None:
        path = audio.audio_path(self.words[row].sign)
        if path.exists():
            self.table.selectRow(row)
            play(path)

    def mark(self, row, on: bool) -> None:
        w = self.words[row]
        if on:
            self.rerecord[w.sign] = {"sign": w.sign, "hy": self.vocab[w.sign]["hy"], "participant": w.participant,
                                     "block": w.block, "position": w.position,
                                     "source": self.manifest.get(w.sign, {}).get("source", ""),
                                     "marked": datetime.now().isoformat(timespec="seconds")}
        else:
            self.rerecord.pop(w.sign, None)
        voice.save_rerecord(self.rerecord)
        (config.VOICE_DIR / "rerecord.txt").write_text(voice.rerecord_text(self.rerecord), encoding="utf-8-sig")
        self.refresh_row(row)
        self.update_summary()

    def on_move(self, row, _col, prev_row, _prev_col) -> None:
        if row >= 0 and row != prev_row and self.autoplay.isChecked():
            self.play_row(row)

    def keyPressEvent(self, e):  # noqa: N802 - Qt API
        row = self.table.currentRow()
        if row < 0:
            return super().keyPressEvent(e)
        if e.key() == Qt.Key.Key_Space:
            self.play_row(row)
        elif e.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            box = self.checkbox(row)
            if box.isEnabled():
                box.setChecked(not box.isChecked())
        else:
            super().keyPressEvent(e)


def main():
    app = QApplication(sys.argv[:1])
    theme.apply(app)
    w = Review()
    w.show()
    w.table.keyPressEvent = lambda e: (w.keyPressEvent(e) if e.key() in (
        Qt.Key.Key_Space, Qt.Key.Key_Return, Qt.Key.Key_Enter) else QTableWidget.keyPressEvent(w.table, e))
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
