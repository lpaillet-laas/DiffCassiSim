from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QStackedWidget, QListWidget, QListWidgetItem,
    QLabel, QLineEdit, QPushButton, QFormLayout, QFrame, QFileDialog, QMessageBox,
    QScrollArea, QSpinBox, QDoubleSpinBox, QSizePolicy, QGroupBox,
    QGridLayout, QDialog, QTableView, QDialogButtonBox, QProgressBar)
from PySide6.QtCore import Qt, Signal, Slot, QTimer, QAbstractTableModel, QModelIndex, QObject, QThread
from PySide6.QtGui import QFont
from pyvistaqt import QtInteractor

from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar

from GUI.strings import Keys, UI
from GUI.schemas import (
    CONFIG_SCHEMA, FIELD_SCHEMA, SUBDETAIL_SCHEMA,
    BEHAVIOR_A_TYPES, SUBDETAIL_VARIANTS,
)
from GUI.helpers import (
    recolor_toolbar_actions, create_widget_from_config, set_widget_value, get_widget_value,
    FixCheckWidget, DirPathWidget,
)


# ------------------------------------------
# Matplotlib toolbar (dark icons on white)
# ------------------------------------------
class CustomNavigationToolbar(NavigationToolbar):
    def __init__(self, canvas, parent):
        super().__init__(canvas, parent)
        self.setStyleSheet("""
            QToolBar { background: #ffffff; border: none; spacing: 4px; padding: 4px; }
            QToolButton { background: transparent; border: none; border-radius: 4px; padding: 5px; margin: 1px; }
            QToolButton:hover { background: #e3f2fd; }
            QToolButton:pressed { background: #bbdefb; }
            QToolButton:checked { background: #bbdefb; border: 1px solid #90caf9; }
            QToolButton:disabled { opacity: 0.4; }
        """)
        # Matplotlib may create actions lazily, so recolor on the next event loop tick
        QTimer.singleShot(0, lambda: recolor_toolbar_actions(self))


# ------------------------------------------
# Array editor (table model/view)
# ------------------------------------------
class ArraySliceModel(QAbstractTableModel):
    def __init__(self, data_2d: np.ndarray, headers=None, parent=None):
        super().__init__(parent)
        if data_2d.ndim == 1: data_2d = data_2d.reshape(-1, 1)
        self._data = data_2d.astype(float)
        self._headers = headers or [f"Val {i}" for i in range(self._data.shape[1])]

    def rowCount(self, parent=QModelIndex()): return self._data.shape[0]
    def columnCount(self, parent=QModelIndex()): return self._data.shape[1]

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role != Qt.DisplayRole: return None
        if orientation == Qt.Horizontal: return self._headers[section]
        return f"Idx {section}"

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid(): return None
        val = self._data[index.row(), index.column()]
        if role in (Qt.DisplayRole, Qt.EditRole): return f"{val:.6g}"
        if role == Qt.TextAlignmentRole: return Qt.AlignRight | Qt.AlignVCenter
        return None

    def setData(self, index, value, role=Qt.EditRole):
        if role != Qt.EditRole or not index.isValid(): return False
        try:
            self._data[index.row(), index.column()] = float(value)
            self.dataChanged.emit(index, index)
            return True
        except ValueError: return False

    def flags(self, index): return super().flags(index) | Qt.ItemIsEditable | Qt.ItemIsSelectable | Qt.ItemIsEnabled
    def get_array(self) -> np.ndarray: return self._data


class LargeArrayEditor(QWidget):
    def __init__(self, array_1d_or_2d: np.ndarray, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self); layout.setContentsMargins(0, 0, 0, 0)

        self.model = ArraySliceModel(array_1d_or_2d, headers=["Value"])
        self.view = QTableView()
        self.view.setModel(self.model)
        self.view.setAlternatingRowColors(True)
        self.view.setSelectionBehavior(QTableView.SelectRows)
        self.view.horizontalHeader().setStretchLastSection(True)
        self.view.verticalHeader().setDefaultSectionSize(22)
        self.view.setSortingEnabled(True)

        self.view.setStyleSheet("""
            QTableView {
                gridline-color: #d0d0d0; border: 1px solid #d0d0d0;
                background-color: white; alternate-background-color: #f5f5f5;
                selection-background-color: #bbdefb; selection-color: #000;
            }
            QTableView::item { border: none; padding: 2px 4px; }
            QHeaderView::section {
                background: #f5f5f5; border: none;
                border-right: 1px solid #d0d0d0; border-bottom: 1px solid #d0d0d0;
                padding: 4px; font-weight: bold;
            }
        """)
        layout.addWidget(self.view)

    def get_values(self) -> np.ndarray:
        return self.model.get_array().flatten()


# ------------------------------------------
# Distribution dialog (Profile R -> LO)
# ------------------------------------------
class DistributionDialog(QDialog):
    def __init__(self, a_size: int, parent=None):
        super().__init__(parent)
        self.setWindowTitle(UI.DIST_DLG_TITLE)
        self.resize(600, 500)
        self.setModal(True)

        self.a_size = a_size
        self.current_values = np.zeros(a_size, dtype=float)
        self.setup_ui()
        self.update_status(UI.MSG_DIST_STATUS_UNINIT)

    def setup_ui(self):
        main_layout = QVBoxLayout(self); main_layout.setSpacing(15)

        # Initialization (min/max + distribution law)
        grp_init = QGroupBox(UI.DIST_GRP_INIT)
        form = QFormLayout(grp_init); form.setSpacing(10)

        self.spn_min = QDoubleSpinBox(); self.spn_min.setRange(-1e9, 1e9); self.spn_min.setValue(100.0); self.spn_min.setDecimals(4)
        self.spn_min.setButtonSymbols(QSpinBox.ButtonSymbols.PlusMinus); self.spn_min.setFont(QFont("Segoe UI", 11))
        self.spn_max = QDoubleSpinBox(); self.spn_max.setRange(-1e9, 1e9); self.spn_max.setValue(1000.0); self.spn_max.setDecimals(4)
        self.spn_max.setButtonSymbols(QSpinBox.ButtonSymbols.PlusMinus); self.spn_max.setFont(QFont("Segoe UI", 11))
        
        form.addRow(UI.DIST_MIN, self.spn_min)
        form.addRow(UI.DIST_MAX, self.spn_max)

        btn_layout = QHBoxLayout()
        self.btn_linear = QPushButton(UI.DIST_BTN_LINEAR)
        self.btn_square = QPushButton(UI.DIST_BTN_SQUARE)
        self.btn_linear.setProperty("role", "primary")
        self.btn_square.setProperty("role", "primary")
        self.btn_linear.clicked.connect(lambda: self.apply_distribution('linear'))
        self.btn_square.clicked.connect(lambda: self.apply_distribution('square'))
        btn_layout.addWidget(self.btn_linear)
        btn_layout.addWidget(self.btn_square)
        form.addRow(UI.DLG_TYPE_LABEL, btn_layout)
        main_layout.addWidget(grp_init)

        # Value list editor
        grp_list = QGroupBox(UI.DIST_GRP_LIST)
        vlay = QVBoxLayout(grp_list)

        self.lbl_status = QLabel()
        self.lbl_status.setWordWrap(True)
        self.lbl_status.setStyleSheet("color: #666; font-style: italic; padding: 5px;")
        vlay.addWidget(self.lbl_status)

        self.editor = LargeArrayEditor(self.current_values)
        self.editor.setMinimumHeight(250)
        vlay.addWidget(self.editor, 1)

        btn_open_full = QPushButton(UI.DIST_BTN_FULLSCREEN)
        btn_open_full.setProperty("role", "secondary")
        btn_open_full.clicked.connect(self.open_fullscreen_editor)
        vlay.addWidget(btn_open_full)
        main_layout.addWidget(grp_list, 1)

        self.button_box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.button_box.accepted.connect(self.accept)
        self.button_box.rejected.connect(self.reject)
        main_layout.addWidget(self.button_box)

    def update_status(self, msg, color="#666", bold=False):
        style = f"color: {color}; padding: 5px;"
        if bold: style += " font-weight: bold;"
        self.lbl_status.setText(msg)
        self.lbl_status.setStyleSheet(style)

    def apply_distribution(self, law: str):
        mn, mx = self.spn_min.value(), self.spn_max.value()
        a = self.a_size

        if a <= 1: vals = np.full(a, mn)
        else:
            t = np.linspace(0, 1, a)
            if law == 'linear': vals = mn + (mx - mn) * t
            elif law == 'square': vals = mn + (mx - mn) * (t ** 2)
            else: vals = np.zeros(a)

        self.current_values = vals
        self.editor.model._data = vals.reshape(-1, 1)
        self.editor.model.layoutChanged.emit()
        self.update_status(UI.MSG_DIST_STATUS_INIT.format(law.capitalize(), mn, mx), "#2e7d32", True)

    def open_fullscreen_editor(self):
        dlg = QDialog(self)
        dlg.setWindowTitle(UI.DIST_FULLSCREEN_TITLE)
        dlg.resize(500, 700)
        lay = QVBoxLayout(dlg)
        editor = LargeArrayEditor(self.current_values)
        lay.addWidget(editor)
        btns = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        btns.accepted.connect(lambda: self.sync_from_editor(editor, dlg))
        btns.rejected.connect(dlg.reject)
        lay.addWidget(btns)
        dlg.exec()

    def sync_from_editor(self, editor, dlg):
        self.current_values = editor.get_values()
        self.editor.model._data = self.current_values.reshape(-1, 1)
        self.editor.model.layoutChanged.emit()
        dlg.accept()

    def get_result(self) -> np.ndarray:
        self.current_values = self.editor.get_values()
        return self.current_values


# ------------------------------------------
# Sub-item list (embedded in DetailPage)
# ------------------------------------------
class SubItemListWidget(QWidget):
    request_show_add_dialog = Signal()
    request_edit_sub = Signal(int)              # Behavior B
    request_edit_sub_behavior_a = Signal(int)   # Behavior A
    inline_name_changed = Signal(int, str)
    request_delete_sub = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.current_sub_items = []
        self.next_behavior_is_a = True
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.MinimumExpanding)
        self.setup_ui()

    def setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 10, 0, 0)
        layout.setSpacing(10)

        header = QHBoxLayout()
        lbl = QLabel(UI.SUBDETAIL_GROUP_TITLE)
        lbl.setFont(QFont("Segoe UI", 12, QFont.Weight.Bold))
        lbl.setStyleSheet("color: #444; padding-bottom: 4px; border-bottom: 1px solid #eee;")
        header.addWidget(lbl)
        header.addStretch()
        layout.addLayout(header)

        self.cards_layout = QVBoxLayout()
        self.cards_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.cards_layout.setSpacing(8)
        self.cards_layout.setContentsMargins(0, 10, 0, 0)
        layout.addLayout(self.cards_layout)

        self.btn_add = QPushButton()
        self.btn_add.setMinimumHeight(40)
        self.btn_add.setFont(QFont("Segoe UI", 10, QFont.Weight.DemiBold))
        self.btn_add.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_add.setProperty("role", "addItem")
        self.btn_add.clicked.connect(self.request_show_add_dialog.emit)
        layout.addWidget(self.btn_add)
        self.update_add_button_text()

    def update_add_button_text(self):
        if self.next_behavior_is_a:
            self.btn_add.setText(UI.SUBDETAIL_ADD_A)
            self.btn_add.setToolTip(UI.SUBDETAIL_ADD_A_TIP)
        else:
            self.btn_add.setText(UI.SUBDETAIL_ADD_B)
            self.btn_add.setToolTip(UI.SUBDETAIL_ADD_B_TIP)

    def set_next_behavior(self, is_behavior_a: bool):
        self.next_behavior_is_a = is_behavior_a
        self.update_add_button_text()

    def populate(self, sub_items_list):
        self.current_sub_items = sub_items_list
        while self.cards_layout.count():
            child = self.cards_layout.takeAt(0)
            if child.widget(): child.widget().deleteLater()

        total = len(sub_items_list)
        for idx, item in enumerate(sub_items_list):
            self.cards_layout.addWidget(self.create_sub_card(item, idx, total))
        self.cards_layout.addStretch(1)

    def create_sub_card(self, item_data, index, total_count):
        card = QFrame()
        card.setObjectName("subItemCard")

        behavior = item_data.get(Keys.ITM_BEHAVIOR, Keys.ITM_BEHAVIOR_B_LABEL)
        if behavior == Keys.ITM_BEHAVIOR_A_LABEL:
            card.setStyleSheet("QFrame#subItemCard { background: #e8f5e9; border: 1px solid #a5d6a7; border-radius: 6px; } QFrame#subItemCard:hover { border-color: #4caf50; background: #c8e6c9; }")
        else:
            card.setStyleSheet("QFrame#subItemCard { background: #e3f2fd; border: 1px solid #90caf9; border-radius: 6px; } QFrame#subItemCard:hover { border-color: #2196f3; background: #bbdefb; }")

        main_layout = QVBoxLayout(card)
        main_layout.setContentsMargins(12, 10, 12, 10)
        main_layout.setSpacing(6)

        # Name + delete
        top_layout = QHBoxLayout()
        name_edit = QLineEdit(item_data.get('name', 'Unnamed Sub-Item'))
        name_edit.setFont(QFont("Segoe UI", 12, QFont.Weight.Medium))
        name_edit.setFrame(False)
        name_edit.setObjectName("subNameEdit")
        name_edit.editingFinished.connect(
            lambda idx=index, le=name_edit: self.inline_name_changed.emit(idx, le.text())
        )
        top_layout.addWidget(name_edit, 1)

        # Only the last sub-item can be deleted, to keep the A/B alternation valid
        btn_del_sub = QPushButton(UI.SUBDETAIL_DELETE)
        btn_del_sub.setFixedHeight(28)
        btn_del_sub.setProperty("role", "danger")
        btn_del_sub.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_del_sub.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
        btn_del_sub.setVisible(index == total_count - 1)
        btn_del_sub.clicked.connect(lambda _, i=index: self.request_delete_sub.emit(i))
        top_layout.addWidget(btn_del_sub)
        main_layout.addLayout(top_layout)

        # Type + edit
        bottom_layout = QHBoxLayout()
        lbl_meta = QLabel(item_data.get('type', "Unknown"))
        lbl_meta.setTextFormat(Qt.TextFormat.RichText)
        lbl_meta.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        bottom_layout.addWidget(lbl_meta, 1)

        btn_edit = QPushButton(UI.SUBDETAIL_EDIT)
        btn_edit.setFixedWidth(70)
        btn_edit.setProperty("role", "secondary")
        btn_edit.setCursor(Qt.CursorShape.PointingHandCursor)
        if behavior == Keys.ITM_BEHAVIOR_A_LABEL:
            btn_edit.clicked.connect(lambda _, i=index: self.request_edit_sub_behavior_a.emit(i))
        else:
            btn_edit.clicked.connect(lambda _, i=index: self.request_edit_sub.emit(i))
        bottom_layout.addWidget(btn_edit)

        main_layout.addLayout(bottom_layout)
        return card


# ------------------------------------------
# Sub-detail type/variant selection dialog
# ------------------------------------------
class AddSubDetailDialog(QDialog):
    def __init__(self, behavior_mode, options_list, parent=None):
        """options_list: list of (key, label) tuples for behavior A, list of dicts for behavior B."""
        super().__init__(parent)
        self.behavior_mode = behavior_mode
        self.options_list = options_list

        if behavior_mode == Keys.ITM_BEHAVIOR_A_LABEL:
            self.setWindowTitle(UI.DLG_ADD_A_TITLE)
        else:
            self.setWindowTitle(UI.DLG_ADD_B_TITLE)

        self.setMinimumWidth(400)
        self.setMinimumHeight(400)
        self.setModal(True)
        self.setup_ui()

    def setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(10)

        is_a = self.behavior_mode == Keys.ITM_BEHAVIOR_A_LABEL
        lbl = QLabel(UI.DLG_SELECT_PROMPT.format(UI.DLG_TYPE_LABEL if is_a else UI.DLG_VARIANT_LABEL))
        lbl.setTextFormat(Qt.TextFormat.RichText)
        layout.addWidget(lbl)

        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText(UI.DLG_SEARCH_PLACEHOLDER)
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.textChanged.connect(self.filter_list)
        layout.addWidget(self.search_edit)

        self.list_widget = QListWidget()
        self.list_widget.setAlternatingRowColors(False)
        self.list_widget.setSelectionMode(QListWidget.SelectionMode.SingleSelection)
        self.populate_list(self.options_list)
        self.list_widget.itemDoubleClicked.connect(self.accept)
        layout.addWidget(self.list_widget)

        btn_box = QHBoxLayout()
        btn_box.addStretch()
        btn_cancel = QPushButton(UI.DLG_CANCEL_BTN)
        btn_cancel.setProperty("role", "secondary")
        btn_cancel.clicked.connect(self.reject)
        btn_ok = QPushButton(UI.DLG_SELECT_BTN)
        btn_ok.setProperty("role", "primary")
        btn_ok.clicked.connect(self.accept)
        btn_box.addWidget(btn_cancel)
        btn_box.addWidget(btn_ok)
        layout.addLayout(btn_box)

        self.search_edit.setFocus()

    def populate_list(self, options):
        self.list_widget.clear()
        if self.behavior_mode == Keys.ITM_BEHAVIOR_A_LABEL:
            for key, label in options:
                item = QListWidgetItem(label)
                item.setData(Qt.ItemDataRole.UserRole, {"label": label, "type": key})
                self.list_widget.addItem(item)
        else:
            for opt in options:
                item = QListWidgetItem(opt["label"])
                item.setData(Qt.ItemDataRole.UserRole, opt)
                self.list_widget.addItem(item)

    def select_item_by_label(self, label):
        label_lower = label.lower()
        for i in range(self.list_widget.count()):
            item = self.list_widget.item(i)
            if item.data(Qt.ItemDataRole.UserRole).get("label", "").lower() == label_lower:
                self.list_widget.setCurrentItem(item)
                self.list_widget.scrollToItem(item)
                break

    @Slot(str)
    def filter_list(self, text):
        text = text.lower().strip()
        for i in range(self.list_widget.count()):
            item = self.list_widget.item(i)
            lbl = item.data(Qt.ItemDataRole.UserRole).get("label", "").lower()
            item.setHidden(text not in lbl)
        if not text: return
        # Select the first visible match
        for i in range(self.list_widget.count()):
            item = self.list_widget.item(i)
            if not item.isHidden():
                self.list_widget.setCurrentItem(item)
                break

    def get_selection(self):
        item = self.list_widget.currentItem()
        if item: return item.data(Qt.ItemDataRole.UserRole)
        return None


# ------------------------------------------
# Detail page (parent item editor)
# ------------------------------------------
class DetailPage(QWidget):
    save_requested = Signal(dict, int)
    cancel_requested = Signal()
    request_open_sub_detail = Signal(dict, int, int, str)
    request_add_sub_detail = Signal(int)
    request_auto_commit = Signal(dict)
    auto_commit_done = Signal(bool, int)
    delete_requested = Signal(int)
    delete_sub_requested = Signal(int)

    def __init__(self, tooltip_map, parent=None):
        super().__init__(parent)
        self.tooltip_map = tooltip_map
        self.current_parent_index = -1
        self.current_parent_data = {}
        self.field_widgets = {}
        self.name_edit = None
        self.sub_list_widget = None
        self._is_new_parent_saved = False
        self.current_global_config = {}
        self.setup_ui()

        self.auto_commit_done.connect(self._on_auto_commit_done)
        self.sub_list_widget.request_show_add_dialog.connect(self.on_add_sub_detail_clicked)
        self.sub_list_widget.request_edit_sub.connect(self.on_sub_edit_requested)
        self.sub_list_widget.request_edit_sub_behavior_a.connect(self.on_edit_behavior_a)
        self.sub_list_widget.inline_name_changed.connect(self.on_sub_inline_rename)
        self.sub_list_widget.request_delete_sub.connect(self.delete_sub_requested.emit)

    def setup_ui(self):
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        scroll = QScrollArea()
        scroll.setObjectName("mainScroll")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        content_widget = QWidget()
        content_widget.setObjectName("contentWidget")
        self.content_layout = QVBoxLayout(content_widget)
        self.content_layout.setContentsMargins(30, 30, 30, 30)
        self.content_layout.setSpacing(0)
        scroll.setWidget(content_widget)
        main_layout.addWidget(scroll, 1)

        # Title
        title_block = QWidget(); title_block.setObjectName("titleBlock")
        title_layout = QVBoxLayout(title_block); title_layout.setContentsMargins(0, 0, 0, 0); title_layout.setSpacing(6)
        self.lbl_mode = QLabel(UI.DETAIL_TITLE_NEW)
        self.lbl_mode.setFont(QFont("Segoe UI", 13, QFont.Weight.Normal))
        title_layout.addWidget(self.lbl_mode)
        self.name_edit = QLineEdit()
        self.name_edit.setObjectName("nameEdit")
        self.name_edit.setFont(QFont("Segoe UI", 22, QFont.Weight.Medium))
        self.name_edit.setFrame(False)
        self.name_edit.setPlaceholderText(UI.DETAIL_NAME_PLACEHOLDER)
        title_layout.addWidget(self.name_edit)
        self.content_layout.addWidget(title_block)

        sep = QFrame(); sep.setObjectName("mainSep"); sep.setFrameShape(QFrame.Shape.HLine); sep.setFixedHeight(1)
        self.content_layout.addWidget(sep); self.content_layout.addSpacing(20)

        # Fields
        form_container = QWidget()
        self.form_layout = QFormLayout(form_container); self.form_layout.setSpacing(15)
        for key, config in FIELD_SCHEMA.items():
            widget = create_widget_from_config(config)
            widget.setObjectName(key)
            self.field_widgets[key] = widget
            lbl = QLabel(config.get("label", key))
            lbl.setFont(QFont("Segoe UI", 10, QFont.Weight.Medium))
            tip = self.tooltip_map.get(key, "")
            if tip: lbl.setToolTip(tip); widget.setToolTip(tip)
            self.form_layout.addRow(lbl, widget)
        self.content_layout.addWidget(form_container); self.content_layout.addSpacing(30)

        # Sub-details
        self.sub_list_widget = SubItemListWidget()
        self.content_layout.addWidget(self.sub_list_widget)
        self.content_layout.addStretch(1)

        # Button bar: delete on the left, cancel/save on the right
        btn_bar = QWidget()
        btn_bar.setObjectName("btnBar")
        btn_layout = QHBoxLayout(btn_bar)
        btn_layout.setContentsMargins(30, 15, 30, 15)

        self.btn_delete = QPushButton(UI.DETAIL_DELETE_ITEM)
        self.btn_delete.setProperty("role", "danger")
        self.btn_delete.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_delete.clicked.connect(self.on_delete_clicked)
        btn_layout.addWidget(self.btn_delete)
        btn_layout.addStretch()

        self.btn_cancel = QPushButton(UI.DETAIL_CANCEL)
        self.btn_cancel.setProperty("role", "secondary")
        self.btn_cancel.clicked.connect(self.cancel_requested.emit)

        self.btn_save = QPushButton(UI.DETAIL_SAVE_NEW)
        self.btn_save.setProperty("role", "primary")
        self.btn_save.clicked.connect(self.on_save_clicked)
        self.btn_save.setDefault(True)

        btn_layout.addWidget(self.btn_cancel)
        btn_layout.addWidget(self.btn_save)
        main_layout.addWidget(btn_bar)

    @Slot()
    def on_delete_clicked(self):
        self.delete_requested.emit(self.current_parent_index)

    # --- Sub-detail A/B alternation ---
    def _update_toggle_state(self):
        sub_list = self.current_parent_data.get("subdetails", [])
        # Next is A if the list is empty or the last one is B
        self.next_behavior_is_a = (not sub_list) or (
            sub_list[-1].get(Keys.ITM_BEHAVIOR, Keys.ITM_BEHAVIOR_B_LABEL) == Keys.ITM_BEHAVIOR_B_LABEL
        )
        self.sub_list_widget.set_next_behavior(self.next_behavior_is_a)

    @Slot()
    def on_add_sub_detail_clicked(self):
        self._update_toggle_state()
        if self.next_behavior_is_a:
            self.execute_behavior_a()
        else:
            self.execute_behavior_b()

    # --- Behavior A ---
    def execute_behavior_a(self):
        dialog = AddSubDetailDialog(Keys.ITM_BEHAVIOR_A_LABEL, BEHAVIOR_A_TYPES, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            selection = dialog.get_selection()
            if selection: self.create_simple_subdetail(selection)

    def create_simple_subdetail(self, selection):
        sub_list = self.current_parent_data.setdefault("subdetails", [])
        max_sid = max([s.get("id", 0) for s in sub_list], default=0)
        sub_list.append({
            "id": max_sid + 1,
            "name": selection["label"],
            "type": selection["type"],
            Keys.ITM_BEHAVIOR: Keys.ITM_BEHAVIOR_A_LABEL,
        })
        self.sub_list_widget.populate(sub_list)
        self._update_toggle_state()
        self.trigger_auto_commit()

    def _rollback_last_subdetail(self):
        if self.current_parent_data.get("subdetails"):
            self.current_parent_data["subdetails"].pop()
            self.sub_list_widget.populate(self.current_parent_data["subdetails"])
            self._update_toggle_state()

    def trigger_auto_commit(self):
        name_val = self.name_edit.text().strip()
        if not name_val:
            QMessageBox.warning(self, UI.MSG_VALIDATION_NAME_EMPTY, UI.MSG_SAVE_REQUIRED)
            self._rollback_last_subdetail()
            return
        data = {"name": name_val}
        for key, widget in self.field_widgets.items(): data[key] = get_widget_value(widget)
        data["subdetails"] = self.current_parent_data.get("subdetails", [])
        self.request_auto_commit.emit(data)

    @Slot(bool, int)
    def _on_auto_commit_done(self, success, new_index):
        if success:
            self.current_parent_index = new_index
            self._is_new_parent_saved = True
            self.lbl_mode.setText(UI.DETAIL_TITLE_EDIT.format(self.name_edit.text()))
            self.btn_save.setText(UI.DETAIL_SAVE_UPDATE)
        else:
            QMessageBox.critical(self, UI.MSG_SAVE_ERROR, UI.MSG_SAVE_FAILED.format("Auto-commit failed"))
            self._rollback_last_subdetail()

    # --- Behavior B ---
    def execute_behavior_b(self):
        options = [{"label": v["label"], "key": k} for k, v in SUBDETAIL_VARIANTS.items()]
        dialog = AddSubDetailDialog(Keys.ITM_BEHAVIOR_B_LABEL, options, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            selection = dialog.get_selection()
            if selection: self.open_variant_editor(selection["key"])

    def open_variant_editor(self, variant_key):
        variant_info = SUBDETAIL_VARIANTS[variant_key]
        empty_data = {"type": variant_info["type"], Keys.ITM_BEHAVIOR: Keys.ITM_BEHAVIOR_B_LABEL}
        for k, cfg in variant_info["schema"].items():
            if k == Keys.SUB_NAME or k in empty_data: continue
            if cfg['type'] in ('string', 'text'): empty_data[k] = ""
            elif cfg['type'] == 'int': empty_data[k] = cfg.get('min', 0)
            elif cfg['type'] == 'bool': empty_data[k] = False

        self.request_open_sub_detail.emit(empty_data, self.current_parent_index, -1, variant_key)

    # --- Sub-detail edits ---
    @Slot(int)
    def on_edit_behavior_a(self, sub_index):
        """Change the type (and name) of a behavior A sub-detail."""
        sub_items = self.current_parent_data.get("subdetails", [])
        if not (0 <= sub_index < len(sub_items)): return
        current_data = sub_items[sub_index]

        dialog = AddSubDetailDialog(Keys.ITM_BEHAVIOR_A_LABEL, BEHAVIOR_A_TYPES, self)
        if dialog.exec() != QDialog.DialogCode.Accepted: return
        selection = dialog.get_selection()
        if not selection: return

        if selection["label"] != current_data.get("name") or selection["type"] != current_data.get("type"):
            current_data["name"] = selection["label"]
            current_data["type"] = selection["type"]
            self.sub_list_widget.populate(sub_items)
        self.trigger_auto_commit()

    @Slot(int)
    def on_sub_edit_requested(self, sub_index):
        sub_items = self.current_parent_data.get("subdetails", [])
        if not (0 <= sub_index < len(sub_items)): return
        sub_data = deepcopy(sub_items[sub_index])
        variant_key = next(
            (k for k, v in SUBDETAIL_VARIANTS.items() if v["type"] == sub_data.get("type", "")), ""
        )
        self.request_open_sub_detail.emit(sub_data, self.current_parent_index, sub_index, variant_key)

    # --- Global configuration locks ---
    @Slot(dict)
    def set_global_config(self, config_dict):
        """Called by MainWindow when the config header changes."""
        self.current_global_config = config_dict
        self.apply_global_config_locks()

    def apply_global_config_locks(self):
        """Force and lock item fields that are fixed in the global config."""
        if not self.current_global_config or not self.field_widgets: return
        self._sync_field(Keys.ITM_DS, Keys.CFG_DS, is_vector=False)
        self._sync_field(Keys.ITM_FS, Keys.CFG_FS, is_vector=True)
        self._sync_field(Keys.ITM_PS, Keys.CFG_PS, is_vector=False)

    def _sync_field(self, item_key, config_key, is_vector=False):
        widget = self.field_widgets.get(item_key)
        if not widget: return

        cfg = self.current_global_config.get(config_key, {})
        values = cfg.get("values", [])
        locked = cfg.get("enabled", False) and bool(values)

        if locked:
            widget.blockSignals(True)
            if is_vector:
                widget.set_values(values)
            else:
                widget.setValue(float(values[0]))
            widget.blockSignals(False)
        # When unlocking, the current value is kept as-is
        self._set_widget_locked(widget, locked, is_vector)

    def _set_widget_locked(self, widget, locked: bool, is_vector: bool):
        """Give single and vector spin boxes the same read-only look when locked."""
        if is_vector and hasattr(widget, 'spins'):
            targets = widget.spins
        elif isinstance(widget, (QSpinBox, QDoubleSpinBox)):
            targets = [widget]
        else:
            return

        for s in targets:
            s.setReadOnly(locked)
            s.setEnabled(not locked)
            s.setButtonSymbols(QSpinBox.ButtonSymbols.NoButtons if locked else QSpinBox.ButtonSymbols.PlusMinus)
            s.setProperty("readonly", "true" if locked else "false")
            # Re-polish so the QSS [readonly] / :disabled rules apply
            s.style().unpolish(s)
            s.style().polish(s)

    # --- Actions ---
    @Slot()
    def on_save_clicked(self):
        name_val = self.name_edit.text().strip()
        if not name_val:
            QMessageBox.warning(self, UI.MSG_VALIDATION_NAME_EMPTY, UI.MSG_VALIDATION_NAME_EMPTY)
            self.name_edit.setFocus()
            return
        new_data = {"name": name_val}
        for key, widget in self.field_widgets.items(): new_data[key] = get_widget_value(widget)
        new_data["subdetails"] = self.current_parent_data.get("subdetails", [])
        self.save_requested.emit(new_data, self.current_parent_index)

    @Slot(int, str)
    def on_sub_inline_rename(self, sub_index, new_name):
        sub_items = self.current_parent_data.get("subdetails", [])
        if 0 <= sub_index < len(sub_items) and new_name.strip():
            sub_items[sub_index]["name"] = new_name.strip()

    def load_data(self, data_dict, parent_index):
        self.current_parent_index = parent_index
        self.current_parent_data = deepcopy(data_dict)
        self.current_parent_data.setdefault("subdetails", [])
        self._is_new_parent_saved = (parent_index != -1)

        if parent_index == -1:
            self.btn_delete.setVisible(False)
            main_win = self.window()
            next_num = len(main_win.items) + 1 if (main_win and hasattr(main_win, 'items')) else 1
            default_name = f"Detail {next_num}"
            self.current_parent_data["name"] = default_name
            self.lbl_mode.setText(UI.DETAIL_TITLE_NEW)
            self.name_edit.setText(default_name)
            self.name_edit.setFocus()
            self.btn_save.setText(UI.DETAIL_SAVE_NEW)
            for w in self.field_widgets.values():
                if not isinstance(w, QLineEdit):
                    set_widget_value(w, None)
        else:
            name_val = data_dict.get('name', f'Item #{parent_index}')
            self.lbl_mode.setText(UI.DETAIL_TITLE_EDIT.format(name_val))
            self.name_edit.setText(str(name_val))
            self.btn_save.setText(UI.DETAIL_SAVE_UPDATE)
            for key, widget in self.field_widgets.items():
                set_widget_value(widget, data_dict.get(key, None))

        self.apply_global_config_locks()
        self._update_toggle_state()
        self.sub_list_widget.populate(self.current_parent_data.get("subdetails", []))


# ------------------------------------------
# Sub-detail page (behavior B editor)
# ------------------------------------------
class SubDetailPage(QWidget):
    save_requested = Signal(dict, int, int)
    cancel_requested = Signal()
    delete_requested = Signal(int, int)

    def __init__(self, tooltip_map, parent=None):
        super().__init__(parent)
        self.tooltip_map = tooltip_map
        self.current_variant_key = None
        self.current_schema = SUBDETAIL_SCHEMA
        self.current_parent_idx = -1
        self.current_sub_idx = -1
        self.field_widgets = {}
        self.name_edit = None
        self.setup_ui()

    def setup_ui(self):
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        scroll = QScrollArea()
        scroll.setObjectName("mainScroll")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        content = QWidget()
        content.setObjectName("contentWidget")
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(30, 30, 30, 30)
        content_layout.setSpacing(0)

        # Title + change type button
        title_block = QWidget()
        title_block.setObjectName("titleBlock")
        title_layout = QHBoxLayout(title_block)
        title_layout.setContentsMargins(0, 0, 0, 0)
        title_layout.setSpacing(10)

        self.lbl_mode = QLabel(UI.SUB_EDIT_TITLE_NEW)
        self.lbl_mode.setFont(QFont("Segoe UI", 13, QFont.Weight.Normal))
        title_layout.addWidget(self.lbl_mode)
        title_layout.addStretch(1)

        self.btn_change_type = QPushButton(UI.SUB_EDIT_CHANGE_TYPE)
        self.btn_change_type.setProperty("role", "secondary")
        self.btn_change_type.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_change_type.setFixedHeight(32)
        self.btn_change_type.clicked.connect(self.on_change_type_clicked)
        title_layout.addWidget(self.btn_change_type)
        content_layout.addWidget(title_block)

        self.name_edit = QLineEdit()
        self.name_edit.setObjectName("nameEdit")
        self.name_edit.setFont(QFont("Segoe UI", 20, QFont.Weight.Medium))
        self.name_edit.setFrame(False)
        self.name_edit.setPlaceholderText(UI.SUB_EDIT_NAME_PLACEHOLDER)
        content_layout.addWidget(self.name_edit)

        sep = QFrame()
        sep.setObjectName("mainSep")
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setFixedHeight(1)
        content_layout.addWidget(sep)
        content_layout.addSpacing(20)

        # Fields (rebuilt for each variant)
        form_container = QWidget()
        self.form_layout = QFormLayout(form_container)
        self.form_layout.setSpacing(15)
        content_layout.addWidget(form_container)
        content_layout.addStretch(1)

        scroll.setWidget(content)
        main_layout.addWidget(scroll, 1)

        # Button bar
        # No delete button here: deleting a B sub-detail could leave two A's next to each other
        btn_bar = QWidget()
        btn_bar.setObjectName("btnBar")
        btn_layout = QHBoxLayout(btn_bar)
        btn_layout.setContentsMargins(30, 15, 30, 15)
        btn_layout.addStretch()

        btn_cancel = QPushButton(UI.DLG_CANCEL_BTN)
        btn_cancel.setProperty("role", "secondary")
        btn_cancel.clicked.connect(self.cancel_requested.emit)

        btn_save = QPushButton(UI.SUB_EDIT_SAVE)
        btn_save.setProperty("role", "primary")
        btn_save.clicked.connect(self.on_save)
        btn_save.setDefault(True)

        btn_layout.addWidget(btn_cancel)
        btn_layout.addWidget(btn_save)
        main_layout.addWidget(btn_bar)

        self.rebuild_form()

    def rebuild_form(self):
        while self.form_layout.rowCount() > 0:
            self.form_layout.removeRow(0)
        self.field_widgets.clear()

        for key, config in self.current_schema.items():
            if key == Keys.SUB_NAME: continue
            widget = create_widget_from_config(config)
            widget.setObjectName(key)
            self.field_widgets[key] = widget
            lbl = QLabel(config.get("label", key))
            lbl.setObjectName("fieldLabel")
            lbl.setFont(QFont("Segoe UI", 10, QFont.Weight.Medium))
            tip = self.tooltip_map.get(key, "")
            if tip: lbl.setToolTip(tip); widget.setToolTip(tip)
            self.form_layout.addRow(lbl, widget)

    def load_data(self, data_dict, parent_idx, sub_idx, variant_key=""):
        self.current_parent_idx = parent_idx
        self.current_sub_idx = sub_idx

        self.current_variant_key = variant_key or self.find_variant_key_by_type(data_dict.get("type", ""))
        if self.current_variant_key:
            self.current_schema = SUBDETAIL_VARIANTS[self.current_variant_key]["schema"]
        else:
            self.current_schema = SUBDETAIL_SCHEMA
        self.rebuild_form()

        if sub_idx == -1:
            self.lbl_mode.setText(UI.SUB_EDIT_TITLE_NEW)
            if self.current_variant_key in SUBDETAIL_VARIANTS:
                default_name = SUBDETAIL_VARIANTS[self.current_variant_key]["label"]
            else:
                default_name = self.current_variant_key or "New Sub-Detail"
            self.name_edit.setText(default_name)
            self.name_edit.setFocus()
            for w in self.field_widgets.values(): set_widget_value(w, None)
        else:
            self.lbl_mode.setText(UI.SUB_EDIT_TITLE_EDIT)
            self.name_edit.setText(data_dict.get("name", ""))
            for k, w in self.field_widgets.items():
                set_widget_value(w, data_dict.get(k))

    def find_variant_key_by_type(self, type_str):
        for key, info in SUBDETAIL_VARIANTS.items():
            if info.get("type") == type_str: return key
        return None

    @Slot()
    def on_change_type_clicked(self):
        options = [{"label": v["label"], "key": k} for k, v in SUBDETAIL_VARIANTS.items()]
        dialog = AddSubDetailDialog(Keys.ITM_BEHAVIOR_B_LABEL, options, self)
        if self.current_variant_key:
            dialog.select_item_by_label(SUBDETAIL_VARIANTS[self.current_variant_key]["label"])

        if dialog.exec() == QDialog.DialogCode.Accepted:
            selection = dialog.get_selection()
            if selection: self.switch_to_variant(selection["key"])

    def switch_to_variant(self, new_variant_key):
        current_name = self.name_edit.text()
        prev_key = self.current_variant_key
        # Only replace the name if the user kept the previous variant's default label
        was_default_name = prev_key and current_name == SUBDETAIL_VARIANTS[prev_key]["label"]

        self.current_variant_key = new_variant_key
        self.current_schema = SUBDETAIL_VARIANTS[new_variant_key]["schema"]
        self.rebuild_form()

        if was_default_name:
            self.name_edit.setText(SUBDETAIL_VARIANTS[new_variant_key]["label"])
        else:
            self.name_edit.setText(current_name)

    def on_save(self):
        name = self.name_edit.text().strip()
        if not name:
            QMessageBox.warning(self, UI.MSG_VALIDATION_SUB_NAME_EMPTY, UI.MSG_VALIDATION_SUB_NAME_EMPTY)
            return

        data = {"name": name}
        for k, w in self.field_widgets.items(): data[k] = get_widget_value(w)
        if self.current_variant_key:
            data["type"] = SUBDETAIL_VARIANTS[self.current_variant_key]["type"]
        data[Keys.ITM_BEHAVIOR] = Keys.ITM_BEHAVIOR_B_LABEL

        self.save_requested.emit(data, self.current_parent_idx, self.current_sub_idx)


# ------------------------------------------
# Global configuration header
# ------------------------------------------
class ConfigHeaderWidget(QWidget):
    config_changed = Signal(dict)

    def __init__(self, current_config, tooltip_map, parent=None):
        super().__init__(parent)
        self.tooltip_map = tooltip_map
        self.widgets = {}
        self.current_config = deepcopy(current_config)
        self.setup_ui()
        self.load_config(self.current_config)

    def setup_ui(self):
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(10)

        group = QGroupBox(UI.CONFIG_GROUP_TITLE)
        group.setFont(QFont("Segoe UI", 10, QFont.Weight.Bold))
        group_layout = QVBoxLayout(group)
        group_layout.setContentsMargins(15, 15, 15, 15)
        group_layout.setSpacing(10)

        # Two label/widget pairs per row
        grid = QGridLayout()
        grid.setHorizontalSpacing(20)
        grid.setVerticalSpacing(10)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(3, 1)

        row, col = 0, 0
        for key, config in CONFIG_SCHEMA.items():
            widget = create_widget_from_config(config)
            self.widgets[key] = widget

            lbl = QLabel(config.get("label", key))
            lbl.setFont(QFont("Segoe UI", 9, QFont.Weight.Medium))
            lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

            tip = self.tooltip_map.get(key, "")
            if tip:
                lbl.setToolTip(tip)
                widget.setToolTip(tip)
                # Composite widgets need the tooltip on their children too
                if isinstance(widget, FixCheckWidget):
                    widget.chk.setToolTip(tip)
                    for s in widget.spins: s.setToolTip(tip)
                elif isinstance(widget, DirPathWidget):
                    widget.line_edit.setToolTip(tip)

            self.connect_widget_signals(widget, config)

            grid.addWidget(lbl, row, col * 2)
            grid.addWidget(widget, row, col * 2 + 1)
            col += 1
            if col >= 2: col = 0; row += 1

        group_layout.addLayout(grid)
        main_layout.addWidget(group)

    def connect_widget_signals(self, widget, config):
        w_type = config.get("type")
        if w_type == "fixcheck":
            widget.chk.stateChanged.connect(self.emit_change)
            for s in widget.spins: s.valueChanged.connect(self.emit_change)
        elif w_type == "bool": widget.stateChanged.connect(self.emit_change)
        elif w_type == "float": widget.valueChanged.connect(self.emit_change)
        elif w_type == "device_combo": widget.currentTextChanged.connect(self.emit_change)
        elif w_type == "dir_path": widget.currentChanged.connect(self.emit_change)

    def emit_change(self):
        self.config_changed.emit(self.get_config())

    def load_config(self, config_dict):
        self.current_config = deepcopy(config_dict)
        self.blockSignals(True)
        for key, widget in self.widgets.items():
            set_widget_value(widget, self.current_config.get(key))
        self.blockSignals(False)

    def get_config(self):
        return {key: get_widget_value(widget) for key, widget in self.widgets.items()}


# ------------------------------------------
# List page (main item list)
# ------------------------------------------
class ListPage(QWidget):
    request_edit = Signal(int)
    request_add = Signal()
    inline_name_changed = Signal(int, str)
    config_changed = Signal(dict)
    request_delete = Signal(int)
    request_import = Signal(str)

    def __init__(self, current_config, tooltip_map, parent=None):
        super().__init__(parent)
        self.tooltip_map = tooltip_map
        self.setup_ui(current_config)

    def setup_ui(self, current_config):
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(20, 20, 20, 20)
        main_layout.setSpacing(15)

        self.config_header = ConfigHeaderWidget(current_config, self.tooltip_map)
        self.config_header.config_changed.connect(self.config_changed.emit)
        main_layout.addWidget(self.config_header)

        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setStyleSheet("color: #e0e0e0; background: #e0e0e0; max-height: 1px; border: none;")
        sep.setFixedHeight(1)
        main_layout.addWidget(sep)

        header_layout = QHBoxLayout()
        title = QLabel(UI.LIST_TITLE)
        title.setObjectName("pageTitle")
        header_layout.addWidget(title)
        header_layout.addStretch()
        main_layout.addLayout(header_layout)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.container = QWidget()
        self.btn_layout = QVBoxLayout(self.container)
        self.btn_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.btn_layout.setSpacing(10)
        scroll.setWidget(self.container)
        main_layout.addWidget(scroll, 1)

    def populate(self, items_list):
        while self.btn_layout.count():
            child = self.btn_layout.takeAt(0)
            if child.widget(): child.widget().deleteLater()

        for idx, item in enumerate(items_list):
            self.btn_layout.addWidget(self.create_item_card(item, idx))

        # Add / import buttons (9:1 width ratio)
        btn_row = QWidget()
        btn_row_layout = QHBoxLayout(btn_row)
        btn_row_layout.setContentsMargins(0, 0, 0, 0)
        btn_row_layout.setSpacing(10)

        add_btn = QPushButton(UI.LIST_ADD_BTN)
        add_btn.setMinimumHeight(50)
        add_btn.setFont(QFont("Segoe UI", 11, QFont.Weight.DemiBold))
        add_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        add_btn.setProperty("role", "addItem")
        add_btn.clicked.connect(self.request_add.emit)
        btn_row_layout.addWidget(add_btn, 9)

        import_btn = QPushButton(UI.LIST_IMPORT_BTN)
        import_btn.setMinimumHeight(50)
        import_btn.setFont(QFont("Segoe UI", 11, QFont.Weight.DemiBold))
        import_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        import_btn.setProperty("role", "primary")
        import_btn.clicked.connect(self.on_import_clicked)
        btn_row_layout.addWidget(import_btn, 1)

        self.btn_layout.addWidget(btn_row)
        self.btn_layout.addStretch(1)

    def create_item_card(self, item_data, index):
        card = QFrame()
        card.setObjectName("itemCard")
        main_layout = QVBoxLayout(card)
        main_layout.setContentsMargins(15, 12, 15, 12)
        main_layout.setSpacing(8)

        name_edit = QLineEdit(item_data.get('name', 'Untitled'))
        name_edit.setFont(QFont("Segoe UI", 14, QFont.Weight.Medium))
        name_edit.setFrame(False)
        name_edit.setObjectName("nameEdit")
        name_edit.editingFinished.connect(
            lambda idx=index, le=name_edit: self.inline_name_changed.emit(idx, le.text())
        )
        main_layout.addWidget(name_edit)

        bottom_layout = QHBoxLayout()
        sub_count = 0
        subs = item_data.get('subdetails', [])
        for sub in subs:
            if sub.get('subtype', 'Material') == 'Surface':
                sub_count +=1
        meta_text = (f"<span>{sub_count} Surfaces</span> ")

        lbl_meta = QLabel(meta_text)
        lbl_meta.setTextFormat(Qt.TextFormat.RichText)
        lbl_meta.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        bottom_layout.addWidget(lbl_meta, 1)

        btn_edit = QPushButton(UI.CARD_EDIT)
        btn_edit.setFixedWidth(80)
        btn_edit.setProperty("role", "secondary")
        btn_edit.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_edit.clicked.connect(lambda _, i=index: self.request_edit.emit(i))
        bottom_layout.addWidget(btn_edit)

        btn_del = QPushButton(UI.CARD_DELETE)
        btn_del.setFixedWidth(90)
        btn_del.setProperty("role", "danger")
        btn_del.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_del.clicked.connect(lambda _, i=index: self.request_delete.emit(i))
        bottom_layout.addWidget(btn_del)

        main_layout.addLayout(bottom_layout)
        return card

    @Slot()
    def on_import_clicked(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Import Optical Element from .zmx", "", "Zmax element file (*.zmx);;All Files (*)"
        )
        if path: self.request_import.emit(path)


# ------------------------------------------
# Home page
# ------------------------------------------
class HomePage(QWidget):
    open_file_requested = Signal()
    create_new_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setup_ui()

    def setup_ui(self):
        layout = QHBoxLayout(self)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.setSpacing(30)

        btn_open = QPushButton(UI.HOME_OPEN_FILE)
        btn_open.setFixedWidth(350)
        btn_open.setMinimumHeight(60)
        btn_open.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_open.setProperty("role", "success")
        btn_open.clicked.connect(self.open_file_requested.emit)
        layout.addWidget(btn_open, alignment=Qt.AlignmentFlag.AlignCenter)

        btn_create = QPushButton(UI.HOME_CREATE_NEW)
        btn_create.setFixedWidth(350)
        btn_create.setMinimumHeight(60)
        btn_create.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_create.setProperty("role", "success")
        btn_create.clicked.connect(self.create_new_requested.emit)
        layout.addWidget(btn_create, alignment=Qt.AlignmentFlag.AlignCenter)


# ------------------------------------------
# Profile page (2D matplotlib / 3D PyVista)
# ------------------------------------------
class ProfilePage(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.show_2d = True
        self.plotter = None
        self.pv_initialized = False
        self.system = None
        self.setup_ui()

    def setup_ui(self):
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(15, 15, 15, 15)
        main_layout.setSpacing(15)

        # Left: controls
        controls = QWidget()
        controls.setFixedWidth(280)
        controls.setObjectName("controlsPanel")
        cl = QVBoxLayout(controls)
        cl.setContentsMargins(15, 15, 15, 15)
        cl.setSpacing(10)

        title = QLabel(UI.PROFILE_PARAMS_TITLE)
        title.setFont(QFont("Segoe UI", 14, QFont.Weight.Bold))
        cl.addWidget(title)

        form = QFormLayout()
        form.setSpacing(12)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)

        self.spn_x = QDoubleSpinBox(); self.spn_x.setRange(-1000, 1000); self.spn_x.setValue(0.0); self.spn_x.setDecimals(3); self.spn_x.setSingleStep(0.1)
        self.spn_x.setButtonSymbols(QSpinBox.ButtonSymbols.PlusMinus); self.spn_x.setFont(QFont("Segoe UI", 11))
        self.spn_x.valueChanged.connect(self.on_params_changed)
        form.addRow(UI.PROFILE_PARAM_X + ":", self.spn_x)

        self.spn_y = QDoubleSpinBox(); self.spn_y.setRange(-1000, 1000); self.spn_y.setValue(0.0); self.spn_y.setDecimals(3); self.spn_y.setSingleStep(0.1)
        self.spn_y.setButtonSymbols(QSpinBox.ButtonSymbols.PlusMinus); self.spn_y.setFont(QFont("Segoe UI", 11))
        self.spn_y.valueChanged.connect(self.on_params_changed)
        form.addRow(UI.PROFILE_PARAM_Y + ":", self.spn_y)

        self.spn_z = QDoubleSpinBox(); self.spn_z.setRange(1, 10000); self.spn_z.setValue(400); self.spn_z.setDecimals(3); self.spn_z.setSingleStep(0.1)
        self.spn_z.setButtonSymbols(QSpinBox.ButtonSymbols.PlusMinus); self.spn_z.setFont(QFont("Segoe UI", 11))
        self.spn_z.valueChanged.connect(self.on_params_changed)
        form.addRow(UI.PROFILE_PARAM_Z + ":", self.spn_z)

        self.spn_n = QSpinBox(); self.spn_n.setRange(2, 40); self.spn_n.setValue(2); self.spn_n.setSingleStep(1)
        self.spn_n.setButtonSymbols(QSpinBox.ButtonSymbols.PlusMinus); self.spn_n.setFont(QFont("Segoe UI", 11))
        self.spn_n.valueChanged.connect(self.on_params_changed)
        self.spn_n.setToolTip(UI.PROFILE_PARAM_N_TIP)
        form.addRow(UI.PROFILE_PARAM_N + ":", self.spn_n)
        
        self.spn_num_ap = QDoubleSpinBox(); self.spn_num_ap.setRange(0.0001, np.pi/4); self.spn_num_ap.setValue(0.05); self.spn_num_ap.setDecimals(4)
        self.spn_num_ap.setSingleStep(0.01)
        self.spn_num_ap.setButtonSymbols(QSpinBox.ButtonSymbols.PlusMinus); self.spn_num_ap.setFont(QFont("Segoe UI", 11))
        self.spn_num_ap.valueChanged.connect(self.on_params_changed)
        self.spn_num_ap.setToolTip(UI.PROFILE_PARAM_NUM_AP_TIP)
        form.addRow(UI.PROFILE_PARAM_NUM_AP + ":", self.spn_num_ap)

        cl.addLayout(form)
        cl.addSpacing(20)

        toggle_lbl = QLabel(UI.PROFILE_VIEW_MODE)
        toggle_lbl.setFont(QFont("Segoe UI", 10, QFont.Weight.Medium))
        cl.addWidget(toggle_lbl)

        self.btn_toggle = QPushButton(UI.PROFILE_BTN_2D)
        self.btn_toggle.setCheckable(True)
        self.btn_toggle.setChecked(True)
        self.btn_toggle.setFixedHeight(36)
        self.btn_toggle.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_toggle.setProperty("role", "secondary")
        self.btn_toggle.toggled.connect(self.on_toggle_changed)
        cl.addWidget(self.btn_toggle)

        cl.addStretch(1)
        main_layout.addWidget(controls)

        # Right: stacked 2D / 3D views
        self.stack = QStackedWidget()
        main_layout.addWidget(self.stack, 1)

        # Page 0: matplotlib
        self.mpl_widget = QWidget()
        mpl_layout = QVBoxLayout(self.mpl_widget)
        mpl_layout.setContentsMargins(0, 0, 0, 0)
        mpl_layout.setSpacing(0)

        self.figure = Figure(figsize=(6, 5), dpi=100, facecolor='white')
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self.mpl_toolbar = CustomNavigationToolbar(self.canvas, self)
        mpl_layout.addWidget(self.mpl_toolbar)
        mpl_layout.addWidget(self.canvas, 1)
        self.stack.addWidget(self.mpl_widget)

        # Page 1: PyVista (created lazily on first switch to 3D)
        self.pv_page = QWidget()
        self.pv_layout = QVBoxLayout(self.pv_page)
        self.pv_layout.setContentsMargins(0, 0, 0, 0)

        self.pv_placeholder = QLabel("Initializing 3D Engine...")
        self.pv_placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.pv_placeholder.setStyleSheet("color: #888; font-size: 14px; background: white;")
        self.pv_layout.addWidget(self.pv_placeholder)
        self.stack.addWidget(self.pv_page)

        self.draw_mpl_plot()

    @Slot()
    def on_params_changed(self): self.redraw_current()

    @Slot(bool)
    def on_toggle_changed(self, checked: bool):
        self.show_2d = checked
        self.btn_toggle.setText(UI.PROFILE_BTN_2D if checked else UI.PROFILE_BTN_3D)
        self.stack.setCurrentIndex(0 if checked else 1)
        if not checked and not self.pv_initialized: self.initialize_pyvista()
        self.redraw_current()

    def get_params(self):
        return {"x": self.spn_x.value(), "y": self.spn_y.value(), "z": self.spn_z.value(), "n": self.spn_n.value(), "num_ap" : self.spn_num_ap.value()}

    def redraw_current(self):
        if self.show_2d: self.draw_mpl_plot()
        elif self.pv_initialized: self.draw_pv_plot()

    def draw_mpl_plot(self):
        p = self.get_params()
        x, y, w, n, num_ap = p["x"], p["y"], p["z"], p["n"], p["num_ap"]
        self.figure.clear()
        if self.system is not None:
            fig, ax = self.system.compare_wavelength_trace(n, [torch.tensor([x, y])], num_ap*180/np.pi, [w], show=False, fig=self.figure)
            ax.set_title(UI.PROFILE_INITIALIZED_PLOT_TITLE.format(n), fontsize=12, fontweight='bold')
        else:
            ax = self.figure.add_subplot(111)
            ax.set_title(UI.PROFILE_PLOT_TITLE.format(n), fontsize=12, fontweight='bold')
            ax.grid(True, linestyle=':', alpha=0.6)
        self.figure.tight_layout()
        self.canvas.draw_idle()

    def initialize_pyvista(self):
        try:
            self.plotter = QtInteractor(self.pv_page, auto_update=False)
            self.plotter.set_background("white")
            self.plotter.enable_trackball_style()
            self.pv_layout.removeWidget(self.pv_placeholder)
            self.pv_placeholder.deleteLater()
            self.pv_layout.addWidget(self.plotter.interactor)
            self.pv_initialized = True
            self.draw_pv_plot()
        except Exception as e:
            self.pv_placeholder.setText(f"PyVista Init Failed:\n{e}")
            print(f"[PyVista Error] {e}")

    def draw_pv_plot(self):
        if not self.plotter: return
        p = self.get_params()
        x, y, w, n, num_ap = p["x"], p["y"], p["z"], p["n"], p["num_ap"]
        self.plotter.clear()

        if self.system is not None:
            self.system.plot_setup3D(show=False, plotter=self.plotter)
            self.system.compare_wavelength_trace_3D(n, [torch.tensor([x, y])], num_ap*180/np.pi, [w], plotter=self.plotter, show=False)

        self.plotter.show_axes()
        self.plotter.show_bounds(grid='back', location='outer', color='gray')
        self.plotter.reset_camera()
        self.plotter.render()

    def closeEvent(self, event):
        if self.plotter:
            try: self.plotter.close()
            except Exception: pass
        super().closeEvent(event)


# ------------------------------------------
# Profile S page (PSF)
# ------------------------------------------
class ProfileSPage(QWidget):
    DEFAULTS = {UI.PROFILE_S_X: 0.0, UI.PROFILE_S_Y: 0.0, UI.PROFILE_S_W: 400.0, UI.PROFILE_S_NUM_AP: 0.05}

    def __init__(self, parent=None):
        super().__init__(parent)
        self.system = None
        self.setup_ui()
        self.draw_plot()

    def setup_ui(self):
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(20, 20, 20, 20)
        main_layout.setSpacing(20)

        controls = QWidget()
        controls.setFixedWidth(280)
        controls.setObjectName("controlsPanel")
        cl = QVBoxLayout(controls)
        cl.setContentsMargins(15, 15, 15, 15)
        cl.setSpacing(15)

        title = QLabel(UI.PROFILE_S_TITLE)
        title.setFont(QFont("Segoe UI", 14, QFont.Weight.Bold))
        cl.addWidget(title)

        # name: (min, max, step, decimals)
        param_ranges = {UI.PROFILE_S_X: (-10000, 10000, 0.5, 2), UI.PROFILE_S_Y: (-10000, 10000, 0.5, 2), UI.PROFILE_S_W: (1, 1000000, 0.5, 2), UI.PROFILE_S_NUM_AP: (0.0001, np.pi/4, 0.01, 4)}
        self.param_widgets = {}
        for name, (min_v, max_v, step, decimals) in param_ranges.items():
            row = QWidget(); rl = QHBoxLayout(row); rl.setContentsMargins(0, 0, 0, 0); rl.setSpacing(8)
            lbl = QLabel(f"{name}:"); lbl.setFont(QFont("Segoe UI", 11, QFont.Weight.Medium)); lbl.setFixedWidth(170)
            spin = QDoubleSpinBox(); spin.setRange(min_v, max_v); spin.setValue(self.DEFAULTS[name]); spin.setSingleStep(step); spin.setDecimals(decimals)
            spin.setButtonSymbols(QSpinBox.ButtonSymbols.PlusMinus); spin.setFont(QFont("Segoe UI", 11))
            if name == UI.PROFILE_S_NUM_AP:
                spin.setToolTip(UI.PROFILE_S_NUM_AP_TIP)
            spin.valueChanged.connect(self.draw_plot)
            rl.addWidget(lbl); rl.addWidget(spin, 1); cl.addWidget(row)
            self.param_widgets[name] = spin

        cl.addStretch(1)
        btn_reset = QPushButton(UI.PROFILE_RESET)
        btn_reset.setProperty("role", "secondary"); btn_reset.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_reset.clicked.connect(self.reset_defaults)
        cl.addWidget(btn_reset)
        main_layout.addWidget(controls)

        plot_container = QWidget(); plot_container.setObjectName("plotContainer")
        pl = QVBoxLayout(plot_container)
        pl.setContentsMargins(0, 0, 0, 0)
        pl.setSpacing(0)

        self.figure = Figure(figsize=(6, 5), dpi=100, facecolor='white')
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.toolbar = CustomNavigationToolbar(self.canvas, self)

        pl.addWidget(self.toolbar)
        pl.addWidget(self.canvas, 1)
        main_layout.addWidget(plot_container, 1)

    def get_params(self):
        return {k: w.value() for k, w in self.param_widgets.items()}

    def reset_defaults(self):
        for k, v in self.DEFAULTS.items(): self.param_widgets[k].setValue(v)

    def draw_plot(self):
        p = self.get_params()
        x, y, w, num_ap = p[UI.PROFILE_S_X], p[UI.PROFILE_S_Y], p[UI.PROFILE_S_W], p[UI.PROFILE_S_NUM_AP]
        self.figure.clear()

        if self.system is not None:
            self.system.plot_psf(58, torch.tensor([x, y]), num_ap*180/np.pi, w, show_rays=False, show_res=False, show=False, fig=self.figure)
        else:
            ax = self.figure.add_subplot(111)
            ax.set_title(UI.PROFILE_S_PLOT_TITLE, fontsize=12, fontweight='bold')
        self.figure.tight_layout()
        self.canvas.draw_idle()


# ------------------------------------------
# Profile R page (load texture -> Wavelength values -> render)
# ------------------------------------------
class RenderWorker(QObject):
    """Runs system.render() off the GUI thread so the UI stays responsive."""
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, system, wavelengths, texture, nray, num_ap):
        super().__init__()
        self.system = system
        self.wavelengths = wavelengths
        self.texture = texture
        self.nray = nray
        self.num_ap = num_ap

    @Slot()
    def run(self):
        try:
            image = self.system.render(wavelengths=self.wavelengths, nb_rays=self.nray, z0=None,
                                       texture=self.texture, numerical_aperture=self.num_ap, plot=False)
            self.done.emit(image.sum(-1).flip(0))
        except Exception as e:
            self.failed.emit(str(e))

class ProfileRPage(QWidget):
    loValuesGenerated = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.file_path_t = None
        self.array_t = None
        self.generated_values = None
        self.system = None
        self._render_thread = None
        self._render_worker = None
        self.setup_ui()

    def setup_ui(self):
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(15, 15, 15, 15)
        main_layout.setSpacing(15)

        # Left: controls
        left_panel = QWidget()
        left_panel.setFixedWidth(380)
        left_panel.setObjectName("leftPanel")
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(15)
        left_layout.setAlignment(Qt.AlignmentFlag.AlignTop)

        title = QLabel(UI.PROFILE_R_TITLE)
        title.setFont(QFont("Segoe UI", 16, QFont.Weight.Bold))
        left_layout.addWidget(title)

        # Step 1: file selection
        file_group = QGroupBox(UI.PROFILE_R_STEP1)
        file_group.setFont(QFont("Segoe UI", 10, QFont.Weight.Medium))
        fl = QVBoxLayout(file_group); fl.setSpacing(8)

        self.lbl_file = QLabel(UI.MSG_NO_FILE_SELECTED)
        self.lbl_file.setStyleSheet("color: #888; font-style: italic;")
        self.lbl_file.setWordWrap(True)
        self.lbl_file.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)

        self.btn_browse = QPushButton(UI.PROFILE_R_BROWSE)
        self.btn_browse.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_browse.clicked.connect(self.browse_file)

        fl.addWidget(self.lbl_file); fl.addWidget(self.btn_browse)
        left_layout.addWidget(file_group)
        
        # Step 2: LO values
        self.btn_lo = QPushButton(UI.PROFILE_R_BTN_LO)
        self.btn_lo.setFixedHeight(48)
        self.btn_lo.setFont(QFont("Segoe UI", 12, QFont.Weight.DemiBold))
        self.btn_lo.setProperty("role", "success")
        self.btn_lo.setEnabled(False)
        self.btn_lo.clicked.connect(self.open_lo_dialog)
        left_layout.addWidget(self.btn_lo)
        
        form = QFormLayout()
        form.setSpacing(12)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        
        # Step 2.5: Number of rays and numerical aperture
        self.spn_nr = QSpinBox(); self.spn_nr.setRange(1, 1000); self.spn_nr.setValue(20); self.spn_nr.setSingleStep(1)
        self.spn_nr.setButtonSymbols(QSpinBox.ButtonSymbols.PlusMinus); self.spn_nr.setFont(QFont("Segoe UI", 11))
        self.spn_nr.setToolTip(UI.PROFILE_R_PARAM_NR_TIP)
        form.addRow(UI.PROFILE_R_PARAM_NR + ":", self.spn_nr)
        
        self.spn_num_ap = QDoubleSpinBox(); self.spn_num_ap.setRange(0.0001, np.pi/4); self.spn_num_ap.setValue(0.05); self.spn_num_ap.setDecimals(4)
        self.spn_num_ap.setSingleStep(0.01)
        self.spn_num_ap.setButtonSymbols(QSpinBox.ButtonSymbols.PlusMinus); self.spn_num_ap.setFont(QFont("Segoe UI", 11))
        self.spn_num_ap.setToolTip(UI.PROFILE_R_PARAM_NUMAP_TIP)
        form.addRow(UI.PROFILE_R_PARAM_NUMAP + ":", self.spn_num_ap)

        left_layout.addLayout(form)
        
        # Step 3: render
        self.btn_launch = QPushButton(UI.PROFILE_R_BTN_LAUNCH)
        self.btn_launch.setFixedHeight(48)
        self.btn_launch.setFont(QFont("Segoe UI", 12, QFont.Weight.DemiBold))
        self.btn_launch.setProperty("role", "primary")
        self.btn_launch.setEnabled(False)
        self.btn_launch.clicked.connect(self.launch_plot)
        left_layout.addWidget(self.btn_launch)

        # Preview of the LO values
        self.grp_preview = QGroupBox(UI.PROFILE_R_PREVIEW_TITLE)
        self.grp_preview.setVisible(False)
        preview_layout = QVBoxLayout(self.grp_preview)
        self.lbl_preview = QLabel("[]")
        self.lbl_preview.setFont(QFont("Monospace", 9))
        self.lbl_preview.setTextFormat(Qt.RichText)
        self.lbl_preview.setWordWrap(True)
        preview_layout.addWidget(self.lbl_preview)
        left_layout.addWidget(self.grp_preview)
        
        self.spinner = QProgressBar()
        self.spinner.setRange(0, 0)
        self.spinner.setTextVisible(False)
        self.spinner.setFixedHeight(8)
        self.spinner.hide()
        left_layout.addWidget(self.spinner)

        left_layout.addStretch(1)
        main_layout.addWidget(left_panel)

        # Right: plot
        right_panel = QWidget(); right_panel.setObjectName("rightPanel")
        right_layout = QVBoxLayout(right_panel); right_layout.setContentsMargins(0, 0, 0, 0); right_layout.setSpacing(0)

        self.figure = Figure(figsize=(6, 5), dpi=100, facecolor='white')
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.toolbar = CustomNavigationToolbar(self.canvas, self)

        right_layout.addWidget(self.toolbar)
        right_layout.addWidget(self.canvas, 1)
        main_layout.addWidget(right_panel, 1)

        self.draw_empty_plot()

    def draw_empty_plot(self):
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        ax.text(0.5, 0.5, UI.PROFILE_R_EMPTY_PLOT, ha='center', va='center', fontsize=12, color='#999', transform=ax.transAxes)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_frame_on(False)
        self.canvas.draw_idle()

    @Slot()
    def browse_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select File", "", "Torch Tensor (*.pt);;NumPy Files (*.npy *.npz);;All Files (*)")
        if not path: return
        try:
            data = torch.load(path).float() if '.pt' in path else torch.from_numpy(np.load(path)).float()
            if isinstance(data, np.lib.npyio.NpzFile): arr = data[list(data.keys())[0]]
            else: arr = data
            if arr.ndim != 3: raise ValueError(UI.MSG_ARRAY_3D_REQUIRED.format(arr.ndim, arr.shape))

            self.array_t = arr
            self.file_path_t = path
            a, b, c = arr.shape
            self.lbl_file.setText(f"<b>{Path(path).name}</b>  —  Shape: <b>({a}, {b}, {c})</b>")
            self.lbl_file.setStyleSheet("color: #212121;")
            self.btn_lo.setEnabled(True)
            self.grp_preview.setVisible(False)
            self.btn_launch.setEnabled(False)
            self.draw_empty_plot()
        except Exception as e:
            QMessageBox.critical(self, UI.MSG_LOAD_ERROR, UI.MSG_SAVE_FAILED.format(e))
            self.reset_file_state()

    def reset_file_state(self):
        self.array_t = None; self.file_path_t = None
        self.lbl_file.setText(UI.MSG_NO_FILE_SELECTED); self.lbl_file.setStyleSheet("color: #888; font-style: italic;")
        self.btn_lo.setEnabled(False); self.btn_launch.setEnabled(False); self.grp_preview.setVisible(False)
        self.draw_empty_plot()

    @Slot()
    def open_lo_dialog(self):
        if self.array_t is None:
            QMessageBox.warning(self, UI.MSG_DELETE_TITLE, UI.MSG_MISSING_FILE_T); return
        dlg = DistributionDialog(self.array_t.shape[2], self)
        if self.generated_values is not None:
            if self.generated_values.shape[0] == self.array_t.shape[2]:
                dlg.current_values = self.generated_values.copy()
            else:
                dlg.current_values = np.linspace(400, 800, self.array_t.shape[2])
            dlg.editor.model._data = dlg.current_values.reshape(-1, 1)
            dlg.editor.model.layoutChanged.emit()
            dlg.update_status(UI.MSG_DIST_STATUS_LOADED, "#1565c0", True)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self.generated_values = dlg.get_result()
            self.update_preview()
            self.btn_launch.setEnabled(True)
            self.loValuesGenerated.emit()  # MainWindow handles the auto-save

    def update_preview(self):
        if self.generated_values is None: self.grp_preview.setVisible(False); return
        txt = ", ".join(f"{v:.4f}" for v in self.generated_values[:10])
        if len(self.generated_values) > 10: txt += ", ..."
        self.lbl_preview.setText(f"[{txt}]"); self.grp_preview.setVisible(True)

    def update_preview_from_memory(self):
        """Called by MainWindow after loading a file."""
        if self.generated_values is not None: self.update_preview()
        else: self.grp_preview.setVisible(False)

    @Slot()
    def launch_plot(self):
        if self.generated_values is None or len(self.generated_values) == 0:
            QMessageBox.warning(self, UI.MSG_DELETE_TITLE, UI.MSG_NO_DATA_LO); return
        if self._render_thread is not None: return  # a render is already running

        if self.system is None:
            self.figure.clear()
            ax = self.figure.add_subplot(111)
            self.figure.tight_layout()
            self.canvas.draw_idle()
            return

        self._set_busy(True)
        self._render_thread = QThread(self)
        self._render_worker = RenderWorker(self.system, torch.tensor(self.generated_values).float(), self.array_t, self.spn_nr.value(), self.spn_num_ap.value())
        self._render_worker.moveToThread(self._render_thread)

        self._render_thread.started.connect(self._render_worker.run)
        self._render_worker.done.connect(self.on_render_done)
        self._render_worker.failed.connect(self.on_render_failed)
        self._render_worker.done.connect(self._render_thread.quit)
        self._render_worker.failed.connect(self._render_thread.quit)
        self._render_thread.finished.connect(self._render_worker.deleteLater)
        self._render_thread.finished.connect(self._on_render_thread_finished)
        self._render_thread.start()

    def _set_busy(self, busy: bool):
        self.spinner.setVisible(busy)
        # Lock inputs so the texture/values can't change mid-render
        self.btn_launch.setEnabled(not busy)
        self.btn_lo.setEnabled(not busy)
        self.btn_browse.setEnabled(not busy)

    @Slot(object)
    def on_render_done(self, acq):
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        ax.set_title(UI.PROFILE_R_PLOT_TITLE, fontsize=12, fontweight='bold')
        ax.imshow(acq)
        self.figure.tight_layout()
        self.canvas.draw_idle()

    @Slot(str)
    def on_render_failed(self, msg):
        QMessageBox.critical(self, UI.MSG_LOAD_ERROR, msg)

    @Slot()
    def _on_render_thread_finished(self):
        self._render_thread.deleteLater()
        self._render_thread = None
        self._render_worker = None
        self._set_busy(False)
