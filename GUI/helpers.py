import sys
import os
import yaml
import json
import numpy as np
from copy import deepcopy
from pathlib import Path
from typing import Union
from PySide6.QtWidgets import QMessageBox, QFileDialog, QInputDialog, QWidget, QVBoxLayout, QHBoxLayout, QTableView, QPushButton, QAbstractItemView, QHeaderView, QMenu, QLineEdit, QStyle, QSizePolicy

from PySide6.QtCore import Qt, Signal, Slot, QAbstractTableModel, QModelIndex, QMimeData, QTimer
from PySide6.QtGui import QPainter, QColor, QIcon, QPixmap


from GUI.strings import Keys, UI

from PySide6.QtWidgets import (
    QSpinBox, QDoubleSpinBox, QCheckBox, QComboBox,
    QTextEdit, QLabel
)
from PySide6.QtCore import QSize

root_dir = Path(__file__).resolve().parent.parent
sys.path.append(str(root_dir))
from CASSI_class import HSSystem

# ==========================================
# PATHS & DEFAULTS
# ==========================================
def get_base_dir():
    if getattr(sys, 'frozen', False):
        return Path(sys.executable).parent
    return Path(__file__).parent

BASE_DIR = get_base_dir()
DEFAULT_YAML_PATH = BASE_DIR / Keys.DEFAULT_YAML_FILE
DEFAULT_TOOLTIPS_PATH = BASE_DIR / Keys.DEFAULT_TOOLTIPS_FILE

def get_default_config(index=0):
    base = {
        Keys.CFG_DS:     {"enabled": True, "values": [0]},
        Keys.CFG_FS:     {"enabled": True, "values": [256, 256]},
        Keys.CFG_PS:     {"enabled": True, "values": [0.0]},
        Keys.CFG_REL:    False,
        Keys.CFG_RL:     0.0,
        Keys.CFG_DEVICE: "cpu",
        Keys.CFG_SD:     "",
    }
    if index == 0:
        base[Keys.CFG_RL] = -100.0 # Special "uninitialized" marker
    return base

# ==========================================
# TOOLTIPS
# ==========================================
def load_tooltips(filepath=DEFAULT_TOOLTIPS_PATH):
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        print(f"[Warning] Tooltip load failed: {e}")
        return {}

# ==========================================
# YAML I/O
# ==========================================
def load_data(filepath):
    if not os.path.exists(filepath):
        return get_default_config(), [], None, None
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)
            if not data: return get_default_config(), [], None
            
            config = data.get(Keys.YAML_CONFIG_KEY, get_default_config())
            items = data.get(Keys.YAML_LIST_KEY, [])
            profile_r = data.get(Keys.YAML_PROFILE_R_KEY, None)
            
            # Ensure all config keys exist
            default_cfg = get_default_config()
            for k, v in default_cfg.items(): config.setdefault(k, v)
            try:
                system = HSSystem(config_file_path=filepath)
                return config, items, profile_r, system
            except:
                return config, items, profile_r, None
    except Exception as e:
        QMessageBox.critical(None, UI.MSG_YAML_ERROR, UI.MSG_LOAD_FAILED.format(e))
        return get_default_config(), [], None, None

def save_data(filepath, config_dict, items_list, profile_r_data=None):
    try:
        save_dict = {
            Keys.YAML_CONFIG_KEY: config_dict, 
            Keys.YAML_LIST_KEY: items_list
        }
        if profile_r_data is not None:
            save_dict[Keys.YAML_PROFILE_R_KEY] = profile_r_data.tolist() if isinstance(profile_r_data, np.ndarray) else profile_r_data
            
        with open(filepath, 'w', encoding='utf-8') as f:
            yaml.dump(save_dict, f, sort_keys=False, allow_unicode=True)
        try:
            system = HSSystem(config_file_path=filepath)
            return True, system
        except:
            return True, None
    except Exception as e:
        QMessageBox.critical(None, UI.MSG_SAVE_ERROR, UI.MSG_SAVE_FAILED.format(e))
        return False, None

# ==========================================
# PYTORCH HELPERS
# ==========================================
def get_torch_devices():
    devices = ["cpu"]
    try:
        import torch
        if torch.cuda.is_available():
            devices.extend([f"cuda:{i}" for i in range(torch.cuda.device_count())])
    except ImportError: pass
    return devices

# ==========================================
# STYLESHEET
# ==========================================
def load_stylesheet(app, filename="styles.qss"):
    path = BASE_DIR / filename
    if path.exists():
        try:
            with open(path, "r", encoding="utf-8") as f:
                app.setStyleSheet(f.read())
        except Exception as e: print(f"[Style Error] {e}")
    else: print(f"[Style Warning] Not found: {path}")

# ==========================================
# ICON RECOLORING (Matplotlib Toolbar Fix)
# ==========================================
def tint_pixmap(src_px, color_hex):
    if src_px.isNull(): return QPixmap()
    dst = QPixmap(src_px.size())
    dst.fill(Qt.GlobalColor.transparent)
    p = QPainter(dst)
    p.setCompositionMode(QPainter.CompositionMode_SourceOver)
    p.drawPixmap(0, 0, src_px)
    p.setCompositionMode(QPainter.CompositionMode_SourceIn)
    p.fillRect(dst.rect(), QColor(color_hex))
    p.end()
    return dst

def recolor_toolbar_actions(toolbar, normal_color="#212121", disabled_color="#9E9E9E"):
    """Forces dark icons on light toolbar background."""
    target_size = toolbar.iconSize()
    if target_size.isNull(): target_size = QSize(24, 24)

    for action in toolbar.actions():
        if action.isSeparator() or action.icon().isNull(): continue
        src_px = action.icon().pixmap(target_size, QIcon.Mode.Normal, QIcon.State.Off)
        if src_px.isNull(): continue

        black_px = tint_pixmap(src_px, normal_color)
        grey_px  = tint_pixmap(src_px, disabled_color)

        new_icon = QIcon()
        for mode in (QIcon.Mode.Normal, QIcon.Mode.Active, QIcon.Mode.Selected):
            for state in (QIcon.State.Off, QIcon.State.On):
                new_icon.addPixmap(black_px, mode, state)
        for state in (QIcon.State.Off, QIcon.State.On):
            new_icon.addPixmap(grey_px, QIcon.Mode.Disabled, state)
        
        action.setIcon(new_icon)

# ==========================================
# DIALOG HELPERS
# ==========================================
def confirm_delete(parent, title, text, ok_text=UI.BTN_YES_DELETE):
    box = QMessageBox(parent)
    box.setWindowTitle(title)
    box.setText(text)
    box.setIcon(QMessageBox.Icon.Warning)
    box.setStandardButtons(QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel)
    box.setDefaultButton(QMessageBox.StandardButton.Cancel)
    btn_ok = box.button(QMessageBox.StandardButton.Ok)
    btn_ok.setText(ok_text)
    btn_ok.setProperty("role", "danger")
    box.setStyleSheet(parent.styleSheet())
    return box.exec() == QMessageBox.StandardButton.Ok

def get_item(parent, title, label, items, current=0, editable=False):
    return QInputDialog.getItem(parent, title, label, items, current, editable)

# ==========================================
# WIDGET FACTORIES
# ==========================================
def create_widget_from_config(config, tooltip=""):
    """Returns a widget configured per schema dict."""
    w_type = config.get("type", "string")
    
    if w_type == "int":
        w = SpinBoxEx()
        w.setRange(config.get("min", -2147483648), config.get("max", 2147483647))
        if config.get("readonly"): w.setReadOnly(True)
        return w
    elif w_type == "float":
        w = DoubleSpinBoxEx()
        w.setRange(config.get("min", -1e9), config.get("max", 1e9))
        w.setDecimals(config.get("decimals", 4))
        return w
    elif w_type == "bool": return CheckBoxEx()
    elif w_type == "text": 
        w = TextEditEx()
        w.setMaximumHeight(100)
        return w
    elif w_type == "combo":
        w = ComboBoxEx()
        w.addItems(config.get("items", []))
        return w
    elif w_type == "dir_path": return DirPathWidget()
    elif w_type == "mask_path": return MaskPathWidget()
    elif w_type == "device_combo": return DeviceComboWidget()
    elif w_type == "list":
        w = ListEditorWidget(config)
        return w
    elif w_type == "string":
        w = QLineEdit()
        w.setText(config.get("default", ""))
        return w
    elif w_type == "pcoeff":  # <--- ADD THIS BRANCH
        return PCoeffLinkedWidget(config)
    elif w_type == "fixcheck":
        # Read new params with defaults
        count = config.get("spin_count", 1)
        min_v = config.get("min", -2147483648)
        max_v = config.get("max", 2147483647)
        v_type = config.get("value_type", "int")      # NEW
        decimals = config.get("decimals", 4)          # NEW
        return FixCheckWidget(count, min_v, max_v, v_type, decimals)
    elif w_type == "vector_float":
        count = config.get("count", 3)
        min_v = config.get("min", -1e9)
        max_v = config.get("max", 1e9)
        decimals = config.get("decimals", 4)
        v_type = config.get("value_type", "float")
        labels = config.get("labels")
        return VectorInputWidget(count, min_v, max_v, decimals, v_type, labels)
    else:
        w = LineEditEx()
        if config.get("readonly"): w.setReadOnly(True); w.setProperty("readonly", "true")
        return w

# --- Custom Widget Classes (Internal to helpers) ---
class LineEditEx(QLineEdit):
    def __init__(self): super().__init__(); self.setObjectName("nameEdit")
class TextEditEx(QTextEdit): pass
class SpinBoxEx(QSpinBox):
    def __init__(self): super().__init__(); self.setButtonSymbols(QSpinBox.ButtonSymbols.PlusMinus)
class DoubleSpinBoxEx(QDoubleSpinBox):
    def __init__(self): super().__init__(); self.setButtonSymbols(QSpinBox.ButtonSymbols.PlusMinus)
class CheckBoxEx(QCheckBox): pass
class ComboBoxEx(QComboBox): pass

class MaskPathWidget(QWidget):
    currentChanged = Signal(object) 
    def __init__(self):
        super().__init__()
        l = QHBoxLayout(self); l.setContentsMargins(0,0,0,0); l.setSpacing(4)
        self.line_edit = QLineEdit(); self.line_edit.setReadOnly(True); self.line_edit.setPlaceholderText(UI.CONFIG_PATH_MASK_PLACEHOLDER)
        btn = QPushButton(UI.CONFIG_BROWSE_MASK_BTN); btn.setFixedWidth(32); btn.clicked.connect(self.browse)
        l.addWidget(self.line_edit, 1); l.addWidget(btn)
    def browse(self):
            # Use current text as start path, fallback to home
            start_path = self.line_edit.text() or str(Path.home())
            
            path, _ = QFileDialog.getOpenFileName(self, "Select File (NumPy Array or Torch Tensor)", "", "NumPy Files (*.npy *.npz);;Torch Tensor (*.pt);;All Files (*)", start_path)
            
            if path:
                self.setPath(path) # Use setter to update UI + emit signal
    def setPath(self, path: Union[str,Path]):
        """Central setter: updates line edit, emits signal if changed."""
        path_str = str(path)
        if self.line_edit.text() != path_str:
            self.line_edit.setText(path_str)
            
            self.currentChanged.emit(path_str)
    def setText(self, t): self.setPath(t)
    def text(self): return self.line_edit.text()
    def setToolTip(self, t): super().setToolTip(t); self.line_edit.setToolTip(t)

class DirPathWidget(QWidget):
    currentChanged = Signal(object) 
    def __init__(self):
        super().__init__()
        l = QHBoxLayout(self); l.setContentsMargins(0,0,0,0); l.setSpacing(4)
        self.line_edit = QLineEdit(); self.line_edit.setReadOnly(True); self.line_edit.setPlaceholderText(UI.CONFIG_DIR_PLACEHOLDER)
        btn = QPushButton(UI.CONFIG_BROWSE_BTN); btn.setFixedWidth(32); btn.clicked.connect(self.browse)
        l.addWidget(self.line_edit, 1); l.addWidget(btn)
    def browse(self):
        # Use current text as start dir, fallback to home
        start_dir = self.line_edit.text() or str(Path.home())
        
        # getExistingDirectory returns a string (path) or empty string
        selected_dir = QFileDialog.getExistingDirectory(
            self, "Select Directory", start_dir
        )
        
        if selected_dir:
            self.setPath(selected_dir) # Use setter to update UI + emit signal
    def setPath(self, path: Union[str,Path]):
        """Central setter: updates line edit, emits signal if changed."""
        path_str = str(path)
        if self.line_edit.text() != path_str:
            self.line_edit.setText(path_str)
            
            self.currentChanged.emit(Path(path_str))
    def setText(self, t): self.setPath(t)
    def text(self): return self.line_edit.text()
    def setToolTip(self, t): super().setToolTip(t); self.line_edit.setToolTip(t)

class DeviceComboWidget(QComboBox):
    def __init__(self):
        super().__init__()
        self.setMinimumWidth(150)
        self.refresh()
    def refresh(self):
        self.clear(); self.addItems(get_torch_devices())
    def setCurrentTextSafe(self, t):
        i = self.findText(t)
        self.setCurrentIndex(max(i, 0))

class FixCheckWidget(QWidget):
    """Checkbox + N SpinBoxes (Supports Int or Float)"""
    def __init__(self, count, min_v, max_v, value_type="int", decimals=4):
        super().__init__()
        l = QHBoxLayout(self); l.setContentsMargins(0,0,0,0); l.setSpacing(8)
        self.chk = QCheckBox(UI.CONFIG_ENABLE_CHK); self.chk.setProperty("sub_type", "checkbox")
        l.addWidget(self.chk)
        
        self.spins = []
        self.value_type = value_type
        
        for i in range(count):
            if value_type == "float":
                s = QDoubleSpinBox()
                s.setDecimals(decimals)
                s.setRange(float(min_v), float(max_v))
            else: # Default Int
                s = QSpinBox()
                s.setRange(int(min_v), int(max_v))
            
            s.setButtonSymbols(QSpinBox.ButtonSymbols.PlusMinus)
            s.setFixedWidth(100) # Slightly wider for floats
            s.setEnabled(False)
            s.setProperty("sub_type", f"spin_{i}")
            l.addWidget(s)
            self.spins.append(s)
            
        l.addStretch()
        self.chk.stateChanged.connect(lambda st: [s.setEnabled(st == Qt.CheckState.Checked.value) for s in self.spins])
    
    def get_config(self):
        vals = []
        for s in self.spins:
            if self.value_type == "float": vals.append(s.value())
            else: vals.append(s.value())
        return {"enabled": self.chk.isChecked(), "values": vals}
    
    def set_config(self, cfg_dict):
        if isinstance(cfg_dict, dict):
            self.chk.setChecked(cfg_dict.get("enabled", False))
            vals = cfg_dict.get("values", [])
            for i, s in enumerate(self.spins):
                val = vals[i] if i < len(vals) else (0.0 if self.value_type == "float" else 0)
                # blockSignals prevents triggering valueChanged during load
                s.blockSignals(True)
                s.setValue(val)
                s.blockSignals(False)
        else: 
            self.chk.setChecked(False)
            default = 0.0 if self.value_type == "float" else 0
            for s in self.spins: s.setValue(default)

    def setToolTip(self, t):
        super().setToolTip(t)
        self.chk.setToolTip(t)
        for s in self.spins: s.setToolTip(t)

class VectorInputWidget(QWidget):
    """A horizontal row of N SpinBoxes (Int or Float) for vectors."""
    # Define a signal so DetailPage knows when user manually changes value
    valueChanged = Signal(list) 

    def __init__(self, count=3, min_v=-1e9, max_v=1e9, decimals=4, value_type="float", labels=None):
        super().__init__()
        self.value_type = value_type
        self.count = count
        
        l = QHBoxLayout(self)
        l.setContentsMargins(0, 0, 0, 0)
        l.setSpacing(4)
        
        self.spins = []
        default_labels = [f"[{i}]" for i in range(count)]
        lbls = labels or default_labels
        
        for i in range(count):
            if lbls[i]:
                sub_lbl = QLabel(lbls[i])
                sub_lbl.setFixedWidth(14)
                sub_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                sub_lbl.setStyleSheet("color: #666; font-size: 10px;")
                l.addWidget(sub_lbl)

            if value_type == "int":
                s = QSpinBox()
                s.setRange(int(min_v), int(max_v))
            else:
                s = QDoubleSpinBox()
                s.setRange(float(min_v), float(max_v))
                s.setDecimals(decimals)
            
            s.setButtonSymbols(QSpinBox.ButtonSymbols.PlusMinus)
            s.setMinimumWidth(80)
            # Forward signal
            s.valueChanged.connect(self._emit_combined)
            l.addWidget(s)
            self.spins.append(s)
            
        l.addStretch()

    @Slot()
    def _emit_combined(self):
        self.valueChanged.emit(self.get_values())

    def get_values(self) -> list:
        return [s.value() for s in self.spins]

    def set_values(self, values: list):
        # Block signals on children to prevent recursive valueChanged emissions during programmatic set
        for i, s in enumerate(self.spins):
            val = values[i] if i < len(values) else (0 if self.value_type == "int" else 0.0)
            s.blockSignals(True)
            s.setValue(val)
            s.blockSignals(False)

    def set_locked(self, locked: bool):
        """
        locked=True  -> User cannot edit (ReadOnly + Disabled visual)
        locked=False -> User can edit
        """
        for s in self.spins:
            if locked:
                s.setReadOnly(True)
                s.setEnabled(False) # Greys out
                s.setButtonSymbols(QSpinBox.ButtonSymbols.NoButtons) # Hide arrows
            else:
                s.setReadOnly(False)
                s.setEnabled(True)
                s.setButtonSymbols(QSpinBox.ButtonSymbols.PlusMinus) # Show arrows
            # Force stylesheet refresh for 'readonly'/'disabled' states
            s.setProperty("readonly", "true" if locked else "false")
            s.style().unpolish(s)
            s.style().polish(s)

    # Polymorphic interface for helpers.py generic functions
    def get_widget_value(self): return self.get_values()
    def set_widget_value(self, val): self.set_values(val)

    def setToolTip(self, t):
        super().setToolTip(t)
        for s in self.spins: s.setToolTip(t)

class _ListTableModel(QAbstractTableModel):
    """Internal 1-column model supporting Drag & Drop reordering."""
    def __init__(self, data=None, header="Value", parent=None):
        super().__init__(parent)
        self._data = list(data) if data else [""]
        self._header = header

    def rowCount(self, parent=QModelIndex()): return len(self._data)
    def columnCount(self, parent=QModelIndex()): return 1

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role == Qt.DisplayRole and orientation == Qt.Horizontal: return self._header
        if role == Qt.DisplayRole and orientation == Qt.Vertical: return str(section + 1)
        return None

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid(): return None
        val = self._data[index.row()]
        if role in (Qt.DisplayRole, Qt.EditRole): return val
        if role == Qt.TextAlignmentRole: return Qt.AlignLeft | Qt.AlignVCenter
        return None

    def setData(self, index, value, role=Qt.EditRole):
        if role != Qt.EditRole or not index.isValid(): return False
        self._data[index.row()] = value
        self.dataChanged.emit(index, index)
        return True

    def flags(self, index):
        return super().flags(index) | Qt.ItemIsEditable | Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsDragEnabled | Qt.ItemIsDropEnabled

    # --- Drag & Drop Reordering ---
    def supportedDragActions(self): return Qt.MoveAction
    def mimeTypes(self): return ["application/x-row-index"]

    def mimeData(self, indexes):
        if not indexes: return None
        mime = QMimeData()
        # Store the source row
        mime.setData("application/x-row-index", str(indexes[0].row()).encode())
        return mime

    def dropMimeData(self, data, action, row, column, parent):
        if action != Qt.MoveAction: return False
        src_row = int(data.data("application/x-row-index").data().decode())
        
        # Determine target row
        if parent.isValid(): target_row = parent.row()
        else: target_row = row if row != -1 else self.rowCount()
        
        if src_row == target_row or src_row == target_row - 1: return False

        self.beginMoveRows(QModelIndex(), src_row, src_row, QModelIndex(), target_row)
        item = self._data.pop(src_row)
        # Adjust target if moving up
        if src_row < target_row: target_row -= 1
        self._data.insert(target_row, item)
        self.endMoveRows()
        return True

    def insertRow(self, row, value="", parent=QModelIndex()):
        self.beginInsertRows(parent, row, row)
        self._data.insert(row, value)
        self.endInsertRows()
        return True

    def removeRow(self, row, parent=QModelIndex()):
        if 0 <= row < len(self._data):
            self.beginRemoveRows(parent, row, row)
            self._data.pop(row)
            self.endRemoveRows()
            return True
        return False

    def get_list(self) -> list:
        return self._data

    def set_list(self, data: list):
        self.beginResetModel()
        self._data = list(data) if data else [""]
        self.endResetModel()


class ListEditorWidget(QWidget):
    """
    A reusable widget for editing a list of values (strings/numbers).
    Features: Add/Remove, Drag-to-Reorder, Context Menu, Schema Defaults.
    Schema Config Keys:
        - "header": str (Column header)
        - "item_type": "string" | "float" | "int" (Validation)
        - "default": list (Initial values for 'New' mode)
    """
    valueChanged = Signal() # Emitted when list content changes

    def __init__(self, config: dict = None, parent=None):
        super().__init__(parent)
        self.config = config or {}
        self._item_type = self.config.get("item_type", "string") # "string", "float", "int"
        self._header = self.config.get("header", "Value")
        
        self._build_ui()
        self._apply_defaults()

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        # Toolbar
        toolbar = QHBoxLayout()
        toolbar.setSpacing(4)
        
        self.btn_add = QPushButton()
        self.btn_add.setIcon(QIcon(os.path.dirname(os.path.abspath(__file__)) + "/logo_plus.jpeg"))
        self.btn_add.setToolTip("Add Item")
        self.btn_add.setFixedSize(28, 28)
        self.btn_add.clicked.connect(self._add_row)
        toolbar.addWidget(self.btn_add)

        self.btn_remove = QPushButton()
        self.btn_remove.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_TrashIcon))
        self.btn_remove.setToolTip("Remove Selected")
        self.btn_remove.setFixedSize(28, 28)
        self.btn_remove.clicked.connect(self._remove_selected)
        toolbar.addWidget(self.btn_remove)

        toolbar.addStretch()
        layout.addLayout(toolbar)

        # Table View
        self.model = _ListTableModel(header=self._header)
        self.view = QTableView()
        self.view.setModel(self.model)
        self.view.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.view.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.view.setDragDropMode(QAbstractItemView.InternalMove)
        self.view.setDefaultDropAction(Qt.MoveAction)
        self.view.horizontalHeader().setStretchLastSection(True)
        self.view.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.view.verticalHeader().setDefaultSectionSize(24)
        self.view.verticalHeader().setVisible(True)
        self.view.setContextMenuPolicy(Qt.CustomContextMenu)
        self.view.customContextMenuRequested.connect(self._show_context_menu)
        self.view.setAlternatingRowColors(True)
        
        # Style to match DistributionDialog
        self.view.setStyleSheet("""
            QTableView { gridline-color: #d0d0d0; border: 1px solid #d0d0d0; background: white; alternate-background-color: #fafafa; selection-background-color: #bbdefb; }
            QTableView::item { border: none; padding: 2px 6px; }
            QHeaderView::section { background: #f5f5f5; border: none; border-bottom: 1px solid #d0d0d0; border-right: 1px solid #d0d0d0; padding: 4px; font-weight: bold; }
        """)
        layout.addWidget(self.view, 1)

        # Signals
        self.model.dataChanged.connect(lambda *args: self.valueChanged.emit())
        self.model.rowsInserted.connect(lambda *args: self.valueChanged.emit())
        self.model.rowsRemoved.connect(lambda *args: self.valueChanged.emit())
        self.model.rowsMoved.connect(lambda *args: self.valueChanged.emit())

    def _apply_defaults(self):
        """Called once on init. Uses schema 'default' if list is empty."""
        defaults = self.config.get("default")
        if defaults:
            self.model.set_list(defaults)
        # Ensure at least one empty row exists for immediate typing
        elif self.model.rowCount() == 0:
            self.model.insertRow(0, "")

    # Used by set_widget_value / get_widget_value
    def setValue(self, value: list):
        """Called by helpers.set_widget_value(widget, value)."""
        if value is None: value = []
        # Block signals during bulk load
        self.model.blockSignals(True)
        self.model.set_list(value)
        self.model.blockSignals(False)
        # Ensure trailing empty row
        if self.model.rowCount() == 0 or self.model.data(self.model.index(self.model.rowCount()-1, 0)) != "":
             self.model.insertRow(self.model.rowCount(), "")

    def value(self) -> list:
        """Called by helpers.get_widget_value(widget). Returns cleaned list."""
        raw = self.model.get_list()
        cleaned = []
        for v in raw:
            v = str(v).strip()
            if v == "": continue # Skip trailing/empty rows
            try:
                if self._item_type == "int": cleaned.append(int(float(v)))
                elif self._item_type == "float": cleaned.append(float(v.replace(',', '.')))
                else: cleaned.append(v)
            except ValueError:
                cleaned.append(v) # Keep as string if conversion fails
        return cleaned

    # --- UI Slots ---
    def _add_row(self):
        row = self.model.rowCount()
        self.model.insertRow(row, "")
        self.view.scrollToBottom()
        idx = self.model.index(row, 0)
        self.view.setCurrentIndex(idx)
        self.view.edit(idx) # Start editing immediately

    def _remove_selected(self):
        rows = sorted({idx.row() for idx in self.view.selectedIndexes()}, reverse=True)
        for r in rows:
            if self.model.rowCount() > 1: # Keep at least 1 row
                self.model.removeRow(r)
        if self.model.rowCount() == 0: self._add_row()

    def _show_context_menu(self, pos):
        idx = self.view.indexAt(pos)
        menu = QMenu(self)
        
        act_add = menu.addAction("Insert Above" if idx.isValid() else "Add Item")
        act_add.triggered.connect(lambda: self.model.insertRow(idx.row() if idx.isValid() else self.model.rowCount(), ""))
        
        act_dup = menu.addAction("Duplicate")
        act_dup.setEnabled(idx.isValid())
        act_dup.triggered.connect(lambda: self.model.insertRow(idx.row() + 1, self.model.data(idx)))
        
        menu.addSeparator()
        
        act_del = menu.addAction("Delete Row")
        act_del.setEnabled(idx.isValid())
        act_del.triggered.connect(lambda: self.model.removeRow(idx.row()) if self.model.rowCount() > 1 else None)
        
        menu.exec(self.view.viewport().mapToGlobal(pos))

    # --- Helpers Integration ---
    def setToolTip(self, tip: str):
        super().setToolTip(tip)
        self.view.setToolTip(tip)
        self.btn_add.setToolTip(tip)
        self.btn_remove.setToolTip(tip)

class StrictTableModel(QAbstractTableModel):
    """
    Single-column table model with fixed row count.
    No insert/remove rows, no drag/drop, no trailing empty row.
    """
    def __init__(self, headers=None, parent=None):
        super().__init__(parent)
        self._data = [] # List of floats
        self._header = headers or ["Value"]

    def set_row_count(self, count: int):
        """Resizes internal array, preserving data, padding with 0.0."""
        old = self._data
        new = [0.0] * count
        for i in range(min(len(old), count)):
            new[i] = old[i]
        
        self.beginResetModel()
        self._data = new
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()): return len(self._data)
    def columnCount(self, parent=QModelIndex()): return 1

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role != Qt.DisplayRole: return None
        if orientation == Qt.Horizontal: return self._header[0]
        return str(section + 1) # 1-based row index

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid(): return None
        val = self._data[index.row()]
        if role in (Qt.DisplayRole, Qt.EditRole): return f"{val:.6g}"
        if role == Qt.TextAlignmentRole: return Qt.AlignRight | Qt.AlignVCenter
        return None

    def setData(self, index, value, role=Qt.EditRole):
        if role != Qt.EditRole or not index.isValid(): return False
        try:
            self._data[index.row()] = float(value)
            self.dataChanged.emit(index, index)
            return True
        except (ValueError, TypeError): return False

    def flags(self, index):
        # Editable, Selectable, Enabled. No Drag/Drop.
        return super().flags(index) | Qt.ItemIsEditable | Qt.ItemIsSelectable | Qt.ItemIsEnabled

    def get_values(self) -> list: return list(self._data)
    def set_values(self, vals: list):
        # Assumes len(vals) == rowCount (enforced by widget)
        self.beginResetModel()
        self._data = [float(v) for v in vals]
        self.endResetModel()

class PCoeffLinkedWidget(QWidget):
    """
    Composite Widget: 
    - Top: SpinBox for N (Dimension)
    - Bottom: QTableView for M (Values, size depends on N)
    Automatically resizes M when N changes.
    """
    valueChanged = Signal()

    def __init__(self, config: dict, parent=None):
        super().__init__(parent)
        self.config = config
        self.linked_param_name = config.get("linked_param")
        self.decimals = config.get("decimals", 4)
        self.min_v = config.get("min", -1e9)
        self.max_v = config.get("max", 1e9)
        
        self._linked_widget = None
        self._building = False
        
        self._build_ui()
        # Defer binding until widget hierarchy is fully constructed (objectNames set)
        QTimer.singleShot(0, self._find_and_bind_linked_widget)

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        # Table View
        self.model = StrictTableModel(headers=["Value"])
        self.view = QTableView()
        self.view.setModel(self.model)
        self.view.setSelectionBehavior(QTableView.SelectRows)
        self.view.setSelectionMode(QTableView.SingleSelection)
        self.view.horizontalHeader().setStretchLastSection(True)
        self.view.verticalHeader().setDefaultSectionSize(22)
        self.view.setAlternatingRowColors(True)
        self.view.setDragDropMode(QAbstractItemView.NoDragDrop)
        self.view.setContextMenuPolicy(Qt.NoContextMenu)
        self.view.verticalHeader().setSectionResizeMode(QHeaderView.Fixed)
        self.view.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        
        self.view.setStyleSheet("""
            QTableView { gridline-color: #d0d0d0; border: 1px solid #d0d0d0; background: white; alternate-background-color: #fafafa; selection-background-color: #bbdefb; }
            QTableView::item { border: none; padding: 2px 6px; }
            QHeaderView::section { background: #f5f5f5; border: none; border-right: 1px solid #d0d0d0; border-bottom: 1px solid #d0d0d0; padding: 4px; font-weight: bold; }
        """)
        layout.addWidget(self.view, 1)

    def _find_and_bind_linked_widget(self):
        """Finds sibling widget by objectName and connects its valueChanged signal."""
        if not self.linked_param_name: return
        
        # The parent of this widget is the FormLayout's cell container (or the scroll content widget).
        # We search up the tree. 
        # In widgets.py, we set `widget.setObjectName(key)` on the field widgets.
        parent = self.parent()
        while parent:
            candidate = parent.findChild(QWidget, self.linked_param_name)
            if candidate:
                self._bind_to_widget(candidate)
                return
            parent = parent.parent()
        
        print(f"PCoeff Warning: Linked param '{self.linked_param_name}' not found in hierarchy.")

    def _bind_to_widget(self, widget):
        self._linked_widget = widget
        
        # Standard Qt Widgets (SpinBox, DoubleSpinBox, ComboBox, LineEdit, etc.)
        # We try to connect the most common "value changed" signals.
        connected = False
        
        # 1. QSpinBox / QDoubleSpinBox / QAbstractSpinBox
        if hasattr(widget, 'valueChanged'):
            try: widget.valueChanged.connect(self._on_linked_value_changed); connected = True
            except: pass
        
        # 2. QComboBox (currentIndexChanged / currentTextChanged)
        if not connected and hasattr(widget, 'currentIndexChanged'):
            try: widget.currentIndexChanged.connect(self._on_linked_value_changed); connected = True
            except: pass
            
        # 3. QLineEdit / QTextEdit (textChanged)
        if not connected and hasattr(widget, 'textChanged'):
            try: widget.textChanged.connect(self._on_linked_value_changed); connected = True
            except: pass

        # 4. Custom FixCheckWidget (emits valueChanged on internal spins/checkbox)
        if not connected and hasattr(widget, 'valueChanged'):
             try: widget.valueChanged.connect(self._on_linked_value_changed); connected = True
             except: pass

        if connected:
            # Initialize immediately with current value
            self._on_linked_value_changed()
        else:
            print(f"PCoeff Could not bind signal for '{self.linked_param_name}' (Widget type: {type(widget)})")

    @Slot()
    def _on_linked_value_changed(self):
        if self._building or not self._linked_widget: return
        
        # Extract integer N from the linked widget
        n = self._extract_int_value(self._linked_widget)
        if n is not None and n > 0:
            self._resize_model(n)

    def _extract_int_value(self, widget):
        """Robustly extract an integer 'N' from various widget types."""
        try:
            # FixCheckWidget / NCubeLinkedWidget / ListEditorWidget have .value() returning dict/list
            if hasattr(widget, 'value') and callable(widget.value):
                val = widget.value()
                if isinstance(val, dict): return int(val.get("J", 0)) # Specific to our schema
                if isinstance(val, (int, float)): return int(val)
                if isinstance(val, list) and val: return int(val[0]) # Fallback
            
            # Standard Qt Widgets
            if hasattr(widget, 'value'): return int(widget.value()) # SpinBoxes
            if hasattr(widget, 'currentText'): return int(widget.currentText()) # ComboBox
            if hasattr(widget, 'text'): return int(widget.text()) # LineEdit
            if hasattr(widget, 'toPlainText'): return int(widget.toPlainText()) # TextEdit
        except (ValueError, TypeError):
            return None
        return None

    def _resize_model(self, n: int):
        target_size = (n+1)*(n+2)//2
        # Clamp to large max to avoid UI freeze
        if target_size > 200000: 
            print(f"PCoeff Target size {target_size} too large, clamping.")
            target_size = 200000
            
        self.model.set_row_count(target_size)
        self.valueChanged.emit()

    # --- Polymorphic Interface (M Values Only) ---
    
    def get_widget_value(self) -> list:
        """Returns list[float] for param values"""
        return self.model.get_values()

    def set_widget_value(self, vals: list):
        """Accepts list[float] for param values"""
        if not isinstance(vals, list): vals = []
        # Ensure model size matches data size (or vice versa)
        # Usually N widget drives size, but if loading data, we need to resize first.
        if len(vals) != self.model.rowCount():
            # Infer N from data length if model is empty/zero
            if self.model.rowCount() == 0 and vals:
                 n = (-3+np.sqrt(1+8*len(vals)))/2
                 n = int(np.ceil(n))
                 self._resize_model(max(1, n))
            # If sizes mismatch, pad/truncate
            current_size = self.model.rowCount()
            vals = (vals + [0.0] * current_size)[:current_size]
            
        self.model.set_values(vals)

    def setValue(self, val): self.set_widget_value(val)
    def value(self): return self.get_widget_value()

    def setToolTip(self, tip: str):
        super().setToolTip(tip)
        self.view.setToolTip(tip)

# ==========================================
# VALUE GETTERS/SETTERS (Polymorphic)
# ==========================================
def set_widget_value(widget, value, schema=None):
    if value is None: value = ""
    if isinstance(widget, (QLineEdit, LineEditEx)): widget.setText(str(value))
    elif isinstance(widget, (QTextEdit, TextEditEx)): widget.setPlainText(str(value))
    elif isinstance(widget, (QSpinBox, SpinBoxEx, DoubleSpinBoxEx)):
        try: widget.setValue(float(value) if isinstance(widget, DoubleSpinBoxEx) else int(value))
        except: widget.setValue(0)
    elif isinstance(widget, (QCheckBox, CheckBoxEx)): widget.setChecked(bool(value))
    elif isinstance(widget, (QComboBox, ComboBoxEx, DeviceComboWidget)):
        idx = widget.findText(str(value))
        widget.setCurrentIndex(max(idx, 0))
    elif isinstance(widget, DirPathWidget): widget.setText(str(value))
    elif isinstance(widget, MaskPathWidget): widget.setText(str(value))
    elif isinstance(widget, FixCheckWidget): widget.set_config(value)
    elif isinstance(widget, ListEditorWidget): widget.setValue(value if value is not None else [])
    elif isinstance(widget, PCoeffLinkedWidget): widget.setValue(value)
    if hasattr(widget, 'get_values') and hasattr(widget, 'set_values'):
        if isinstance(value, (list, tuple)): widget.set_values(value)
        else: widget.set_values([0.0] * len(widget.spins))
        return
    
def get_widget_value(widget, schema=None):
    if isinstance(widget, (QLineEdit, LineEditEx)): return widget.text()
    if isinstance(widget, (QTextEdit, TextEditEx)): return widget.toPlainText()
    if isinstance(widget, (QSpinBox, SpinBoxEx)): return widget.value()
    if isinstance(widget, (QDoubleSpinBox, DoubleSpinBoxEx)): return widget.value()
    if isinstance(widget, (QCheckBox, CheckBoxEx)): return widget.isChecked()
    if isinstance(widget, (QComboBox, ComboBoxEx, DeviceComboWidget)): return widget.currentText()
    if isinstance(widget, DirPathWidget): return widget.text()
    if isinstance(widget, MaskPathWidget): return widget.text()
    if isinstance(widget, FixCheckWidget): return widget.get_config()
    if isinstance(widget, ListEditorWidget): return widget.value()
    if isinstance(widget, PCoeffLinkedWidget): return widget.value()
    if hasattr(widget, 'get_values') and hasattr(widget, 'set_values'):
        return widget.get_values()
    return None
