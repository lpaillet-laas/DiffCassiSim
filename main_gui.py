# main.py
import sys
import os
import numpy as np
from pathlib import Path

# Qt Imports
from PySide6.QtWidgets import QApplication, QMainWindow, QMessageBox, QFileDialog
from PySide6.QtCore import Qt, QTimer, Slot
from PySide6.QtGui import QFont, QIcon

# Local Modules
from GUI.strings import Keys, UI
from GUI.helpers import (
    get_base_dir, get_default_config, load_data, save_data, get_torch_devices,
    load_tooltips, load_stylesheet, confirm_delete
)
from GUI.widgets import (
    HomePage, ListPage, DetailPage, SubDetailPage, 
    ProfilePage, ProfileSPage, ProfileRPage,
)

from GUI.schemas import SUBDETAIL_VARIANTS

from GUI.strings import UI

import diffoptics as do

import yaml
from copy import deepcopy

from PySide6.QtWidgets import (
    QWidget, QHBoxLayout, QListWidget, QListWidgetItem,
    QStackedWidget,)
from PySide6.QtCore import QSize

# ==========================================
# MAIN WINDOW CONTROLLER
# ==========================================
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(UI.APP_TITLE)
        self.resize(1000, 800)
        self.setMinimumSize(800, 600)
        
        # Load Toolips
        self.tooltip_map = load_tooltips()

        # State
        self.current_yaml_path = get_base_dir() / Keys.DEFAULT_YAML_FILE
        self.current_config = get_default_config()
        self.items = []
        self.profile_r_values = None

        # --- Central Layout ---
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        self.stack = QStackedWidget()

        # Instantiate Pages
        self.page_home = HomePage()
        self.page_list = ListPage(self.current_config, self.tooltip_map)
        self.page_detail = DetailPage(self.tooltip_map)
        self.page_sub_detail = SubDetailPage(self.tooltip_map)
        self.page_profile = ProfilePage()
        self.page_profile_s = ProfileSPage()
        self.page_profile_r = ProfileRPage()

        # Stack Indices
        self.IDX_HOME = 0
        self.IDX_LIST = 1
        self.IDX_DETAIL = 2
        self.IDX_SUB_DETAIL = 3
        self.IDX_PROFILE = 4
        self.IDX_PROFILE_S = 5
        self.IDX_PROFILE_R = 6

        self.stack.addWidget(self.page_home)
        self.stack.addWidget(self.page_list)
        self.stack.addWidget(self.page_detail)
        self.stack.addWidget(self.page_sub_detail)
        self.stack.addWidget(self.page_profile)
        self.stack.addWidget(self.page_profile_s)
        self.stack.addWidget(self.page_profile_r)

        # Sidebar
        self.sidebar = self._create_sidebar()
        main_layout.addWidget(self.sidebar)
        main_layout.addWidget(self.stack, 1)

        # Connections
        self._connect_signals()

        # Initial Load
        self.load_current_file()
        self.show_home_page()

    def _create_sidebar(self):        
        sidebar = QListWidget()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(220)
        sidebar.setFrameShape(QListWidget.Shape.NoFrame)
        
        self.sidebar_items_data = [
            (UI.NAV_HOME, self.IDX_HOME),
            (UI.NAV_ITEMS, self.IDX_LIST),
            (UI.NAV_PROFILE, self.IDX_PROFILE),
            (UI.NAV_PROFILE_S, self.IDX_PROFILE_S),
            (UI.NAV_PROFILE_R, self.IDX_PROFILE_R),
        ]
        
        self.sidebar_widget_items = {}
        for text, stack_idx in self.sidebar_items_data:
            item = QListWidgetItem(text)
            item.setSizeHint(QSize(220, 50))
            item.setTextAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
            item.setData(Qt.ItemDataRole.UserRole, stack_idx)
            sidebar.addItem(item)
            self.sidebar_widget_items[stack_idx] = item

        sidebar.currentItemChanged.connect(self.on_sidebar_changed)
        return sidebar

    def _connect_signals(self):
        # Home
        self.page_home.open_file_requested.connect(self.on_open_file)
        self.page_home.create_new_requested.connect(self.on_create_new)
        
        # List
        self.page_list.request_edit.connect(self.on_edit_item)
        self.page_list.request_add.connect(self.on_add_item)
        self.page_list.inline_name_changed.connect(self.on_inline_item_rename)
        self.page_list.config_changed.connect(self.on_config_changed)
        self.page_list.request_delete.connect(self.on_delete_item)
        self.page_list.request_import.connect(self.on_import_item)
        
        
        # Detail
        self.page_detail.save_requested.connect(self.on_save_item)
        self.page_detail.cancel_requested.connect(self.on_cancel_detail)
        self.page_detail.request_open_sub_detail.connect(self.on_open_sub_detail)
        self.page_detail.request_add_sub_detail.connect(self.on_add_sub_detail)
        self.page_detail.request_auto_commit.connect(self.on_auto_commit_parent)
        self.page_detail.auto_commit_done.connect(self.page_detail._on_auto_commit_done) # Internal loop
        self.page_detail.delete_requested.connect(self.on_delete_item)
        self.page_detail.delete_sub_requested.connect(self.on_delete_sub_detail_from_detail)
        
        # Sub Detail
        self.page_sub_detail.save_requested.connect(self.on_save_sub_detail)
        self.page_sub_detail.cancel_requested.connect(self.on_cancel_sub_detail)
        self.page_sub_detail.delete_requested.connect(self.on_delete_sub_detail_from_editor)

        self.page_profile_r.loValuesGenerated.connect(self.save_current_file)
        
    # --- Navigation ---
    def show_home_page(self):
        self.stack.setCurrentIndex(self.IDX_HOME)
        self.sidebar.setCurrentRow(0)

    def show_list_page(self):
        self.refresh_list_view()
        self.stack.setCurrentIndex(self.IDX_LIST)
        self.sidebar.setCurrentRow(1)

    def show_profile_page(self):
        self.stack.setCurrentIndex(self.IDX_PROFILE)
        self.sidebar.setCurrentRow(2)

    def show_profile_s_page(self):
        self.stack.setCurrentIndex(self.IDX_PROFILE_S)
        self.sidebar.setCurrentRow(3)

    def show_profile_r_page(self):
        self.stack.setCurrentIndex(self.IDX_PROFILE_R)
        self.sidebar.setCurrentRow(4)

    def show_detail_page(self, index):
        data = deepcopy(self.items[index]) if index != -1 else {}
        self.page_detail.load_data(data, index)
        self.stack.setCurrentIndex(self.IDX_DETAIL)

    def show_sub_detail_page(self, sub_data, parent_idx, sub_idx, variant_key=""):
        self.page_sub_detail.load_data(sub_data, parent_idx, sub_idx, variant_key)
        self.stack.setCurrentIndex(self.IDX_SUB_DETAIL)

    def refresh_list_view(self):
        self.page_list.populate(self.items)

    @Slot()
    def on_sidebar_changed(self, current, previous):
        if not current: return
        target_idx = current.data(Qt.ItemDataRole.UserRole)
        if target_idx == self.IDX_HOME: self.show_home_page()
        elif target_idx == self.IDX_LIST: self.show_list_page()
        elif target_idx == self.IDX_PROFILE: self.show_profile_page()
        elif target_idx == self.IDX_PROFILE_S: self.show_profile_s_page()
        elif target_idx == self.IDX_PROFILE_R: self.show_profile_r_page()

    def set_sidebar_enabled(self, enabled: bool):
        for idx in [self.IDX_LIST, self.IDX_PROFILE, self.IDX_PROFILE_S, self.IDX_PROFILE_R]:
            item = self.sidebar_widget_items.get(idx)
            if item:
                flags = item.flags()
                if enabled: flags |= Qt.ItemFlag.ItemIsEnabled
                else: flags &= ~Qt.ItemFlag.ItemIsEnabled
                item.setFlags(flags)
                item.setForeground(Qt.GlobalColor.gray if not enabled else Qt.GlobalColor.white)
                
    def extract_config_cli(self, data):
        new_data = {}
        new_data['config'] = {}
        new_data['config']['device'] = data['device']
        new_data['config']['save_dir'] = data['save_dir']
        new_data['config']['relative'] = False
        new_data['config']['R_last'] = data['list_r_last'][-1]
        
        new_data['config']['d_sensor'] = {'enabled':False, 'values':[data['list_d_sensor'][-1]]}
        if all(x == data['list_d_sensor'][0] for x in data['list_d_sensor']):
            new_data['config']['d_sensor']['enabled'] = True
        
        new_data['config']['film_size'] = {'enabled':False, 'values':list(data['list_film_size'][-1])}
        if all(x == data['list_film_size'][0] for x in data['list_film_size']):
            new_data['config']['d_sensor']['enabled'] = True
        
        new_data['config']['pixel_size'] = {'enabled':False, 'values':[data['list_pixel_size'][-1]]}
        if all(x == data['list_pixel_size'][0] for x in data['list_pixel_size']):
            new_data['config']['pixel_size']['enabled'] = True
        
        new_data['wavelengths'] = data['wavelengths']
        
        new_data['items'] = []
        for id_elem, element in enumerate(data['systems_surfaces']):
            elem_config = {}
            elem_config['d_sensor_elem'] = data['list_d_sensor'][id_elem]
            elem_config['film_size_elem'] = data['list_film_size'][id_elem]
            elem_config['pixel_size_elem'] = data['list_pixel_size'][id_elem]
            elem_config['name'] = f"Object {id_elem+1}"
            elem_config['id'] = id_elem+1
            elem_config['origin'] = data['list_origin'][id_elem]
            elem_config['shift'] = data['list_shift'][id_elem]
            elem_config['theta'] = [data['list_theta_x'][id_elem], data['list_theta_y'][id_elem], data['list_theta_z'][id_elem]]
            elem_config['rotation_order'] = data['list_rotation_order'][id_elem].upper()
            elem_config['subdetails'] = []
            for id_sub, sub_elem in enumerate(element):
                sub_elem_config = {}
                sub_elem_config['id'] = 2*id_sub+1
                sub_elem_config['subtype'] = 'Material'
                if isinstance(data['systems_materials'][id_elem][id_sub], str):
                    catalogs_mat = [material[0].split(':')[0].strip() for material in UI.BEHAVIOR_A_TYPES if data['systems_materials'][id_elem][id_sub].lower() == material[0].split(':')[-1].strip().lower()]
                    if 'Default' in catalogs_mat:
                        catalogs_mat = 'Default'
                    else:
                        catalogs_mat = catalogs_mat[0]
                    sub_elem_config['name'] = f"{catalogs_mat}: {data['systems_materials'][id_elem][id_sub]}"
                    sub_elem_config['type'] = f"{catalogs_mat}: {data['systems_materials'][id_elem][id_sub]}"
                elif isinstance(data['systems_materials'][id_elem][id_sub], tuple) or isinstance(data['systems_materials'][id_elem][id_sub], list):
                    sub_elem_config['name'] = f"{data['systems_materials'][id_elem][id_sub][0]}: {data['systems_materials'][id_elem][id_sub][1].lower()}"
                    sub_elem_config['type'] = f"{data['systems_materials'][id_elem][id_sub][0]}: {data['systems_materials'][id_elem][id_sub][1].lower()}"
                else:
                    raise TypeError("Unrecognized material (type format.)")
                elem_config['subdetails'].append(sub_elem_config)
                
                sub_elem_config = {}
                sub_elem_config['id'] = 2*id_sub+2
                sub_elem_config['subtype'] = 'Surface'
                sub_elem_config['R'] = sub_elem['R']
                sub_elem_config['d'] = sub_elem['d']
                sub_elem_config['is_square'] = sub_elem['is_square']
                sub_elem_config['type'] = sub_elem['type']
                sub_elem_config['name'] = sub_elem['type']
                if 'mask_path' in sub_elem:
                    sub_elem_config['mask_path'] = sub_elem['mask_path']
                else:
                    sub_elem_config['mask_path'] = ''
                if 'params' in sub_elem:
                    for key, value in sub_elem['params'].items():
                        sub_elem_config[key] = value
                    
                elem_config['subdetails'].append(sub_elem_config)
            
            # Add last surface
            sub_elem_config = {}
            sub_elem_config['id'] = 2*len(element)+1
            sub_elem_config['subtype'] = 'Material'
            if isinstance(data['systems_materials'][id_elem][len(element)], str):
                catalogs_mat = [material[0].split(':')[0].strip() for material in UI.BEHAVIOR_A_TYPES if data['systems_materials'][id_elem][len(element)].lower() == material[0].split(':')[-1].strip().lower()]
                if 'Default' in catalogs_mat:
                    catalogs_mat = 'Default'
                else:
                    catalogs_mat = catalogs_mat[0]
                sub_elem_config['name'] = f"{catalogs_mat}: {data['systems_materials'][id_elem][len(element)]}"
                sub_elem_config['type'] = f"{catalogs_mat}: {data['systems_materials'][id_elem][len(element)]}"
            elif isinstance(data['systems_materials'][id_elem][len(element)], tuple) or isinstance(data['systems_materials'][id_elem][len(element)], list):
                sub_elem_config['name'] = f"{data['systems_materials'][id_elem][len(element)][0]}: {data['systems_materials'][id_elem][len(element)][1].lower()}"
                sub_elem_config['type'] = f"{data['systems_materials'][id_elem][len(element)][0]}: {data['systems_materials'][id_elem][len(element)][1].lower()}"
            else:
                raise TypeError("Unrecognized material (type format.)")
            elem_config['subdetails'].append(sub_elem_config)
            
            new_data['items'].append(elem_config)
        return new_data
    
    # --- File Operations ---
    def on_open_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select XYZ Config File", "", "YAML Config (*.yml *.yaml);;All Files (*)")
        if path:
            with open(path, 'r', encoding='utf-8') as f:
                data = yaml.safe_load(f)

            if ('systems_surfaces' in data) and ('systems_materials' in data):
                new_data = self.extract_config_cli(data)
                
                new_path = path.split('/')
                new_path[-1] = 'GUI_' + new_path[-1]
                new_path = '/'.join(new_path)
                self.current_yaml_path = new_path
                with open(new_path, 'w', encoding='utf-8') as f:
                    yaml.dump(new_data, f, sort_keys=False, allow_unicode=True)
            else:
                self.current_yaml_path = path
            self.load_current_file()
            self.show_list_page()

    def on_create_new(self):
        path, _ = QFileDialog.getSaveFileName(self, "Create New Config File", "", "YAML Config (*.yml *.yaml);;All Files (*)")
        if not path: return
        if not path.lower().endswith(('.yml', '.yaml')): path += '.yml'
        
        self.current_yaml_path = path
        self.current_config = get_default_config(1) # Rl = 0.0
        self.items = []
        self.profile_r_values = None
        
        if not self.save_current_file(): return
        
        self.page_list.config_header.load_config(self.current_config)
        self.refresh_list_view()
        self.set_sidebar_enabled(True)
        self.show_list_page()

    def load_current_file(self):
        config, items, profile_r, system = load_data(self.current_yaml_path)
        self.current_config = config
        self.items = items
        self.profile_r_values = profile_r
        
        self.system = system
        self.page_profile.system = self.system
        if self.system is not None:
            try:
                self.page_profile.redraw_current()
            except:
                pass
        self.page_profile_s.system = self.system
        if self.system is not None:
            try:
                self.page_profile_s.draw_plot()
            except:
                pass
        if self.system is not None:
            self.page_profile_r.system = self.system.copy_system()
        else:
            self.page_profile_r.system = None
        
        is_new_format = not (Keys.CFG_RL in config and config[Keys.CFG_RL] == -100.0)
        
        if is_new_format:
            for item in self.items: item.setdefault("subdetails", [])
            self.set_sidebar_enabled(True)
        else:
            self.set_sidebar_enabled(False)
            
        self.page_list.config_header.load_config(self.current_config)
        self.refresh_list_view()
        
        self.page_detail.set_global_config(self.current_config)

        # Sync Profile R Page
        if self.profile_r_values is not None:
            self.page_profile_r.generated_values = np.array(self.profile_r_values)
            self.page_profile_r.update_preview_from_memory()
        else:
            self.page_profile_r.generated_values = None
            self.page_profile_r.grp_preview.setVisible(False)

    def save_current_file(self):
        # Pass current profile R values from page (might be updated via dialog)
        lo_data = self.page_profile_r.generated_values
        success, system = save_data(self.current_yaml_path, self.current_config, self.items, lo_data)
        self.system = system
        self.page_profile.system = self.system
        if self.system is not None:
            try:
                self.page_profile.redraw_current()
            except:
                pass
        self.page_profile_s.system = self.system
        if self.system is not None:
            try:
                self.page_profile_s.draw_plot()
            except:
                pass
            
        if self.system is not None:
            self.page_profile_r.system = self.system.copy_system()
        else:
            self.page_profile_r.system = None
        return success

    # --- Config ---
    @Slot(dict)
    def on_config_changed(self, new_config):
        self.current_config = new_config
        self.save_current_file() # Auto-save global config
        
        # Push to DetailPage if visible
        # if self.stack.currentWidget() == self.page_detail:
        self.page_detail.set_global_config(new_config)
        
        # 3. Also update Profile R page if needed (optional)
        # self.page_profile_r.update_something(...)

    # --- List Page Slots ---
    @Slot(int)
    def on_edit_item(self, index):
        if 0 <= index < len(self.items): self.show_detail_page(index)

    @Slot()
    def on_add_item(self):
        self.show_detail_page(-1)

    @Slot(int, str)
    def on_inline_item_rename(self, index, new_name):
        if 0 <= index < len(self.items) and new_name.strip():
            self.items[index]["name"] = new_name.strip()
            self.save_current_file()
        elif not new_name.strip():
            self.refresh_list_view() # Revert

    @Slot(int)
    def on_delete_item(self, index):
        if not (0 <= index < len(self.items)): return
        item_name = self.items[index].get('name', f'Item #{index}')
        if not confirm_delete(self, UI.MSG_DELETE_TITLE, UI.MSG_DELETE_ITEM_CONFIRM.format(item_name)): return
        
        self.items.pop(index)
        if self.save_current_file(): self.show_list_page()
        else: QMessageBox.critical(self, UI.MSG_SAVE_ERROR, UI.MSG_SAVE_FAILED.format("Delete failed"))

    @Slot(str)
    def on_import_item(self, file_path):
        try:
            # with open(file_path, 'r', encoding='utf-8') as f: data = yaml.safe_load(f)
            # if not data or not isinstance(data, dict): raise ValueError("YAML root must be a dictionary.")
            
            # max_id = max([i.get("id", 0) for i in self.items], default=0)
            # new_item = {
            #     "id": max_id + 1,
            #     "name": data.get("name", f"Imported Item {max_id + 1}"),
            #     "ip": data.get("ip", "0.0.0.0"),
            #     "port": int(data.get("port", 5000)),
            #     "enabled": bool(data.get("enabled", False)),
            #     "tags": data.get("tags", ""),
            #     "subdetails": data.get("subdetails", [])
            # }
            # # Sanitize subdetails
            # for sub in new_item["subdetails"]:
            #     if "id" not in sub: sub["id"] = max([s.get("id", 0) for s in new_item["subdetails"]], default=0) + 1
            #     sub.setdefault(Keys.ITM_BEHAVIOR, Keys.ITM_BEHAVIOR_B_LABEL if "type" in sub and any(v["type"] == sub["type"] for v in SUBDETAIL_VARIANTS.values()) else Keys.ITM_BEHAVIOR_A_LABEL)

            # self.items.append(new_item)
            # if self.save_current_file():
            #     self.refresh_list_view()
            #     self.statusBar().showMessage(UI.MSG_IMPORT_SUCCESS.format(new_item['name']), 3000)
            # else: self.items.pop(); QMessageBox.critical(self, UI.MSG_SAVE_ERROR, UI.MSG_SAVE_FAILED.format("Import save failed"))
            
            
            
            # if ".zmx" in str(file_path):
            #     lens_zmx = do.Lensgroup(device=self.current_config['config']['device'])
            #     surfaces, materials = lens_zmx.read_zmx(str(file_path), False)
            #     d_last = surfaces[-1].d
            #     r_last = surfaces[-1].r
            # else:
            #     surfaces, materials, r_last, d_last = lens_zmx.read_lensfile(str(file_path))            
            # d_sensor = d_last + self.surfaces[-1].d
            
            # max_id = max([i.get("id", 0) for i in self.items], default=0)
            # new_item = {'d_sensor_elem' : d_sensor,
            #             'film_size_elem':lens_zmx.film_size,
            #             'pixel_size_elem': lens_zmx.pixel_size,
            #             'name' : f"Imported Object {max_id+1}",
            #             'id' : max_id+1,
            #             'origin': [lens_zmx.origin[0], lens_zmx.origin[1], lens_zmx.origin[2]],
            #             'shift': [lens_zmx.shift[0], lens_zmx.shift[1], lens_zmx.shift[2]],
            #             'theta': [lens_zmx.theta_x, lens_zmx.theta_y, lens_zmx.theta_z],
            #             'rotation_order' : lens_zmx.rotation_order}
            # subs = []
            import_setup = [{'type': 'Import',
                 'params': {
                     'file_path': file_path,  # File path 
                 },
                 'd': 0.,            # d: Distance to origin (in mm)
                 'R': 10000.,
                 'is_square' : False,
                }]
            import_materials = ['air', 'air']   # Placeholder materials, need two of them, but they will be changed by the class

            print(self.current_config)
            data = {'device': self.current_config['device'],
                    'save_dir': self.current_config['save_dir'],
                    'relative': self.current_config['relative'],
                    'list_r_last':   [self.current_config['R_last']],
                    'list_d_sensor': [self.current_config['d_sensor']['values']],
                    'list_film_size' : [self.current_config['film_size']['values']],
                    'list_pixel_size': [self.current_config['pixel_size']['values']],
                    'wavelengths': [400.0],
                    'systems_surfaces': [import_setup],
                    'systems_materials': [import_materials],
                    'list_origin': [[0., 0., 0.]],
                    'list_shift': [[0., 0., 0.]],
                    'list_theta_x': [0.],
                    'list_theta_y': [0.],
                    'list_theta_z': [0.],
                    'list_rotation_order': ['xyz']}
            
            new_data = self.extract_config_cli(data)
            new_item = new_data['items'][0]
            
            max_id = max([i.get("id", 0) for i in self.items], default=0)
            new_item['id'] = max_id + 1
            new_item['name'] = data.get("name", f"Imported Object {max_id + 1}")
            
            self.items.append(new_item)
            if self.save_current_file():
                self.refresh_list_view()
                self.page_detail.on_save_clicked()
                self.statusBar().showMessage(UI.MSG_IMPORT_SUCCESS.format(new_item['name']), 3000)
            else: self.items.pop(); QMessageBox.critical(self, UI.MSG_SAVE_ERROR, UI.MSG_SAVE_FAILED.format("Import save failed"))
            
        except Exception as e:
            QMessageBox.critical(self, UI.MSG_IMPORT_ERROR, f"{UI.MSG_SAVE_FAILED.format(e)}")

    # --- Detail Page Slots ---
    @Slot(dict)
    def on_auto_commit_parent(self, parent_data):
        """Triggered by DetailPage when first Behavior A subdetail added to a new parent."""
        parent_idx = self.page_detail.current_parent_index
        
        if parent_idx == -1:
            max_id = max([i.get("id", [0,0,0])[0] for i in self.items], default=0) # Crude fallback
            # Initialize as 3-float vector
            parent_data["id"] = [float(max_id + 1), 0.0, 0.0] 
            self.items.append(parent_data)
            new_index = len(self.items) - 1
        else:
            parent_data["id"] = self.items[parent_idx].get("id", parent_idx + 1)
            self.items[parent_idx] = parent_data
            new_index = parent_idx

        success = self.save_current_file()
        self.page_detail.auto_commit_done.emit(success, new_index)

    @Slot(dict, int)
    def on_save_item(self, data_dict, index):
        """Explicit Save/Update clicked."""
        if index == -1:
            max_id = max([i.get("id", 0) for i in self.items], default=0)
            data_dict["id"] = max_id + 1
            self.items.append(data_dict)
        else:
            data_dict["id"] = self.items[index].get("id", index + 1)
            self.items[index] = data_dict
        
        if self.save_current_file():
            QMessageBox.information(self, UI.BTN_OK, UI.MSG_SAVE_SUCCESS)
            self.show_list_page()
        else:
            QMessageBox.critical(self, UI.MSG_SAVE_ERROR, UI.MSG_SAVE_FAILED.format("Disk write error"))

    @Slot(int)
    def on_delete_sub_detail_from_detail(self, sub_idx):
        parent_idx = self.page_detail.current_parent_index
        if parent_idx == -1: 
            # Unsaved parent (should not happen if auto-commit works, but safety)
            sub_list = self.page_detail.current_parent_data.get("subdetails", [])
            if 0 <= sub_idx < len(sub_list):
                if confirm_delete(self, UI.MSG_DELETE_SUB_TITLE, UI.MSG_DELETE_SUB_CONFIRM.format(sub_list[sub_idx].get('name', ''))):
                    sub_list.pop(sub_idx)
                    self.page_detail.sub_list_widget.populate(sub_list)
                    self.page_detail._update_toggle_state()
            return
        self._delete_sub_detail_confirmed(parent_idx, sub_idx)

    # --- SubDetail Page Slots ---
    @Slot(dict, int, int, str)
    def on_open_sub_detail(self, sub_data, parent_idx, sub_idx, variant_key=""):
        self.show_sub_detail_page(sub_data, parent_idx, sub_idx, variant_key)

    @Slot(int)
    def on_add_sub_detail(self, parent_idx):
        empty_sub = {"id": 0, "name": "", "description": "", "value": 0, "active": False}
        self.show_sub_detail_page(empty_sub, parent_idx, -1)

    @Slot(dict, int, int)
    def on_save_sub_detail(self, sub_data, parent_idx, sub_idx):
        if not (0 <= parent_idx < len(self.items)):
            QMessageBox.critical(self, UI.MSG_SAVE_ERROR, "Parent item missing."); return
        parent_item = self.items[parent_idx]
        sub_list = parent_item.setdefault("subdetails", [])
        sub_data[Keys.ITM_BEHAVIOR] = Keys.ITM_BEHAVIOR_B_LABEL
        
        if sub_idx == -1:
            max_sid = max([s.get("id", 0) for s in sub_list], default=0)
            sub_data["id"] = max_sid + 1; sub_list.append(sub_data)
        else:
            if 0 <= sub_idx < len(sub_list):
                sub_data["id"] = sub_list[sub_idx].get("id", sub_idx + 1); sub_list[sub_idx] = sub_data
        
        if self.save_current_file():
            # Sync DetailPage memory & UI
            self.page_detail.current_parent_data["subdetails"] = sub_list
            self.page_detail.sub_list_widget.populate(sub_list)
            self.page_detail._update_toggle_state()
            self.show_detail_page(parent_idx) # Return to Detail Page
            self.statusBar().showMessage(UI.MSG_SUB_SAVE_SUCCESS.format(sub_data['name']), 2000)
        else:
            QMessageBox.critical(self, UI.MSG_SAVE_ERROR, UI.MSG_SAVE_FAILED.format("Sub-detail save failed"))

    @Slot()
    def on_cancel_sub_detail(self):
        parent_idx = self.page_detail.current_parent_index
        if parent_idx != -1: self.show_detail_page(parent_idx)
        else: self.stack.setCurrentIndex(self.IDX_DETAIL)

    @Slot()
    def on_cancel_detail(self):
        self.show_list_page() # Discard or return

    @Slot(int, int)
    def on_delete_sub_detail_from_editor(self, parent_idx, sub_idx):
        self._delete_sub_detail_confirmed(parent_idx, sub_idx)

    def _delete_sub_detail_confirmed(self, parent_idx, sub_idx):
        if not (0 <= parent_idx < len(self.items)): return
        parent_item = self.items[parent_idx]
        sub_list = parent_item.get("subdetails", [])
        if not (0 <= sub_idx < len(sub_list)): return

        name = sub_list[sub_idx].get('name', 'SubDetail')
        if not confirm_delete(self, UI.MSG_DELETE_SUB_TITLE, UI.MSG_DELETE_SUB_CONFIRM.format(name)): return

        sub_list.pop(sub_idx)
        
        if self.save_current_file():
            self.statusBar().showMessage(f"Deleted sub-detail '{name}'.", 3000)
            # Refresh UI based on current view
            if self.stack.currentWidget() == self.page_sub_detail:
                self.show_detail_page(parent_idx)
            elif self.stack.currentWidget() == self.page_detail:
                self.page_detail.current_parent_data["subdetails"] = sub_list
                self.page_detail.sub_list_widget.populate(sub_list)
                self.page_detail._update_toggle_state()
            else:
                self.show_list_page()
        else:
            QMessageBox.critical(self, UI.MSG_SAVE_ERROR, UI.MSG_SAVE_FAILED.format("Delete sub-detail save failed"))

# ==========================================
# ENTRY POINT
# ==========================================
if __name__ == "__main__":
    # 1. OpenGL Context Sharing (Required for PyVistaQt)
    QApplication.setAttribute(Qt.AA_ShareOpenGLContexts, True)
    # 2. Force XCB on Linux Wayland to avoid VTK crashes
    if sys.platform.startswith("linux"):
        os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setFont(QFont("Segoe UI", 10))
    
    # Load External QSS
    load_stylesheet(app, "styles.qss")

    win = MainWindow()
    win.show()
    sys.exit(app.exec())
