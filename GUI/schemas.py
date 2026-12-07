# Defines the data schemas of the GUI.
# Maps internal keys to UI labels (from strings.py) and widget types.
from GUI.strings import Keys, UI

# ==========================================
# GLOBAL CONFIG SCHEMA (Header)
# ==========================================
CONFIG_SCHEMA = {
    Keys.CFG_DS:     {"label": UI.CFG_DS_LABEL, "type": "fixcheck", "spin_count": 1, "min": 0.0, "max": 1000.0, "decimals": 6, "value_type": "float"},
    Keys.CFG_FS:     {"label": UI.CFG_FS_LABEL, "type": "fixcheck", "spin_count": 2, "min": -2147483648, "max": 2147483647},
    Keys.CFG_PS:     {"label": UI.CFG_PS_LABEL, "type": "fixcheck", "spin_count": 1, "min": 0.0, "max": 1000.0, "decimals": 6, "value_type": "float"},
    Keys.CFG_REL:    {"label": UI.CFG_REL_LABEL, "type": "bool"},
    Keys.CFG_RL:     {"label": UI.CFG_RL_LABEL, "type": "float", "min": 0.0, "max": 1e9, "decimals": 4},
    Keys.CFG_DEVICE: {"label": UI.CFG_DEVICE_LABEL, "type": "device_combo"},
    Keys.CFG_SM:     {"label": UI.CFG_SM_LABEL, "type": "bool", },
    Keys.CFG_SD:     {"label": UI.CFG_SD_LABEL, "type": "dir_path"},
}

# ==========================================
# PARENT ITEM SCHEMA (Main List)
# ==========================================
FIELD_SCHEMA = {
    Keys.ITM_R:      {"label": UI.ITM_T_LABEL, "type": "vector_float", "count": 3, "decimals": 4, "labels": ["X", "Y", "Z"], "readonly": False},
    Keys.ITM_O:    {"label": UI.ITM_O_LABEL, "type": "vector_float", "count": 3, "decimals": 4, "labels": ["X", "Y", "Z"], "readonly": False},
    Keys.ITM_S:      {"label": UI.ITM_S_LABEL, "type": "vector_float", "count": 3, "decimals": 4, "labels": ["X", "Y", "Z"], "readonly": False},
    Keys.ITM_RO: {"label": UI.ITM_RO_LABEL, "type": "combo", "items": ["XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX"]},
    Keys.ITM_DS:    {"label": UI.ITM_DS_LABEL, "type": "float", "min": -1e9, "max": 1e9, "decimals": 4},
    Keys.ITM_FS: {"label": UI.ITM_FS_LABEL, "type": "vector_float", "count": 2, "decimals": 0, "value_type": "int", "labels": ["X", "Y"]},
    Keys.ITM_PS:    {"label": UI.ITM_PS_LABEL, "type": "float", "min": -1e9, "max": 1e9, "decimals": 4},

}

# ==========================================
# SUB-DETAIL BASE SCHEMA (Fallback)
# ==========================================
SUBDETAIL_SCHEMA = {
    Keys.SUB_D:          {"label": UI.SUB_D_LABEL, "type": "float", "min": -1e9, "max": 1e9, "decimals": 4},
    Keys.SUB_NAME:        {"label": UI.SUB_NAME_LABEL, "type": "string"},
    Keys.SUB_R:        {"label": UI.SUB_R_LABEL, "type": "float", "min": -1e9, "max": 1e9, "decimals": 4},
    Keys.SUB_SQ:       {"label": UI.SUB_SQ_LABEL, "type": "bool"},
    "Mask":            {"label": "Mask", "type": "mask_path"}
}

BEHAVIOR_A_TYPES = UI.BEHAVIOR_A_TYPES  

# ==========================================
# BEHAVIOR B: VARIANT SCHEMAS
# ==========================================
SUBDETAIL_VARIANTS = {
    "ThinLens": {
        "label": UI.BEHAVIOR_B_VARIANTS["ThinLens"],
        "type": "ThinLens",
        "schema": {
            Keys.SUB_NAME:         {"label": UI.SUB_NAME_LABEL, "type": "string"},
            Keys.SUB_D:           {"label": UI.SUB_D_LABEL, "type": "float", "min": -1e9, "max": 1e9, "decimals": 4},
            Keys.SUB_R:           {"label": UI.SUB_R_LABEL, "type": "float", "min": -1e9, "max": 1e9, "decimals": 4},
            Keys.SUB_SQ:      {"label": UI.SUB_SQ_LABEL, "type": "bool"},
            "f": {"label": "Focal Distance", "type": "float", "min": 0, "max": 1e9, "decimals": 4},
            "mask_path":            {"label": "Mask", "type": "mask_path"},
        }
    },
    "ThinLenslet": {
            "label": UI.BEHAVIOR_B_VARIANTS["ThinLenslet"],
            "type": "ThinLenslet",
            "schema": {
                Keys.SUB_NAME:         {"label": UI.SUB_NAME_LABEL, "type": "string"},
                Keys.SUB_D:           {"label": UI.SUB_D_LABEL, "type": "float", "min": -1e9, "max": 1e9, "decimals": 4},
                Keys.SUB_R:           {"label": UI.SUB_R_LABEL, "type": "float", "min": -1e9, "max": 1e9, "decimals": 4},
                Keys.SUB_SQ:      {"label": UI.SUB_SQ_LABEL, "type": "bool"},
                "r0": {"label": "Radius Lenslet", "type": "float", "min": 0, "max": 1e9, "decimals": 4},
                "c0": {"label": "Lenslet Position", "type" : "vector_float", "count": 2, "decimals": 4, "labels": ["X", "Y"]},
                "f": {"label": "Focal Distance", "type": "float", "min": 0, "max": 1e9, "decimals": 4},
                "mask_path":            {"label": "Mask", "type": "mask_path"},
            }
        },
    "Aspheric": {
                "label": UI.BEHAVIOR_B_VARIANTS["Aspheric"],
                "type": "Aspheric",
                "schema": {
                    Keys.SUB_D:           {"label": UI.SUB_D_LABEL, "type": "float", "min": -1e9, "max": 1e9, "decimals": 4},
                    Keys.SUB_NAME:         {"label": UI.SUB_NAME_LABEL, "type": "string"},
                    Keys.SUB_R:           {"label": UI.SUB_R_LABEL, "type": "float", "min": -1e9, "max": 1e9, "decimals": 4},
                    Keys.SUB_SQ:      {"label": UI.SUB_SQ_LABEL, "type": "bool"},
                    "c" : {"label": "Surface curvature", "type": "float", "min": -1e9, "max": 1e9, "decimals": 4},
                    "k" : {"label": "Conic coefficient", "type": "float", "min": -1e9, "max": 1e9, "decimals": 4},
                    "ai" : {"label": "Aspheric Coefficients", "type": "list", "header": "Coefficient Values",
        "item_type": "float",
        "default": [0.0]},
                    "mask_path":            {"label": "Mask", "type": "mask_path"},
                }
            },
    "XYPolynomial": {
                    "label": UI.BEHAVIOR_B_VARIANTS["XYPolynomial"],
                    "type": "XYPolynomial",
                    "schema": {
                        Keys.SUB_D:           {"label": UI.SUB_D_LABEL, "type": "float", "min": -1e9, "max": 1e9, "decimals": 4},
                        Keys.SUB_NAME:         {"label": UI.SUB_NAME_LABEL, "type": "string"},
                        Keys.SUB_R:           {"label": UI.SUB_R_LABEL, "type": "float", "min": -1e9, "max": 1e9, "decimals": 4},
                        Keys.SUB_SQ:      {"label": UI.SUB_SQ_LABEL, "type": "bool"},
                        "J" : {"label": "Polynom Degree", "type": "int", "min": 1, 
                        "max": 50, 
                        "default": 1,},
                        "ai_p" : {"label": "Polynom coefficients", "type": "pcoeff", "linked_param": "J", "decimals": 4,
                        "min": -1e6,
                        "max": 1e6,
                        "default": []},                  
                        "b" : {"label": "Coefficient b", "type": "float", "min": -1e9, "max": 1e9, "decimals": 4},
                        "mask_path":            {"label": "Mask", "type": "mask_path"},
                    }
                },
    "Mesh": {
                "label": UI.BEHAVIOR_B_VARIANTS["Mesh"],
                "type": "Mesh",
                "schema": {
                    Keys.SUB_D:           {"label": UI.SUB_D_LABEL, "type": "float", "min": -1e9, "max": 1e9, "decimals": 4},
                    Keys.SUB_NAME:         {"label": UI.SUB_NAME_LABEL, "type": "string"},
                    Keys.SUB_R:           {"label": UI.SUB_R_LABEL, "type": "float", "min": -1e9, "max": 1e9, "decimals": 4},
                    Keys.SUB_SQ:      {"label": UI.SUB_SQ_LABEL, "type": "bool"},
                    "c_m":            {"label": "Mesh Values", "type": "mask_path"},
                    "size": {"label": "Mesh Size", "type": "vector_float", "count": 2, "value_type": "int","labels": ["X", "Y"]},
                    "mask_path":            {"label": "Mask", "type": "mask_path"},
                }
            },
    "Mirror": {
            "label": UI.BEHAVIOR_B_VARIANTS["Mirror"],
            "type": "Mirror",
            "schema": {
                Keys.SUB_D:           {"label": UI.SUB_D_LABEL, "type": "int", "readonly": True},
                Keys.SUB_NAME:         {"label": UI.SUB_NAME_LABEL, "type": "string"},
                Keys.SUB_R:           {"label": UI.SUB_R_LABEL, "type": "float", "min": -1e9, "max": 1e9, "decimals": 4},
                Keys.SUB_SQ:      {"label": UI.SUB_SQ_LABEL, "type": "bool"},
                "mask_path":            {"label": "Mask", "type": "mask_path"},
            }
        },
}