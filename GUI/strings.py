# Keys for config and shown text to the user
from GUI.utils import create_catalog


# ==========================================
# FILE & CONFIG KEYS (Internal IDs)
# ==========================================
class Keys:
    # YAML Structure
    YAML_LIST_KEY = "items"
    YAML_CONFIG_KEY = "config"
    YAML_PROFILE_R_KEY = "wavelengths"
    
    # Default Files
    DEFAULT_YAML_FILE = "data.yml"
    DEFAULT_TOOLTIPS_FILE = "tooltips.json"

    #### Schema Field Keys
    # Global Config
    CFG_DS = "d_sensor"
    CFG_FS = "film_size"
    CFG_PS = "pixel_size"
    CFG_REL = "relative"
    CFG_RL = "R_last"
    CFG_DEVICE = "device"
    CFG_SM = "use_sellmeier"
    CFG_SD = "save_dir"

    # Parent Item
    ITM_R = "theta"
    ITM_O = "origin"
    ITM_S = "shift"
    ITM_DS = "d_sensor_elem"
    ITM_FS = "film_size_elem"
    ITM_PS = "pixel_size_elem"
    ITM_RO = "rotation_order"
    ITM_SUBDETAILS = "subdetails"
    ITM_BEHAVIOR = "subtype"
    ITM_BEHAVIOR_A_LABEL = "Material"
    ITM_BEHAVIOR_B_LABEL = "Surface"
    ITM_TYPE = "type"

    # SubDetail Common
    SUB_D = "d"
    SUB_NAME = "name"
    SUB_R = "R"
    SUB_SQ = "is_square"

# ==========================================
# UI STRINGS (Labels, Titles, Buttons, Messages)
# ==========================================
class UI:
    # Config Header Labels
    CFG_DS_LABEL = "Distance to Sensor"
    CFG_FS_LABEL = "Film Shape"
    CFG_PS_LABEL = "Pixel Size"
    CFG_REL_LABEL = "Relative Positioning"
    CFG_RL_LABEL = "Radius Sensor"
    CFG_DEVICE_LABEL = "Device"
    CFG_SM_LABEL = "Use Sellmeier Law"
    CFG_SD_LABEL = "Save Directory"

    # Item Labels
    ITM_T_LABEL = "Rotation"
    ITM_O_LABEL = "Origin"
    ITM_S_LABEL = "Shift"
    ITM_DS_LABEL = "Distance to Sensor"
    ITM_FS_LABEL = "Film Shape"
    ITM_PS_LABEL = "Pixel Size"
    ITM_RO_LABEL = "Rotation Order"

    # SubDetail Labels
    SUB_D_LABEL = "Distance"
    SUB_NAME_LABEL = "Name"
    SUB_R_LABEL = "Radius"
    SUB_SQ_LABEL = "Is Square ?"
    
    # --- Window / App ---
    APP_TITLE = "FROMAGE Config Manager"

    # --- Sidebar Navigation ---
    NAV_HOME = "Home"
    NAV_ITEMS = "Optical System"
    NAV_PROFILE = "Preview"
    NAV_PROFILE_S = "Spot Diagrams"
    NAV_PROFILE_R = "Render"

    # --- Home Page ---
    HOME_OPEN_FILE = "Select a FROMAGE config file"
    HOME_CREATE_NEW = "Create a system from scratch"

    # --- List Page (Items) ---
    LIST_TITLE = "Optical System"
    LIST_ADD_BTN = "+ Add new Optical Element"
    LIST_IMPORT_BTN = "Import"
    LIST_EMPTY_STATE = "No items yet. Click 'Add new Optical Element' to begin."
    
    # Item Card
    CARD_EDIT = "Edit"
    CARD_DELETE = "Delete"
    CARD_STATUS_ON = "🟢"
    CARD_STATUS_OFF = "🔴"

    # --- Config Header (Global Settings) ---
    CONFIG_GROUP_TITLE = "Global Configuration"
    CONFIG_ENABLE_CHK = "Enable"
    CONFIG_BROWSE_BTN = "📁"
    CONFIG_BROWSE_MASK_BTN = "📁"
    CONFIG_DIR_PLACEHOLDER = "Select directory..."
    CONFIG_PATH_MASK_PLACEHOLDER = "Select path..."

    # --- Detail Page (Parent Item) ---
    DETAIL_TITLE_NEW = "+ Add New Item"
    DETAIL_TITLE_EDIT = "Editing: {}"
    DETAIL_SAVE_NEW = "Save Parent Item"
    DETAIL_SAVE_UPDATE = "Update Optical Element"
    DETAIL_CANCEL = "Cancel"
    DETAIL_DELETE_ITEM = "Delete Item"
    DETAIL_NAME_PLACEHOLDER = "Optical Element Name"
    
    # Sub-Detail Section
    SUBDETAIL_GROUP_TITLE = "Surfaces and Materials"
    SUBDETAIL_ADD_A = "+ Add Material"
    SUBDETAIL_ADD_B = "+ Add Surface"
    SUBDETAIL_ADD_A_TIP = "Adds a material"
    SUBDETAIL_ADD_B_TIP = "Opens editor for surface configuration"
    SUBDETAIL_EDIT = "Edit"
    SUBDETAIL_DELETE = "Delete"
    SUBDETAIL_DELETE_VISIBLE_TIP = "Only last sub-detail can be deleted"

    # --- Dialogs: Add Sub-Detail Selection ---
    DLG_ADD_A_TITLE = "Add Material"
    DLG_ADD_B_TITLE = "Add Surface"
    DLG_SELECT_PROMPT = "Select a <b>{}</b> to add:"
    DLG_SEARCH_PLACEHOLDER = "Type to filter..."
    DLG_SELECT_BTN = "Select"
    DLG_CANCEL_BTN = "Cancel"
    DLG_TYPE_LABEL = "Material"
    DLG_VARIANT_LABEL = "Surface"
    
    catalog = create_catalog(['CDGM', 'Hikari', 'Hoya', 'Ohara', 'Schott', 'Sumita'])

    # --- Behavior A Types (Display Labels) ---
    BEHAVIOR_A_TYPES = [
        (entry[0] + ": " + entry[1], entry[0] + ": " + entry[1]) for entry in catalog
    ]

    # --- Behavior B Variants (Display Labels) ---
    BEHAVIOR_B_VARIANTS = {
        "ThinLens": "ThinLens",
        "ThinLenslet": "ThinLenslet",
        "Aspheric" : "Aspheric",
        "XYPolynomial" : "XYPolynomial",
        "Mesh" : "Mesh",
        "Mirror": "Mirror",
    }

    # --- Sub-Detail Editor Page ---
    SUB_EDIT_TITLE_NEW = "+ Add New Surface"
    SUB_EDIT_TITLE_EDIT = "Editing Surface"
    SUB_EDIT_CHANGE_TYPE = "Change Type..."
    SUB_EDIT_SAVE = "Save Surface"
    SUB_EDIT_DELETE = "Delete Surface"
    SUB_EDIT_NAME_PLACEHOLDER = "Surface Name"

    # --- Behavior A Edit Dialog ---
    DLG_EDIT_A_TITLE = "Edit Material"
    DLG_EDIT_A_SAVE = "Save"
    DLG_EDIT_A_CANCEL = "Cancel"
    # Fields for specific A types
    FIELD_DESCRIPTION = "Description"
    FIELD_LEVEL = "Level"
    FIELD_TIMESTAMP = "Timestamp"
    FIELD_EVENT = "Event Name"
    FIELD_TAG_VALUE = "Tag Value"
    FIELD_COLOR = "Color (Hex)"
    LOG_LEVELS = ["DEBUG", "INFO", "WARNING", "ERROR"]

    # --- Messages / Validation ---
    MSG_VALIDATION_NAME_EMPTY = "Parent Item Name cannot be empty."
    MSG_VALIDATION_SUB_NAME_EMPTY = "Name required"
    MSG_SAVE_REQUIRED = "Parent Item needs a Name to save sub-details."
    MSG_SAVE_FAILED = "Failed to save file:\n{}"
    MSG_LOAD_FAILED = "Failed to load file:\n{}"
    MSG_YAML_ERROR = "YAML Error"
    MSG_SAVE_ERROR = "Save Error"
    MSG_IMPORT_ERROR = "Import Error"
    MSG_LOAD_ERROR = "Load Error"
    MSG_DELETE_ITEM_CONFIRM = "Permanently delete <b>'{}'</b> and all its sub-details?"
    MSG_DELETE_SUB_CONFIRM = "Permanently delete <b>'{}'</b>?"
    MSG_DELETE_TITLE = "Delete Item"
    MSG_DELETE_SUB_TITLE = "Delete Sub-Detail"
    MSG_SAVE_SUCCESS = "Item saved."
    MSG_SUB_SAVE_SUCCESS = "Sub-Detail '{}' saved."
    MSG_IMPORT_SUCCESS = "Item '{}' imported successfully."
    MSG_NO_FILE_SELECTED = "No file selected"
    MSG_MISSING_FILE_T = "You need to give a File T first."
    MSG_ARRAY_3D_REQUIRED = "Array must be 3D (H,W,C), got {}D shape {}"
    MSG_NO_DATA_LO = "Run LO first to generate values."
    MSG_DIST_STATUS_UNINIT = "Uninitialized (all zeros). Click a distribution button above."
    MSG_DIST_STATUS_INIT = "Initialized with <b>{}</b> law (Min={}, Max={}). Values editable below."
    MSG_DIST_STATUS_LOADED = "Loaded previous values. Edit or Re-initialize."
    MSG_FILE_LOADED = "Loaded: {} (Shape: {})"

    # --- Profile Page (General) ---
    PROFILE_PARAMS_TITLE = "Rays Parameters"
    PROFILE_VIEW_MODE = "View Mode"
    PROFILE_BTN_2D = "2D Plot"
    PROFILE_BTN_3D = "3D Plot"
    PROFILE_RESET = "↺ Reset Defaults"
    PROFILE_PARAM_X = "X (mm)"
    PROFILE_PARAM_Y = "Y (mm)"
    PROFILE_PARAM_Z = "Wavelength (nm)"
    PROFILE_PARAM_N = "N rays circles"
    PROFILE_PARAM_N_TIP = "Number of hexapolar circles used to determine rays direction. Total number of ray is then 1 + 3N(N-1)"
    PROFILE_PARAM_NUM_AP = "Numerical Aperture (rad)"
    PROFILE_PARAM_NUM_AP_TIP = "Numerical Aperture used for the hexapolar distribution of rays"
    PROFILE_PLOT_TITLE = "Waiting on System..."
    PROFILE_INITIALIZED_PLOT_TITLE = "System Plot in 2D"
    PROFILE_PLOT_XLABEL = "Time"
    PROFILE_PLOT_YLABEL = "Amplitude"

    # --- Profile S Page ---
    PROFILE_S_TITLE = "Spot Diagram Parameters"
    PROFILE_S_X = "X (mm)"
    PROFILE_S_Y = "Y (mm)"
    PROFILE_S_W = "Wavelength (nm)"
    PROFILE_S_NUM_AP = "Numerical Aperture (rad)"
    PROFILE_S_NUM_AP_TIP = "Numerical Aperture used for the hexapolar distribution of rays"
    PROFILE_S_PLOT_TITLE = "Waiting on System..."
    PROFILE_S_INITIALIZED_PLOT_TITLE = "Spot Diagram"

    # --- Profile R Page ---
    PROFILE_R_TITLE = "Rendering: Load Texture & Wavelengths"
    PROFILE_R_STEP1 = "Step 1: Select Texture File (Shape H,W,C)"
    PROFILE_R_BROWSE = "📁  Browse..."
    PROFILE_R_BTN_LO = "Wavelengths"
    PROFILE_R_PARAM_NR = "Number of rays"
    PROFILE_R_PARAM_NR_TIP = "Number of rays per detector pixel per wavelength, sampled randomly in the distribution"
    PROFILE_R_PARAM_NUMAP = "Numerical Aperture (rad)"
    PROFILE_R_PARAM_NUMAP_TIP = "Numerical Aperture used for the hexapolar distribution of rays"
    PROFILE_R_BTN_LAUNCH = "Start Rendering"
    PROFILE_R_PREVIEW_TITLE = "Wavelengths Preview (First 10)"
    PROFILE_R_PLOT_TITLE = "Rendered Acquisition"
    PROFILE_R_PLOT_XLABEL = "Value"
    PROFILE_R_PLOT_YLABEL = "Density"
    PROFILE_R_EMPTY_PLOT = "Click 'Rendering' after choosing wavelengths\nto view acquisition"

    # --- Distribution Dialog ---
    DIST_DLG_TITLE = "Wavelength Distribution Editor"
    DIST_GRP_INIT = "Initialization"
    DIST_GRP_LIST = "Values (Editable)"
    DIST_MIN = "Min:"
    DIST_MAX = "Max:"
    DIST_BTN_LINEAR = "Linear"
    DIST_BTN_SQUARE = "Square (Poly 2)"
    DIST_BTN_FULLSCREEN = "Open Fullscreen Editor..."
    DIST_FULLSCREEN_TITLE = "Fullscreen Value Editor"
    DIST_STATUS_LABEL = "Status: {}"

    # --- Toolbar / Generic ---
    TOOLBAR_HOME = "Home"
    BTN_OK = "Ok"
    BTN_CANCEL = "Cancel"
    BTN_YES_DELETE = "Yes, Delete"
