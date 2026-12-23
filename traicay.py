"""Chay:  python traicay.py     roi mo  http://localhost:5000
"""
import json
import math
import os
import queue
import re
import sys
import threading
import time
from collections import Counter, deque
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import serial
import serial.tools.list_ports
import hmac
import secrets
import smtplib
from email.message import EmailMessage

from flask import Flask, Response, g, jsonify, redirect, render_template, request

import db

try:
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    sys.stderr.reconfigure(encoding="utf-8", line_buffering=True)
except Exception:
    pass

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)
SCENARIO_FILE = os.path.join(DATA_DIR, "scenarios.json")
CONFIG_FILE = os.path.join(DATA_DIR, "config.json")

# ============================================================================
# CAU HINH
# ============================================================================
MODEL_PATH = os.path.join(BASE_DIR, "phanloai.pt")   # model YOLOv8
SERVER_HOST = "0.0.0.0"
SERVER_PORT = 5000
DEFAULT_BAUD = 115200

SERVO_NAMES = ["Base", "Shoulder", "Elbow", "Wrist", "Gripper", "Tool Rotate"]
GRIPPER_INDEX = SERVO_NAMES.index("Gripper")
SERVO_COUNT = 6
MAX_STEPS = 30
MAX_RUN_PAYLOAD = 740          # firmware ESP32 moi doc duoc lenh toi 767 ky tu (bo dem 768), chua du phong cho "RUN:"

# ----------------------------------------------------------------------------
# 3 NHOM RAC. Moi nhom co 1 thung rieng -> 1 kich ban THA (pha 2).
#   id             nhan hien thi     mau BGR (ve tren video)  mau web
# ----------------------------------------------------------------------------
CATEGORIES = [
    ("tao",            "Táo",              (68, 68, 239),   "#f87171"),
    ("chanh",          "Chanh",            (0, 220, 230),   "#facc15"),
    ("khong_phai_qua", "Không phải quả",   (184, 163, 148), "#94a3b8"),   # vat la -> gap bo (kich ban place_khong_phai_qua)
]
CATEGORY_IDS = [c[0] for c in CATEGORIES]
CATEGORY_LABEL = {c[0]: c[1] for c in CATEGORIES}
CATEGORY_BGR = {c[0]: c[2] for c in CATEGORIES}
DEFAULT_CATEGORY = "khong_phai_qua"

# Ten lop cua model -> nhom (tu doan theo ten, sau do chinh duoc tren web).
_KW_KHONG = ["khong_phai", "hang_loi", "loi", "hong", "non_fruit", "not_fruit", "vat_la", "foreign", "object", "non_food", "other", "khac"]
_KW_FRUIT = [("tao", ["tao", "apple"]),
             ("chanh", ["chanh", "lemon", "lime"])]


def guess_category(model_class: str) -> str:
    """Doan nhom tu ten lop cua model (dung khi chua chinh tren web)."""
    n = re.sub(r"[^a-z0-9]+", "_", model_class.lower()).strip("_")
    if n in CATEGORY_IDS:
        return n
    tokens = set(n.split("_"))

    def hit(kws):
        return any((k in tokens) if len(k) <= 4 else (k in n) for k in kws)

    if hit(_KW_KHONG):          # xet truoc de "khong_phai_qua" khong bi nham
        return "khong_phai_qua"
    for cat, kws in _KW_FRUIT:
        if hit(kws):
            return cat
    return DEFAULT_CATEGORY


# Vung gap xep doc theo chieu bang tai (zone1 = tren cung cua ROI camera 1).
# Bang tai chia 7 vung gap: zone1..zone7 (zone1 = tren cung, theo chieu bang tai).
# (Moi vung rong hon truoc nen nen day lai vi tri gap cho tung vung.)
ZONE_FIRST, ZONE_LAST = 1, 7
ZONE_ROWS = ZONE_LAST - ZONE_FIRST + 1
ZONE_IDS = [f"zone{i}" for i in range(ZONE_FIRST, ZONE_LAST + 1)]
MIN_CENTER_HITS = 3
YOLO_MIN_CONF = 0.10
MAX_CENTER_RADIUS_PCT = 150
TRACK_TIMEOUT_S = 45.0  # cùng thời gian chờ DETECT của ESP32

CAM_SLOTS = (1, 2)   # Camera 1: chinh (vung gap + phan loai). Camera 2: phu (ho tro phan loai).

DEFAULT_CONFIG = {
    "roi": [0.09, 0.177, 0.86, 0.756],   # ROI camera 1: x, y, w, h (ti le 0..1) - chia thanh vung 1..7
    "roi2": [0.0, 0.0, 1.0, 1.0],      # ROI camera 2
    "center_radius_pct": 125,          # 100% là vòng nội tiếp một hàng của Cam 1
    "min_conf": YOLO_MIN_CONF,         # Mặc định nhận mọi kết quả vượt ngưỡng của model.
    "r_pick": 70.0,                    # R >= r_pick   -> PICK
    "r_verify": 40.0,                  # R >= r_verify -> VERIFY (nho hon -> REJECT)
    "min_agree": 0.5,                  # ti le phieu toi thieu de 2 camera "thong nhat" mot nhom
    "live_detect": True,               # ve khung nhan dien tren video xem truoc
    "settle_s": 0.6,                   # cho vat dung yen sau khi bang tai dung roi moi nhan dien (giay)
    "use_fuzzy": False,                # False = dieu khien THANG theo ket qua model (logic mo chi de hien thi/bao cao)
    "merge_phases": True,              # gop kich ban GAP + THA thanh 1 lenh RUN lien mach (neu vua bo dem ESP32)
    "camera": 0,                       # chi so camera 1
    "camera2": -1,                     # chi so camera 2 (-1 = tat)
    "class_map": {},                   # lop model -> nhom rac (chinh tren web)
    # Servo 1..6 -> kênh PCA9685. Kẹp ở servo 5, mặc định CH4.
    "pca_map": [0, 1, 2, 3, 4, 5],
}

PCA_CHANNELS = 16

# ============================================================================
# CAU HINH + KICH BAN (luu file)
# ============================================================================
config: Dict[str, Any] = dict(DEFAULT_CONFIG)


def _load_json(path: str, default):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def _save_json(path: str, data) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


config.update(_load_json(CONFIG_FILE, {}))
config["min_conf"] = max(YOLO_MIN_CONF, float(config["min_conf"]))
for _k in ("gripper", "pulse_us", "auto_skip_s", "detect_attempts"):
    config.pop(_k, None)
if not isinstance(config.get("class_map"), dict):
    config["class_map"] = {}

_scn_lock = threading.Lock()
scenarios: Dict[str, List[List[int]]] = _load_json(SCENARIO_FILE, {})


def pick_key(zone_id: str) -> str:
    return f"{zone_id}_pick"


def place_key(cat: str) -> str:
    return f"place_{cat}"


def valid_keys() -> set:
    return set(pick_key(z) for z in ZONE_IDS) | set(place_key(c) for c in CATEGORY_IDS)


def validate_steps(steps: Any):
    """Tra ve (ok, thong bao, steps da chuan hoa)."""
    if not isinstance(steps, list):
        return False, "steps phải là danh sách", []
    if len(steps) > MAX_STEPS:
        return False, f"Tối đa {MAX_STEPS} bước", []
    out = []
    for i, s in enumerate(steps):
        if not isinstance(s, (list, tuple)) or len(s) != SERVO_COUNT:
            return False, f"Bước {i + 1} phải có {SERVO_COUNT} góc", []
        try:
            out.append([max(0, min(180, int(round(float(a))))) for a in s])
        except (TypeError, ValueError):
            return False, f"Bước {i + 1} có giá trị không hợp lệ", []
    payload = steps_to_payload(out)
    if len(payload) > MAX_RUN_PAYLOAD:
        return False, "Kịch bản quá dài cho bộ đệm ESP32 (giảm bớt bước)", []
    return True, "OK", out


def steps_to_payload(steps) -> str:
    return "|".join(",".join(str(a) for a in s) for s in steps)


def pick_and_place(zone, cat):
    """Chốt cả hai pha trước khi cho tay máy chuyển động."""
    with _scn_lock:
        pick = scenarios.get(pick_key(zone), [])
        place = scenarios.get(place_key(cat), [])
    for steps, name in ((pick, f"gắp vùng {zone[4:]}"), (place, f"thả {CATEGORY_LABEL[cat]}")):
        if not steps:
            return None, None, f"Chưa có kịch bản {name}."
        valid, _, checked = validate_steps(steps)
        if not valid or checked != steps:
            return None, None, f"Kịch bản {name} chưa hợp lệ."
    if all(step[GRIPPER_INDEX] == pick[0][GRIPPER_INDEX] for step in pick + place):
        return None, None, f"Gắp và thả chưa có động tác đóng/mở kẹp (servo {GRIPPER_INDEX + 1})."
    return pick, place, ""


def merged_payload(pick, place):
    """Gop kich ban GAP + THA thanh 1 chuoi buoc chay lien mach. Tra ve (payload, ly_do_khong_gop)."""
    steps = [list(x) for x in pick] + [list(x) for x in place]
    if len(steps) > MAX_STEPS:
        return None, f"tổng {len(steps)} bước vượt giới hạn {MAX_STEPS} của ESP32"
    payload = steps_to_payload(steps)
    if len(payload) > MAX_RUN_PAYLOAD:
        return None, f"kịch bản gộp dài {len(payload)} ký tự, vượt bộ đệm ESP32 ({MAX_RUN_PAYLOAD})"
    return payload, ""


# ============================================================================
# LOGIC MỜ (FUZZY, MAMDANI)
# ============================================================================
# Mục đích: quyết định có nên gắp vật hay không, thay cho một ngưỡng cứng.
# suy nghĩ thế này: "tin cậy cao + vật nằm gần tâm vùng -> gắp;
# tin cậy vừa -> xem lại; tin cậy thấp -> bỏ qua". Logic mờ biến cách nghĩ đó thành con số.
# Khác với ngưỡng cứng: một giá trị có thể thuộc NHIỀU tập cùng lúc (mỗi tập một mức
# từ 0 đến 1), nên quyết định chuyển dần chứ không nhảy đột ngột.
#
# Quy trình Mamdani (4 bước), thực hiện trong hàm fuzzy_pick_score():
#   1) MỜ HÓA (fuzzify)   : đổi 2 số thực đầu vào thành "mức độ thuộc" (0..1) vào các tập mờ:
#                           conf {THẤP, VỪA, CAO} và e {NHỎ, VỪA, LỚN}
#   2) ÁP LUẬT (9 luật)   : NẾU conf=? VÀ e=? THÌ hành động=?   (phép VÀ lấy MIN)
#   3) HỢP KẾT QUẢ        : mỗi luật "cắt" tập mờ đầu ra ở mức kích hoạt của nó, rồi lấy MAX các tập
#   4) GIẢI MỜ (centroid) : lấy trọng tâm vùng diện tích -> một số duy nhất R (0..100)
# Cuối cùng: R >= R_PICK -> PICK | R >= R_VERIFY -> VERIFY | còn lại -> REJECT
#
# Đầu vào:
#   conf : độ tin cậy trung bình của YOLO (gộp cả 2 camera) cho nhóm trái cây thắng phiếu (0..1)
#   e    : độ lệch tâm của vật so với TÂM VÙNG GẮP (camera 1) (0 = đúng tâm, 1 = sát biên vùng)
# Đầu ra:
#   R    : điểm sẵn sàng gắp 0..100  -> hành động PICK / VERIFY / REJECT
#
# Lưu ý: các tập mờ CHỒNG LÊN NHAU có chủ đích. Ví dụ conf = 0,60 thuộc VỪA mức 0,67,
# thuộc CAO mức 0,25, thuộc THẤP mức 0. Hệ thống không phải chọn đúng một nhãn.

# --- Tập mờ của CONFIDENCE (độ tin cậy YOLO) ---
# Model phanloai.pt mới (mAP50 ~0,89) cho confidence cao hơn nên dùng lại các mốc gốc.
# THẤP (hình thang): bằng 1 từ 0 đến 0,25, giảm dần về 0 tại 0,45
CONF_LOW_A, CONF_LOW_B, CONF_LOW_C, CONF_LOW_D = 0.0, 0.0, 0.25, 0.45
# VỪA  (tam giác)  : bắt đầu từ 0,30, đỉnh (=1) tại 0,50, về 0 tại 0,70
CONF_MED_A, CONF_MED_B, CONF_MED_C = 0.30, 0.50, 0.70
# CAO  (hình thang): tăng từ 0,55, bằng 1 từ 0,75 đến 1,0
CONF_HIGH_A, CONF_HIGH_B, CONF_HIGH_C, CONF_HIGH_D = 0.55, 0.75, 1.0, 1.0

# --- Tập mờ của e (độ lệch tâm, 0..1) ---
# NHỎ : vật gần tâm vùng (hình thang; -0,001 để e=0 nằm trên phần bằng 1)
E_SMALL_A, E_SMALL_B, E_SMALL_C, E_SMALL_D = -0.001, 0.0, 0.12, 0.28
# VỪA : lệch vừa (tam giác, đỉnh tại 0,35)
E_MED_A, E_MED_B, E_MED_C = 0.15, 0.35, 0.50
# LỚN : lệch xa tâm (hình thang, bằng 1 từ 0,50)
E_LARGE_A, E_LARGE_B, E_LARGE_C, E_LARGE_D = 0.40, 0.50, 1.0, 1.0

# --- Tập mờ đầu ra R (điểm sẵn sàng gắp, 0..100) ---
R_REJECT_A, R_REJECT_B, R_REJECT_C, R_REJECT_D = 0.0, 0.0, 20.0, 40.0
R_VERIFY_A, R_VERIFY_B, R_VERIFY_C = 30.0, 50.0, 70.0
R_PICK_A, R_PICK_B, R_PICK_C, R_PICK_D = 60.0, 78.0, 100.0, 100.0

# Ngưỡng đổi điểm R thành hành động (chỉnh được trên giao diện web)
R_THRESHOLD_PICK_DEFAULT = 70.0     # R >= 70  -> PICK   (gắp)
R_THRESHOLD_VERIFY_DEFAULT = 40.0   # R >= 40  -> VERIFY (giữ băng tải, nhận diện lại)
                                    # R <  40  -> REJECT (không gắp)
# Cổng an toàn cứng (không đi qua logic mờ): lệch tâm quá lớn thì không gắp
FUZZY_MAX_CENTER_ERROR = 0.95
FUZZY_VERIFY_RETRIES = 2            # số lần nhận diện lại khi kết quả là VERIFY


def _tri(x, a, b, c):
    """Hàm thuộc TAM GIÁC: bằng 0 tại a và c, đạt 1 tại đỉnh b."""
    if x <= a or x >= c:
        return 0.0
    if x <= b:
        return (x - a) / max(1e-9, (b - a))
    return (c - x) / max(1e-9, (c - b))


def _trap(x, a, b, c, d):
    """Hàm thuộc HÌNH THANG: tăng a->b, bằng 1 trên [b, c], giảm c->d."""
    if x <= a or x > d:
        return 0.0
    if b <= x <= c:
        return 1.0
    if x < b:
        return (x - a) / max(1e-9, (b - a))
    return (d - x) / max(1e-9, (d - c))


def fuzzy_pick_score(conf: float, e: float, r_pick: float = R_THRESHOLD_PICK_DEFAULT,
                     r_verify: float = R_THRESHOLD_VERIFY_DEFAULT) -> Dict[str, Any]:
    """Suy luận mờ. Nhận (conf, e) -> {R, action, memberships, rules}."""
    # BƯỚC 1 - MỜ HÓA
    c_low = _trap(conf, CONF_LOW_A, CONF_LOW_B, CONF_LOW_C, CONF_LOW_D)
    c_med = _tri(conf, CONF_MED_A, CONF_MED_B, CONF_MED_C)
    c_high = _trap(conf, CONF_HIGH_A, CONF_HIGH_B, CONF_HIGH_C, CONF_HIGH_D)
    e_small = _trap(e, E_SMALL_A, E_SMALL_B, E_SMALL_C, E_SMALL_D)
    e_med = _tri(e, E_MED_A, E_MED_B, E_MED_C)
    e_large = _trap(e, E_LARGE_A, E_LARGE_B, E_LARGE_C, E_LARGE_D)

    # BƯỚC 2 - 9 LUẬT MAMDANI (VÀ = min)
    reject = (_trap, (R_REJECT_A, R_REJECT_B, R_REJECT_C, R_REJECT_D))
    verify = (_tri, (R_VERIFY_A, R_VERIFY_B, R_VERIFY_C))
    pick = (_trap, (R_PICK_A, R_PICK_B, R_PICK_C, R_PICK_D))
    table = [
        ("conf THAP & e NHO -> REJECT", min(c_low, e_small), reject),   # luật 1
        ("conf THAP & e VUA -> REJECT", min(c_low, e_med), reject),     # luật 2
        ("conf THAP & e LON -> REJECT", min(c_low, e_large), reject),   # luật 3
        ("conf VUA  & e NHO -> VERIFY", min(c_med, e_small), verify),   # luật 4
        ("conf VUA  & e VUA -> VERIFY", min(c_med, e_med), verify),     # luật 5
        ("conf VUA  & e LON -> REJECT", min(c_med, e_large), reject),   # luật 6
        ("conf CAO  & e NHO -> PICK", min(c_high, e_small), pick),      # luật 7
        ("conf CAO  & e VUA -> VERIFY", min(c_high, e_med), verify),    # luật 8
        ("conf CAO  & e LON -> PICK", min(c_high, e_large), pick),      # luật 9 (vùng gắp rộng -> vẫn gắp được)
    ]

    # BƯỚC 3 + 4 - HỢP KẾT QUẢ (max) rồi GIẢI MỜ bằng CENTROID trên R=0..100
    num = den = 0.0
    for k in range(101):
        x = float(k)
        mu = 0.0
        for _, strength, (fn, params) in table:
            if strength > 0:
                mu = max(mu, min(strength, fn(x, *params)))
        num += mu * x
        den += mu
    R = num / den if den > 1e-9 else 0.0

    if R >= r_pick:
        action = "PICK"
    elif R >= r_verify:
        action = "VERIFY"
    else:
        action = "REJECT"
    if e > FUZZY_MAX_CENTER_ERROR:        # cổng an toàn: lệch tâm quá xa thì không gắp
        action = "REJECT"
    return {
        "R": round(R, 1), "action": action, "conf": round(conf, 3), "e": round(e, 3),
        "memberships": {
            "conf": {"thap": round(c_low, 2), "vua": round(c_med, 2), "cao": round(c_high, 2)},
            "e": {"nho": round(e_small, 2), "vua": round(e_med, 2), "lon": round(e_large, 2)},
        },
        "rules": [{"rule": name, "strength": round(s, 2)} for name, s, _ in table if s > 0],
    }


last_fuzzy: Dict[str, Any] = {}      # kết quả suy luận mờ gần nhất (hiện trên web)


def log_fuzzy(cat: str, cls: str, zone: str, f: Dict[str, Any]) -> Optional[int]:
    """Ghi mỗi lần suy luận mờ vào DB (bảng events). Trả về id sự kiện."""
    try:
        return db.add_event(cat, cls, zone, f["conf"], f["e"], f["R"], f["action"])
    except Exception as ex:
        print(f"[Fuzzy] Lỗi ghi DB: {ex}")
        return None


# ============================================================================
# MODEL YOLO
# ============================================================================
model = None
model_names: Dict[int, str] = {}
model_error = ""
model_load_lock = threading.Lock()


def load_model():
    """Chỉ công bố model sau khi đã chạy được một ảnh thử."""
    global model, model_names, model_error
    with model_load_lock:
        if model is not None:
            return
        if not os.path.isfile(MODEL_PATH):
            model_error = "Thiếu file phanloai.pt trong thư mục chứa traicay.py."
            print(f"[Model] {model_error} ({MODEL_PATH})")
            return
        try:
            from ultralytics import YOLO
            candidate = YOLO(MODEL_PATH)
            names = dict(candidate.names)
            probe = candidate.predict(np.zeros((480, 640, 3), np.uint8), verbose=False)[0]
            if probe.boxes is None:
                raise ValueError("Cần model YOLO phát hiện vật thể (detect) để xác định vùng gắp.")
        except Exception as e:
            model_error = f"Không nạp được phanloai.pt ({type(e).__name__}): {e}"
            print(f"[Model] {model_error}")
            return
        model_names = names
        model_error = ""
        model = candidate
        print(f"[Model] Đã nạp {MODEL_PATH}: {model_names}")
        for n in model_names.values():
            print(f"        lớp '{n}' -> nhóm '{CATEGORY_LABEL[category_of(n)]}'")


def category_of(model_class: str) -> str:
    """Lớp của model -> nhóm trái cây (ưu tiên cấu hình trên web, sau đó đoán theo tên)."""
    cat = config.get("class_map", {}).get(model_class)
    return cat if cat in CATEGORY_IDS else guess_category(model_class)


def categories_info() -> List[Dict[str, Any]]:
    return [{"name": c[0], "label": c[1], "color": c[3]} for c in CATEGORIES]


def model_classes_info() -> List[Dict[str, Any]]:
    return [{"name": n, "category": category_of(n),
             "custom": n in config.get("class_map", {})} for n in model_names.values()]


# ============================================================================
# UART
# ============================================================================
def explain_serial_error(port: str, e: Exception) -> str:
    """Doi loi cua pyserial/Windows thanh cau noi dung nguyen nhan (khong coi moi loi la 'dang bi chiem')."""
    msg = str(e)
    low = msg.lower()
    if "filenotfound" in low or "could not open port" in low and "cannot find" in low or "(2," in msg:
        return (f"Không thấy cổng {port} (board chưa được nhận hoặc đã đổi số cổng). "
                "Rút cáp USB, cắm lại rồi bấm ⟳ quét cổng.")
    if "permissionerror(13" in low and ("access is denied" in low or "denied" in low):
        return f"{port} đang bị chương trình khác giữ (Serial Monitor Arduino, PuTTY, tab web khác…). Đóng chương trình đó rồi thử lại."
    if "not functioning" in low or "(31," in msg:
        return (f"Driver {port} đang bị kẹt (Windows báo 'device not functioning'). "
                "Rút cáp USB của board, chờ 5 giây rồi cắm lại.")
    return f"Không mở được {port}: {msg}"


class SerialConnection:
    def __init__(self, port: str, baud: int):
        self.port, self.baud = port, baud
        self.ser: Optional[serial.Serial] = None
        self.is_open = False
        self._wlock = threading.Lock()
        self._stop = threading.Event()
        self.rx_queue: "queue.Queue[str]" = queue.Queue(maxsize=300)
        self.callbacks = []
        self.last_error = ""
        # Trạng thái phần cứng thuộc về từng kết nối, độc lập với STOP và tạm dừng.
        self.board = {}
        self.map_ack = threading.Event()
        self.map_reply = ""

    def connect(self) -> bool:
        try:
            # Khong de DTR/RTS keo EN/BOOT cua ESP32-S3 -> cau hinh truoc khi mo cong.
            self.ser = serial.Serial(port=None, baudrate=self.baud, timeout=0.1, write_timeout=1.0)
            self.ser.setDTR(False)
            self.ser.setRTS(False)
            self.ser.port = self.port
            self.ser.open()
            self.is_open = True
            self._stop.clear()
            threading.Thread(target=self._rx_loop, daemon=True).start()
            return True
        except Exception as e:
            print(f"[UART] Không mở được {self.port}: {e}")
            self.last_error = explain_serial_error(self.port, e)
            self.is_open = False
            return False

    def disconnect(self):
        self._stop.set()
        self.is_open = False
        try:
            if self.ser and self.ser.is_open:
                self.ser.close()
        except Exception:
            pass

    def send(self, line: str) -> bool:
        if not self.is_open or not self.ser:
            return False
        try:
            with self._wlock:
                self.ser.write((line + "\n").encode("utf-8"))
                self.ser.flush()
            return True
        except Exception as e:
            print(f"[UART] Lỗi gửi: {e}")
            self.is_open = False
            return False

    def drain(self):
        while True:
            try:
                self.rx_queue.get_nowait()
            except queue.Empty:
                break

    def _rx_loop(self):
        buf = ""
        while not self._stop.is_set():
            try:
                chunk = self.ser.read(256)
                if not chunk:
                    continue
                buf += chunk.decode("utf-8", errors="replace")
                while "\n" in buf:
                    line, buf = buf.split("\n", 1)
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        self.rx_queue.put_nowait(line)
                    except queue.Full:
                        try:
                            self.rx_queue.get_nowait()
                            self.rx_queue.put_nowait(line)
                        except Exception:
                            pass
                    for cb in self.callbacks:
                        try:
                            cb(line)
                        except Exception as e:
                            print(f"[UART] Callback lỗi: {e}")
            except Exception as e:
                if self._stop.is_set():
                    break
                print(f"[UART] Mất kết nối: {e}")
                self.is_open = False
                break


serial_conn: Optional[SerialConnection] = None
last_pong = 0.0                      # thoi diem gan nhat ESP32 tra loi PING
HEARTBEAT_S = 2.0                    # gui PING moi 2 giay; firmware dung bang tai neu mat > 6 giay
serial_lock = threading.Lock()
pca_map_lock = threading.Lock()
logs = deque(maxlen=250)


def add_log(direction: str, msg: str):
    line = f"[{time.strftime('%H:%M:%S')}] {direction}: {msg}"
    logs.append(line)
    print(line)


def send_to_esp32(line: str) -> bool:
    with serial_lock:
        if serial_conn is None or not serial_conn.is_open:
            add_log("SYS", "Không gửi được: UART chưa kết nối")
            return False
        ok = serial_conn.send(line)
    add_log("TX" if ok else "SYS", line if ok else "Gửi UART thất bại")
    return ok


def valid_pca_map(m: Any) -> bool:
    return (isinstance(m, (list, tuple)) and len(m) == SERVO_COUNT
            and all(isinstance(c, int) and 0 <= c < PCA_CHANNELS for c in m)
            and len(set(m)) == SERVO_COUNT)               # 2 servo khong duoc chung 1 kenh


def send_pca_map(m=None) -> bool:
    """Gui bang servo -> kenh PCA xuong ESP32 (firmware mat bang nay khi khoi dong lai)."""
    if m is None:
        m = config.get("pca_map")
    if not valid_pca_map(m):
        m = DEFAULT_CONFIG["pca_map"]
    return send_to_esp32("SETMAP:" + ",".join(str(c) for c in m))


def send_servo_setup() -> None:
    """Khoi phuc HOME va kenh PCA truoc lenh dieu khien dau tien."""
    home = _load_json(os.path.join(DATA_DIR, "home.json"), {})
    angles = home.get("angles") if isinstance(home, dict) else None
    if (isinstance(angles, list) and len(angles) == SERVO_COUNT
            and all(type(a) is int and 0 <= a <= 180 for a in angles)):
        send_to_esp32("SETHOME:" + ",".join(map(str, angles)) + "|0")
    send_pca_map()
    send_to_esp32("PING")
    send_to_esp32("STATUS")


def request_positions(timeout: float = 2.0) -> Optional[List[int]]:
    """GETPOS -> POS:a,b,c,d,e,f"""
    conn = serial_conn
    if conn is None or not conn.is_open:
        return None
    conn.drain()
    if not conn.send("GETPOS"):
        return None
    end = time.time() + timeout
    while time.time() < end:
        try:
            line = conn.rx_queue.get(timeout=0.1)
        except queue.Empty:
            continue
        if line.startswith("POS:"):
            try:
                a = [int(x) for x in line[4:].split(",") if x.strip() != ""]
                if len(a) == SERVO_COUNT:
                    return a
            except ValueError:
                pass
    return None


# ============================================================================
# CAMERA (2 camera chay song song, moi camera 1 luong rieng)
# ============================================================================
# So tren web la ma co dinh trong usb_cameras. Khong mo webcam laptop khi Windows doi thu tu.
if os.name == "nt":
    from cv2_enumerate_cameras import enumerate_cameras

camera_open_lock = threading.Lock()
camera_config_lock = threading.Lock()
FRAME_TTL = 1.0


def usb_devices(backend: int):
    allowed = config.get("usb_cameras", {})
    devices = enumerate_cameras(backend)
    result = {}
    for idx, usb_id in allowed.items():
        matches = [d for d in devices if d.vid is not None and d.pid is not None
                   and f"{d.vid:04x}:{d.pid:04x}" == usb_id.lower()]
        if len(matches) == 1:
            result[int(idx)] = matches[0]
    return result


def camera_sources(idx: int):
    if os.name != "nt":
        yield idx, cv2.CAP_ANY, "AUTO"
        return
    for backend, name in ((cv2.CAP_DSHOW, "DSHOW"), (cv2.CAP_MSMF, "MSMF")):
        device = usb_devices(backend).get(idx)
        if device is not None:
            yield device.index, backend, name


class CameraWorker:
    def __init__(self, slot: int, index: int):
        self.slot = slot
        self.target = int(index)
        self.lock = threading.Lock()
        self.reopen = threading.Event()
        self.frame = None
        self.ts = 0.0
        self.times = deque(maxlen=30)
        self.error = ""

    def _clear(self):
        self.frame = None
        self.ts = 0.0
        self.times.clear()
        self.error = ""

    def set_target(self, index: int):
        with self.lock:
            if self.target == index and (index < 0 or self._healthy()):
                return
            self.target = index
            self._clear()
            self.reopen.set()

    def _fps(self):
        if len(self.times) < 2:
            return 0.0
        return (len(self.times) - 1) / max(self.times[-1] - self.times[0], 0.001)

    def _healthy(self):
        return (self.frame is not None and time.time() - self.ts <= FRAME_TTL
                and (len(self.times) < 3 or self._fps() >= 5))

    def status(self):
        with self.lock:
            fresh = self.frame is not None and time.time() - self.ts <= FRAME_TTL
            return {"target": self.target, "open": self.target if fresh else None,
                    "fps": round(self._fps(), 1) if fresh else 0,
                    "error": self.error or ("Mất tín hiệu" if self.frame is not None and not fresh else "")}

    def get(self):
        with self.lock:
            if self.frame is None or time.time() - self.ts > FRAME_TTL:
                return None, 0.0
            return self.frame.copy(), self.ts

    def _open(self, idx: int):
        for source, backend, label in camera_sources(idx):
            if self.reopen.is_set():
                break
            cap = None
            try:
                cap = cv2.VideoCapture(source, backend)
                if cap.isOpened():
                    # Giu nguyen che do 640x480 neu driver da chon dung. Moi lan
                    # set do phan giai/FOURCC co the lam DirectShow khoi dong lai.
                    if (cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) != (640, 480):
                        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                    for _ in range(5):
                        ok, frame = cap.read()
                        if ok and frame is not None:
                            print(f"[Camera {self.slot}] Mở camera {idx} ({label} {source})")
                            return cap
                        time.sleep(0.03)
            except cv2.error as exc:
                print(f"[Camera {self.slot}] {label}: {exc}")
            if cap is not None:
                cap.release()
        return None

    def run(self):
        while True:
            with self.lock:
                idx = self.target
                self.reopen.clear()
            if idx < 0:
                self.reopen.wait()
                continue
            cap = None
            try:
                # Khong mo hai camera cung luc khi Windows con dang cap tai nguyen USB.
                with camera_open_lock:
                    if self.reopen.is_set():
                        continue
                    cap = self._open(idx)
                if cap is None:
                    raise RuntimeError(f"Không mở được camera {idx}")
                last_ok = time.monotonic()
                while not self.reopen.is_set():
                    ok, frame = cap.read()
                    now = time.monotonic()
                    if not ok or frame is None:
                        if now - last_ok > FRAME_TTL:
                            raise RuntimeError(f"Mất tín hiệu camera {idx}")
                        self.reopen.wait(0.03)
                        continue
                    last_ok = now
                    with self.lock:
                        if self.reopen.is_set():
                            break
                        self.error = ""
                        self.frame, self.ts = frame, time.time()
                        self.times.append(now)
            except Exception as exc:
                print(f"[Camera {self.slot}] {exc}")
                with self.lock:
                    if not self.reopen.is_set():
                        self._clear()
                        self.error = f"Camera {idx} lỗi, đang thử lại"
            finally:
                if cap is not None:
                    cap.release()
            self.reopen.wait(3.0)


cams: Dict[int, CameraWorker] = {
    1: CameraWorker(1, int(config.get("camera", 0))),
    2: CameraWorker(2, int(config.get("camera2", -1))),
}


def list_cameras(max_index: int = 6) -> List[Dict[str, Any]]:
    # Chi liet ke thiet bi, khong mo thu camera dang phat hay camera cua ung dung khac.
    if os.name == "nt":
        names = {idx: d.name for idx, d in usb_devices(cv2.CAP_DSHOW).items()}
    else:
        names = {idx: f"Camera {idx}" for idx in range(max_index) if os.path.exists(f"/dev/video{idx}")}
    for worker in cams.values():
        if worker.target >= 0:
            names.setdefault(worker.target, "Chưa thấy thiết bị")
    return [{"index": idx, "label": f"{idx} — {name}"} for idx, name in names.items()]

# ============================================================================
# NHAN DIEN
# ============================================================================
inference_lock = threading.Lock()
last_det_lock = threading.Lock()
last_det: Dict[int, Dict[str, Any]] = {s: {"boxes": [], "ts": 0.0} for s in CAM_SLOTS}
MIN_BOX_AREA, MAX_BOX_AREA = 0.002, 0.70     # ti le dien tich so voi khung hinh


def roi_of(slot: int):
    return config["roi"] if slot == 1 else config.get("roi2", [0.0, 0.0, 1.0, 1.0])


def roi_px(shape, slot: int = 1):
    h, w = shape[:2]
    x, y, rw, rh = roi_of(slot)
    return int(x * w), int(y * h), max(1, int(rw * w)), max(1, int(rh * h))


def run_yolo(frame, slot: int) -> List[Dict[str, Any]]:
    """Chay YOLO tren 1 frame; tra ve cac box da loc, nam trong ROI cua camera do."""
    if model is None:
        return []
    with inference_lock:
        res = model.predict(frame, conf=YOLO_MIN_CONF, iou=0.45, verbose=False)[0]
    h, w = frame.shape[:2]
    rx, ry, rw, rh = roi_px(frame.shape, slot)
    boxes = []
    for b in res.boxes:
        x1, y1, x2, y2 = [int(v) for v in b.xyxy[0].tolist()]
        area = max(0, x2 - x1) * max(0, y2 - y1) / float(w * h)
        if not (MIN_BOX_AREA <= area <= MAX_BOX_AREA):
            continue
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        if not (rx <= cx <= rx + rw and ry <= cy <= ry + rh):
            continue
        cls = model_names.get(int(b.cls[0]), str(int(b.cls[0])))
        boxes.append({
            "cls": cls, "cat": category_of(cls), "conf": float(b.conf[0]),
            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
        })
    boxes.sort(key=lambda d: d["conf"], reverse=True)
    return boxes


def zone_centers(frame_shape):
    """Cùng một bộ tọa độ cho hình vẽ, bảng trực tiếp và quyết định gắp."""
    x, y, w, h = roi_px(frame_shape, 1)
    step = h / ZONE_ROWS
    half = min(w, step) / 2
    # Nới vòng theo chiều ngang nhưng không vượt ROI hoặc dịch các tâm đã dạy.
    radius = min(w / 2, half * config["center_radius_pct"] / 100)
    return [(x + w / 2, y + (i + 0.5) * step, radius, half) for i in range(ZONE_ROWS)]


def box_center(box):
    return (box["x1"] + box["x2"]) / 2, (box["y1"] + box["y2"]) / 2


def zone_of(box, centers) -> Dict[str, Any]:
    cx, cy = box_center(box)
    # Khi các vòng giao nhau, chỉ tính một phiếu cho tâm gần nhất.
    row = min(range(ZONE_ROWS), key=lambda i: abs(cy - centers[i][1]))
    x, y, radius, half = centers[row]
    distance = math.hypot(cx - x, cy - y)
    return {"id": ZONE_IDS[row], "index": ZONE_FIRST + row,
            "distance_px": round(distance, 1), "radius_px": round(radius, 1),
            "inside": distance <= radius and abs(cy - y) < half,
            "e": round(min(1.0, distance / half), 3)}


def primary_sample(boxes, centers):
    # Mỗi ảnh chỉ góp một phiếu. Ưu tiên vật trong vòng, sau đó mới so độ tin cậy.
    candidates = ({**b, "position": zone_of(b, centers)} for b in boxes)
    return max(candidates, key=lambda b: (b["position"]["inside"], b["conf"]))


def can_pick_early(samples):
    """Chỉ rút ngắn lượt lấy mẫu khi các ảnh đã thấy đều nhất quán."""
    primary = samples.get(1, [])
    if len(primary) < MIN_CENTER_HITS:
        return False
    zone = primary[0]["position"]["id"]
    cat = primary[0]["cat"]
    if not all(b["position"]["inside"] and b["position"]["id"] == zone for b in primary):
        return False
    return all(b["cat"] == cat and b["conf"] >= config["min_conf"]
               for b in primary + samples.get(2, []))


def run_detection(timeout_s: float = 3.5, want: int = 5, *, early_pick: bool = False) -> Dict[str, Any]:
    """
    Lay ~5 frame tu MOI camera dang bat.
      - Camera 1 (chinh): bat buoc thay vat >= 3/5 frame -> tinh vung gap + e.
      - Camera 2 (phu)  : them phieu bau cho nhom rac (nhin goc khac -> it nham hon).
    Nhom rac = nhom duoc nhieu phieu nhat tu ca 2 camera, phai dat ti le >= min_agree.
    """
    if model is None:
        return {"ok": False, "reason": model_error or "Chưa nạp phanloai.pt."}
    active = [s for s in CAM_SLOTS if cams[s].target >= 0]
    samples: Dict[int, List[Dict[str, Any]]] = {s: [] for s in active}
    seen = {s: 0 for s in active}
    last_ts = {s: 0.0 for s in active}
    centers = None
    end = time.time() + timeout_s
    while time.time() < end and any(seen[s] < want for s in active):
        progressed = False
        for s in active:
            if seen[s] >= want:
                continue
            frame, ts = cams[s].get()
            if frame is None or ts == last_ts[s] or time.time() - ts > 1.0:
                continue
            last_ts[s] = ts
            seen[s] += 1
            progressed = True
            if s == 1 and centers is None:
                centers = zone_centers(frame.shape)
            boxes = run_yolo(frame, s)
            if boxes:
                samples[s].append(primary_sample(boxes, centers) if s == 1 else boxes[0])
        if early_pick and can_pick_early(samples):
            break
        if not progressed:
            time.sleep(0.04)

    s1 = samples.get(1, [])
    s2 = samples.get(2, [])
    if centers is None:
        return {"ok": False, "reason": "Camera 1 chưa có hình"}
    if len(s1) < MIN_CENTER_HITS:
        reason = f"Camera 1 chỉ thấy vật ở {len(s1)}/{want} khung hình. "
        if s2:
            reason += f"Camera 2 thấy vật ở {len(s2)}/{want} khung hình nhưng chỉ hỗ trợ phân loại. "
        return {"ok": False, "track": True, "reason": reason + "Chưa thấy vật ổn định trên Camera 1."}

    # Không lấy trung bình hai vật ở hai vùng khác nhau thành một tâm giả.
    inside = [b for b in s1 if b["position"]["inside"]]
    hit_counts = Counter(b["position"]["id"] for b in inside)
    counts = hit_counts or Counter(b["position"]["id"] for b in s1)
    zone_id = counts.most_common(1)[0][0]
    hits = hit_counts[zone_id]
    centered = hits >= MIN_CENTER_HITS
    primary = [b for b in (inside if centered else s1) if b["position"]["id"] == zone_id]
    positions = [b["position"] for b in primary]
    allv = primary + s2
    votes = Counter(s["cat"] for s in allv)
    # Chon nhom: cong DO TIN CAY cua tung phieu (phieu chac hon nang hon).
    score: Dict[str, float] = {}
    for sm in allv:
        score[sm["cat"]] = score.get(sm["cat"], 0.0) + sm["conf"]
    winner = max(score, key=score.get)
    nwin = votes[winner]
    agree = nwin / float(len(allv))
    votes_cam = {1: dict(Counter(x["cat"] for x in primary)), 2: dict(Counter(x["cat"] for x in s2))}
    if agree < float(config.get("min_agree", 0.5)):
        return {"ok": False, "reason": "Các frame / 2 camera không thống nhất nhóm trái cây ("
                + ", ".join(f"{CATEGORY_LABEL[k]} {v}" for k, v in votes.items()) + ")",
                "votes": dict(votes), "votes_cam": votes_cam, "track": True}
    chosen = [s for s in allv if s["cat"] == winner]
    conf = float(np.mean([s["conf"] for s in chosen]))
    top_cls = Counter(s["cls"] for s in chosen).most_common(1)[0][0]
    zone = positions[0]
    return {"ok": True, "cat": winner, "cat_label": CATEGORY_LABEL[winner], "cls": top_cls,
            "conf": round(conf, 3), "zone": zone_id, "zone_index": zone["index"],
            "centered": centered, "center_hits": hits, "radius_px": zone["radius_px"],
            "distance_px": round(float(np.median([p["distance_px"] for p in positions])), 1),
            "e": round(float(np.median([p["e"] for p in positions])), 3),
            "frames": len(s1), "frames2": len(s2), "cam2": 2 in active,
            "sampled": seen[1], "sampled2": seen.get(2, 0),
            "votes": dict(votes), "votes_cam": votes_cam, "agree": round(agree, 2)}


def live_detect_thread():
    while True:
        time.sleep(0.25)
        for s in CAM_SLOTS:
            if model is None or not config.get("live_detect", True) or cams[s].target < 0:
                with last_det_lock:
                    last_det[s]["boxes"] = []
                continue
            if not inference_lock.acquire(blocking=False):     # dang nhan dien that -> nhuong
                continue
            inference_lock.release()
            frame, ts = cams[s].get()
            if frame is None:
                continue
            try:
                boxes = run_yolo(frame, s)
            except Exception as e:
                print(f"[Live {s}] {e}")
                continue
            with last_det_lock:
                last_det[s] = {"boxes": boxes, "ts": ts, "shape": frame.shape}


def live_snapshot(slot):
    with last_det_lock:
        d = last_det[slot]
        if not config["live_detect"] or not d["boxes"] or time.time() - d["ts"] > FRAME_TTL:
            return None
        return d


def live_detections(cameras):
    rows = []
    for slot in CAM_SLOTS:
        d = live_snapshot(slot)
        if not d or cameras[str(slot)]["open"] is None:
            continue
        centers = zone_centers(d["shape"]) if slot == 1 else None
        for b in d["boxes"]:
            rows.append({"camera": slot, "cat": b["cat"], "conf": round(b["conf"], 3),
                         "position": zone_of(b, centers) if centers else None})
    return rows


def draw_overlay(frame, slot: int):
    rx, ry, rw, rh = roi_px(frame.shape, slot)
    cv2.rectangle(frame, (rx, ry), (rx + rw, ry + rh), (80, 220, 120), 2)
    snapshot = live_snapshot(slot)
    boxes = snapshot["boxes"] if snapshot else []
    if slot == 1:
        centers = zone_centers(frame.shape)
        active = {p["id"] for p in (zone_of(b, centers) for b in boxes) if p["inside"]}
        for i in range(1, ZONE_ROWS):
            y = ry + round(rh * i / ZONE_ROWS)
            cv2.line(frame, (rx, y), (rx + rw, y), (80, 220, 120), 1)
        for i, (x, y, radius, half) in enumerate(centers):
            # Chỉ vẽ phần vòng thuộc hàng này, khớp với cách chọn vùng trong zone_of.
            top = ry + round(rh * i / ZONE_ROWS)
            bottom = ry + round(rh * (i + 1) / ZONE_ROWS)
            if bottom <= top:
                continue
            strip = frame[top:bottom, rx:rx + rw]
            local = (round(x) - rx, round(y) - top)
            color = (60, 255, 90) if ZONE_IDS[i] in active else (0, 200, 255)
            cv2.circle(strip, local, round(radius), (25, 45, 45), 3, cv2.LINE_AA)
            cv2.circle(strip, local, round(radius), color, 2, cv2.LINE_AA)
            if radius > half:
                dx = round(math.sqrt(radius * radius - half * half))
                for edge in (0, bottom - top - 1):
                    cv2.line(strip, (local[0] - dx, edge), (local[0] + dx, edge), color, 1, cv2.LINE_AA)
            cv2.drawMarker(frame, (round(x), round(y)), color, cv2.MARKER_CROSS, 11, 2)
            cv2.putText(frame, str(ZONE_FIRST + i), (rx + 4, round(y) + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    cv2.putText(frame, f"CAM {slot}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    for b in boxes:
        col = CATEGORY_BGR.get(b["cat"], (200, 200, 60))
        cv2.rectangle(frame, (b["x1"], b["y1"]), (b["x2"], b["y2"]), col, 2)
        if slot == 1:
            point = tuple(round(v) for v in box_center(b))
            cv2.circle(frame, point, 6, (25, 45, 45), -1, cv2.LINE_AA)
            cv2.circle(frame, point, 4, (255, 255, 255), -1, cv2.LINE_AA)
        # cv2.putText khong ve duoc dau tieng Viet -> dung ma nhom khong dau
        cv2.putText(frame, f'{b["cat"]} ({b["cls"]}) {b["conf"]:.2f}', (b["x1"], max(14, b["y1"] - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
    return frame


# ============================================================================
# QUY TRINH 2 PHA (state)
# ============================================================================
job_lock = threading.RLock()
# Moi lan dung/bo qua/reset, ket qua YOLO dang tinh khong con quyen gui lenh cho tay may.
job_epoch = 0
job: Dict[str, Any] = {"stage": "IDLE", "cat": None, "cls": None, "zone": None, "note": "Sẵn sàng"}
last_result: Dict[str, Any] = {}
stats: Dict[str, int] = Counter()


def set_job(stage: str, note: str = "", **kw):
    global job_epoch
    with job_lock:
        if stage in ("IDLE", "WAITING", "ERROR"):
            job_epoch += 1
        job["stage"] = stage
        job["note"] = note
        job.pop("map_pending", None)
        for k, v in kw.items():
            job[k] = v
    if note:
        add_log("SYS", note)


def reset_job(note: str = "Sẵn sàng"):
    set_job("IDLE", note, cat=None, cls=None, zone=None, event_id=None, place_payload=None)


# ---- Tam dung tu dong: bam nut tren web -> cánh tay dung, khong tu gap khi nhan dien vat ----
arm_paused = False
DETECTION_STAGES = ("DETECTING", "TRACKING", "VERIFY")


def set_pause(on: bool) -> bool:
    """Không nhả vật đang chờ khi chuyển chế độ tay máy."""
    global arm_paused
    with job_lock:
        if arm_paused == bool(on):
            return arm_paused
        arm_paused = bool(on)
        if job["stage"] in (*DETECTION_STAGES, "WAITING"):
            if arm_paused:
                wait_job("Tay máy đang tạm dừng.")
            elif not esp_connected():
                wait_job("Kiểm tra kết nối ESP32 trước khi gắp.")
            else:
                start_detection()
        elif arm_paused:
            # PAUSE_ARM có thể nhả vật nếu DETECT đang trên đường truyền.
            if serial_conn is not None and serial_conn.is_open:
                send_to_esp32("STOP")
            reset_job("Đã tạm dừng tay máy và băng chuyền.")
        else:
            reset_job("▶ Đã tiếp tục - cánh tay tự gắp khi nhận diện vật")
        return arm_paused


def wait_job(note: str) -> None:
    """ESP32 đã dừng ở DETECT. Giữ yêu cầu chạy lại cho đến khi hoàn tất pha thả."""
    set_job("WAITING", "Băng chuyền đang dừng. " + note)


def esp_connected():
    conn = serial_conn
    return bool(conn and conn.is_open and time.time() - last_pong < 3 * HEARTBEAT_S)


def board_arm_error(board):
    if board.get("pca") == "ERROR":
        pins = (f" (SDA GPIO{board['sda']}, SCL GPIO{board['scl']})"
                if "sda" in board and "scl" in board else "")
        detail = board.get("i2c", "")
        reason = {"NONE": "Không tìm thấy thiết bị I2C.", "BUS": "Không mở được bus I2C.",
                  "TIMEOUT": "Hết thời gian chờ I2C.", "WRITE": "Ghi xung servo thất bại."}.get(detail)
        if detail.startswith("0x"):
            reason = "Địa chỉ quét được: " + detail.replace("+", ", ") + "."
        return (f"Lỗi I2C với PCA9685 tại {board.get('addr', '0x40')}{pins}. "
                + (reason + " " if reason else "")
                + "Kiểm tra chân SDA/SCL, VCC và GND rồi reset ESP32.")
    if board.get("pca") != "OK":
        return "Đang chờ ESP32 báo trạng thái PCA9685."
    if board.get("map") != "OK":
        return "ESP32 chưa nhận bảng kênh servo. Kiểm tra rồi lưu lại kênh PCA9685."
    return ""


def arm_error():
    if not serial_conn or not serial_conn.is_open:
        return "UART chưa kết nối"
    if not esp_connected():
        return "ESP32 chưa phản hồi PING."
    return board_arm_error(serial_conn.board)


def start_detection():
    """Gọi khi đang giữ job_lock và ESP32 đã giữ vật."""
    set_job("DETECTING", "Đang nhận diện...", cat=None, cls=None, zone=None, event_id=None)
    threading.Thread(target=track_held_object, args=(job_epoch,), daemon=True).start()


def track_held_object(epoch: int):
    """Một lượt cảm biến chỉ có một luồng theo dõi, dừng ngay khi đã gửi kịch bản."""
    deadline = time.monotonic() + TRACK_TIMEOUT_S
    time.sleep(max(0.0, float(config["settle_s"])))
    while True:
        with job_lock:
            if epoch != job_epoch or arm_paused or job["stage"] not in DETECTION_STAGES:
                return
            if time.monotonic() >= deadline:
                wait_job("Hết thời gian theo dõi. Kiểm tra vị trí vật trước khi thử lại.")
                return
        handle_detect(epoch)
        with job_lock:
            if epoch != job_epoch or job["stage"] != "TRACKING":
                return
        time.sleep(0.12)


def track_position():
    if job["stage"] != "TRACKING":
        set_job("TRACKING", "Băng chuyền đang dừng. Tay máy sẽ tự gắp khi vật ở gần tâm. Giữ tay ngoài vùng gắp.")


def pause_for_teaching():
    """Không dùng kết quả đang tính để tự gắp khi người dùng bắt đầu dạy lại."""
    with job_lock:
        if job["stage"] in DETECTION_STAGES:
            set_pause(True)


def score_detection(r, attempt):
    fz = fuzzy_pick_score(r["conf"], r["e"], config["r_pick"], config["r_verify"])
    if not r["centered"]:
        fz["action"] = "REJECT"
    fz.update(cat=r["cat"], cls=r["cls"], zone=r["zone"], attempt=attempt, ts=time.time())
    last_fuzzy.clear()
    last_fuzzy.update(fz)
    return fz


def handle_detect(epoch: int):
    """ESP32 gui DETECT: nhan dien (2 camera) + logic mo roi gui pha 1."""
    try:
        # VERIFY = "chưa chắc" -> giữ băng tải, nhận diện lại (tối đa FUZZY_VERIFY_RETRIES lần)
        for attempt in range(1 + FUZZY_VERIFY_RETRIES):
            if epoch != job_epoch or arm_paused:
                return
            direct = not config["use_fuzzy"]
            r = run_detection(early_pick=direct)
            with job_lock:
                if epoch != job_epoch or r is None:
                    return
                last_result.clear()
                last_result.update(r, ts=time.time())
                if not r["ok"]:
                    if r.get("track"):
                        track_position()
                    else:
                        wait_job(f"Không nhận diện được: {r['reason']}")
                    return
                label = r["cat_label"]
                if not r["centered"]:
                    score_detection(r, attempt + 1)
                    track_position()
                    return
                if r["conf"] < config["min_conf"]:
                    track_position()
                    return
            fz = score_detection(r, attempt + 1)
            if direct:
                ev_id = None
                break
            ev_id = log_fuzzy(r["cat"], r["cls"], r["zone"], fz)
            add_log("FUZZY", f'{label}: conf={fz["conf"]} e={fz["e"]} -> R={fz["R"]} => {fz["action"]} (lần {attempt + 1})')
            if fz["action"] != "VERIFY":
                break
            with job_lock:
                if epoch != job_epoch:
                    return
                set_job("VERIFY", f"Fuzzy VERIFY (R={fz['R']}): giữ băng tải, nhận diện lại...",
                        cat=r["cat"], cls=r["cls"], zone=r["zone"])
        with job_lock:
            if epoch != job_epoch or arm_paused:
                return
            if direct != (not config["use_fuzzy"]):
                track_position()
                return
            problem = arm_error()
            if problem:
                wait_job(problem)
                return
            dispatch_pick(r, fz, ev_id)
            sent = job["stage"] in ("RUN_ALL", "PHASE1")
        if direct:
            # Không để kết nối cơ sở dữ liệu làm chậm lệnh gắp hoặc cản nút Dừng.
            action = "PICK" if sent else "WAIT"
            add_log("MODEL", f'{label} · {r["zone"]} · {r["conf"]:.1%} → {action}')
            ev_id = log_fuzzy(r["cat"], r["cls"], r["zone"], dict(fz, action=action))
            with job_lock:
                if sent and epoch == job_epoch:
                    job["event_id"] = ev_id
    except Exception as e:
        with job_lock:
            if epoch == job_epoch:
                wait_job(f"Lỗi nhận diện: {e}")


def dispatch_pick(r, fz, ev_id):
    label = r["cat_label"]
    direct = not config.get("use_fuzzy", False)
    if not direct and fz["action"] == "REJECT":
        wait_job(f"Fuzzy REJECT (R={fz['R']}, conf={fz['conf']}, e={fz['e']}).")
        return
    if not direct and fz["action"] == "VERIFY":
        wait_job(f"Fuzzy vẫn VERIFY sau {1 + FUZZY_VERIFY_RETRIES} lần (R={fz['R']}).")
        return
    pick, place, reason = pick_and_place(r["zone"], r["cat"])
    if reason:
        wait_job(f"{label} ở vùng {r['zone_index']}. {reason} Hãy dạy đủ cả hai pha rồi nhận diện lại.")
        return
    merged, why = (merged_payload(pick, place) if config.get("merge_phases", True) else (None, "tắt gộp"))
    if merged:
        set_job("RUN_ALL", f"{label} ({r['cls']}, {r['conf']:.2f}) tại {r['zone']}: gắp - nâng - đưa - thả (1 mạch, {len(pick) + len(place)} bước)",
                cat=r["cat"], cls=r["cls"], zone=r["zone"], event_id=ev_id)
        if not send_to_esp32("RUN:" + merged):
            set_job("ERROR", "Gửi kịch bản gắp và thả thất bại. Kiểm tra UART.")
        return
    if config.get("merge_phases", True):
        add_log("SYS", f"Không gộp được 2 pha ({why}) -> chạy 2 pha riêng")
    set_job("PHASE1", f"{label} ({r['cls']}, {r['conf']:.2f}) tại {r['zone']}: gắp - nâng - đưa",
            cat=r["cat"], cls=r["cls"], zone=r["zone"], event_id=ev_id, place_payload=steps_to_payload(place))
    if not send_to_esp32("RUNHOLD:" + steps_to_payload(pick)):
        set_job("ERROR", "Gửi kịch bản gắp thất bại. Kiểm tra UART.")


def handle_done():
    with job_lock:
        stage, cat, ev_id = job["stage"], job["cat"], job.get("event_id")
        if stage == "PHASE1":
            place_payload = job.pop("place_payload", None)
            set_job("PHASE2", f"Pha 2: thả vào thùng '{CATEGORY_LABEL.get(cat, cat)}'")
            if not place_payload or not send_to_esp32("RUN:" + place_payload):
                set_job("ERROR", "Không gửi được pha thả. Băng chuyền vẫn dừng.")
        elif stage in ("PHASE2", "RUN_ALL"):
            stats["total"] += 1
            stats[f"cat_{cat}"] += 1
            reset_job(f"Hoàn tất ({CATEGORY_LABEL.get(cat, cat)})")
    if stage in ("PHASE2", "RUN_ALL") and ev_id:
        try:
            db.set_result(ev_id, "done")
        except Exception as ex:
            print(f"[DB] Lỗi cập nhật kết quả: {ex}")


def heartbeat_thread():
    """Gui PING deu dan khi da ket noi; neu server treo / ngat ket noi, firmware tu dung bang tai."""
    while True:
        time.sleep(HEARTBEAT_S)
        conn = serial_conn
        if conn is not None and conn.is_open:
            conn.send("PING")


def on_esp32_message(line: str, conn=None):
    global last_pong
    if conn is None:
        conn = serial_conn
    elif conn is not serial_conn:
        return  # Bỏ qua dữ liệu đến muộn từ cổng đã ngắt.
    if line == "PONG":                  # nhip tim: khong ghi log cho do day
        last_pong = time.time()
        return
    if not (line.startswith("LOG:") or line.startswith("STEP:")):
        add_log("RX", line)
    if line == "READY":                 # board vua khoi dong -> dat lai kenh PCA da luu
        if conn:
            # Firmware cũ chỉ in chân trên dòng báo lỗi trước READY.
            conn.board = {k: conn.board[k] for k in ("sda", "scl") if k in conn.board}
            last_pong = 0.0
        reset_job("ESP32 vừa khởi động, băng tải dừng")
        send_servo_setup()
    elif line.startswith("STATUS:"):
        board = dict(item.split("=", 1) for item in line[7:].split(",") if "=" in item)
        with job_lock:
            if conn:
                for key in ("sda", "scl"):
                    if key in conn.board and board.get("pca") == "ERROR":
                        board.setdefault(key, conn.board[key])
                conn.board = board
            problem = board_arm_error(board)
            if problem:
                set_job("ERROR", problem, map_pending=board.get("pca") == "OK")
            elif board.get("drive") == "ERROR":
                set_job("ERROR", "Lỗi bộ điều khiển băng tải. Kiểm tra PWM và encoder.")
            elif job["stage"] == "IDLE" and board.get("state") == "DETECTING" and board.get("belt") == "STOP":
                wait_job("ESP32 đang giữ vật từ lần trước. Kiểm tra vùng gắp trước khi tiếp tục.")
            elif job["stage"] == "IDLE":
                reset_job("ESP32 đã nhận cấu hình")
    elif line.startswith(("MAP_SET:", "ERROR:SETMAP", "ERROR:PCA9685")):
        with job_lock:
            if not conn:
                return
            if line.startswith("ERROR:PCA9685"):
                pins = re.search(r"SDA=(\d+),\s*SCL=(\d+)", line)
                if pins:
                    conn.board.update(sda=pins[1], scl=pins[2])
                conn.board.update(pca="ERROR", map="WAIT")
                if "loi I2C" in line:
                    conn.board["i2c"] = "WRITE"
                set_job("ERROR", board_arm_error(conn.board))
            elif line.startswith("ERROR:SETMAP"):
                conn.board["map"] = "WAIT"
            conn.map_reply = line
            conn.map_ack.set()
    elif line == "STATE:IDLE":
        # DETECT co the vo hang doi UART ngay truoc khi nguoi dung bam STOP.
        with job_lock:
            if job["stage"] in (*DETECTION_STAGES, "WAITING"):
                reset_job("ESP32 đã hủy lượt nhận diện")
    elif line == "DETECT":
        with job_lock:
            if job["stage"] != "IDLE":
                add_log("SYS", "Bỏ qua DETECT trùng")
            elif arm_paused:
                wait_job("Cảm biến đã thấy vật. Tay máy đang tạm dừng.")
            else:
                start_detection()
    elif line == "DONE":
        handle_done()
    elif line.startswith("ERROR:Detection timeout"):
        with job_lock:
            if job["stage"] in DETECTION_STAGES:
                wait_job("ESP32 báo quá thời gian nhận diện. Kiểm tra vật rồi thử lại.")
    elif line == "STATE:LINK_LOST":
        set_job("ERROR", "Mất kết nối ESP32, băng tải đã dừng. Kiểm tra tay máy trước khi chạy lại.")
    elif line.startswith(("ERROR:Belt STALL", "ERROR:Encoder", "ERROR:RUN:", "ERROR:BELT: kiem tra")):
        set_job("ERROR", line[6:])


# ============================================================================
# FLASK
# ============================================================================
app = Flask(__name__, template_folder=os.path.join(BASE_DIR, "templates"))


def ok(**kw):
    return jsonify({"success": True, **kw})


def fail(msg: str, code: int = 400):
    return jsonify({"success": False, "error": msg}), code


# ---- Dang nhap + phan quyen: admin = moi thao tac; viewer = chi xem (GET) ----
SESSION_TTL = 12 * 3600
ADMIN_ONLY = ("/admin", "/dashboard", "/api/users", "/api/events", "/api/stats-db")   # chi admin (khop theo tien to)
sessions: Dict[str, Dict[str, Any]] = {}      # shortcut: trong bo nho, mat khi khoi dong lai server


@app.before_request
def guard():
    p = request.path
    if p in ("/login", "/api/login", "/api/login/verify", "/api/login/resend"):
        return None
    s = sessions.get(request.cookies.get("token", ""))
    if not s or s["exp"] < time.time():
        if p.startswith(("/api/", "/video")):
            return fail("Chưa đăng nhập", 401)
        return redirect("/login")
    g.sess = s
    if s["role"] != "admin" and p.startswith(ADMIN_ONLY):    # "nguoi dung" dung trang dieu khien, khong vao trang quan ly
        return fail("Chỉ admin mới dùng được", 403) if p.startswith("/api/") else redirect("/")
    return None


@app.route("/login")
def login_page():
    return render_template("login.html")


# ---- Admin phai nhap ma 6 so gui ve email (ADMIN_EMAIL) moi vao duoc; "nguoi dung" (viewer) dang nhap thuong ----
OTP_TTL, OTP_MAX_TRIES, OTP_RESEND_S = 300, 5, 30
otp_pending: Dict[str, Dict[str, Any]] = {}      # trong bo nho, het han sau 5 phut


def send_admin_otp(code: str) -> None:
    """Gui ma ve ADMIN_EMAIL qua SMTP (cau hinh trong .env). Loi cau hinh -> RuntimeError."""
    env = os.environ.get
    user, pw, to = env("SMTP_USER", ""), env("SMTP_PASS", ""), env("ADMIN_EMAIL", "")
    if not (user and pw and to):
        raise RuntimeError("Chưa cấu hình email: điền SMTP_USER, SMTP_PASS, ADMIN_EMAIL trong file .env")
    msg = EmailMessage()
    msg["Subject"], msg["From"], msg["To"] = "Mã đăng nhập Admin - Robot phân loại trái cây", user, to
    msg.set_content(f"Mã đăng nhập Admin của bạn: {code}\n\nMã có hiệu lực {OTP_TTL // 60} phút. "
                    "Nếu không phải bạn đăng nhập, hãy bỏ qua email này và đổi mật khẩu.")
    host, port = env("SMTP_HOST", "smtp.gmail.com"), int(env("SMTP_PORT", "587"))
    if port == 465:
        with smtplib.SMTP_SSL(host, port, timeout=15) as srv:
            srv.login(user, pw)
            srv.send_message(msg)
    else:
        with smtplib.SMTP(host, port, timeout=15) as srv:
            srv.starttls()
            srv.login(user, pw)
            srv.send_message(msg)


def _issue_otp(pending: str, username: str) -> Optional[str]:
    """Tao + gui ma. Tra ve None neu OK, nguoc lai thong bao loi."""
    code = f"{secrets.randbelow(10 ** 6):06d}"
    try:
        send_admin_otp(code)
    except RuntimeError as ex:
        return str(ex)
    except Exception as ex:
        print(f"[Email] Lỗi gửi mã: {ex}")
        return "Không gửi được email (kiểm tra SMTP_USER / SMTP_PASS trong .env, Gmail cần Mật khẩu ứng dụng)"
    now = time.time()
    for k in [k for k, v in otp_pending.items() if v["exp"] < now]:
        otp_pending.pop(k, None)
    otp_pending[pending] = {"user": username, "code": code, "exp": now + OTP_TTL, "tries": 0, "sent": now}
    return None


def _mask_email(e: str) -> str:
    name, _, dom = e.partition("@")
    return (name[:1] + "***@" + dom) if dom else ""


def _start_session(user: str, role: str):
    token = secrets.token_urlsafe(32)
    sessions[token] = {"user": user, "role": role, "exp": time.time() + SESSION_TTL}
    resp = jsonify({"success": True, "role": role})
    resp.set_cookie("token", token, max_age=SESSION_TTL, httponly=True, samesite="Strict")
    return resp


@app.route("/api/login", methods=["POST"])
def api_login():
    d = request.get_json(silent=True) or {}
    name = str(d.get("username", "")).strip()
    role = db.check_login(name, str(d.get("password", "")))
    if not role:
        return fail("Sai tên đăng nhập hoặc mật khẩu", 401)
    if d.get("tab") == "admin":
        if role != "admin":
            return fail("Tài khoản này không phải admin", 403)
        pending = secrets.token_urlsafe(24)
        err = _issue_otp(pending, name)
        if err:
            return fail(err, 502)
        return jsonify({"success": True, "step": "otp", "pending": pending,
                        "email": _mask_email(os.environ.get("ADMIN_EMAIL", ""))})
    if role == "admin":                   # admin khong duoc vao bang tab thuong (se bo qua ma email)
        return fail("Admin phải đăng nhập ở tab Admin (cần mã gửi về email)", 403)
    return _start_session(name, role)


@app.route("/api/login/verify", methods=["POST"])
def api_login_verify():
    d = request.get_json(silent=True) or {}
    key = str(d.get("pending", ""))
    p = otp_pending.get(key)
    if not p or p["exp"] < time.time():
        otp_pending.pop(key, None)
        return fail("Mã đã hết hạn, hãy đăng nhập lại", 410)
    p["tries"] += 1
    if p["tries"] > OTP_MAX_TRIES:
        otp_pending.pop(key, None)
        return fail("Nhập sai quá nhiều lần, hãy đăng nhập lại", 410)
    if not hmac.compare_digest(p["code"], str(d.get("code", "")).strip()):
        return fail(f"Mã không đúng (còn {OTP_MAX_TRIES - p['tries']} lần thử)", 401)
    otp_pending.pop(key, None)
    return _start_session(p["user"], "admin")


@app.route("/api/login/resend", methods=["POST"])
def api_login_resend():
    key = str((request.get_json(silent=True) or {}).get("pending", ""))
    p = otp_pending.get(key)
    if not p or p["exp"] < time.time():
        return fail("Phiên đã hết hạn, hãy đăng nhập lại", 410)
    wait = OTP_RESEND_S - (time.time() - p["sent"])
    if wait > 0:
        return fail(f"Chờ {int(wait) + 1} giây rồi gửi lại", 429)
    err = _issue_otp(key, p["user"])
    return fail(err, 502) if err else ok()


@app.route("/api/logout", methods=["POST"])
def api_logout():
    sessions.pop(request.cookies.get("token", ""), None)
    return ok()


@app.route("/api/users", methods=["POST"])
def api_add_user():
    d = request.get_json(silent=True) or {}
    name, pw, role = str(d.get("username", "")).strip(), str(d.get("password", "")), d.get("role")
    if not name or len(pw) < 8 or role not in db.ROLES:
        return fail("Cần username, mật khẩu ≥ 8 ký tự, role admin|viewer")
    try:
        db.add_user(name, pw, role)
    except db.IntegrityError:
        return fail("Tên đăng nhập đã tồn tại", 409)
    return ok()


def _dates():
    since, until = request.args.get("since") or None, request.args.get("until") or None
    date = re.compile(r"\d{4}-\d{2}-\d{2}")
    if any(v and not date.fullmatch(v) for v in (since, until)):
        raise ValueError("since/until phải dạng YYYY-MM-DD")
    return since, until


def _query_events(max_limit: int):
    a = request.args
    n = max(1, min(max_limit, int(a.get("limit", 100))))
    since, until = _dates()
    return db.list_events(n, a.get("category") or None, a.get("action") or None, since, until)


@app.route("/api/events")
def api_events():
    try:
        return jsonify({"events": _query_events(1000)})
    except ValueError as ex:
        return fail(str(ex))


@app.route("/api/events.csv")
def api_events_csv():
    """Bao cao: xuat lich su (theo bo loc) ra CSV, mo duoc bang Excel."""
    import csv
    import io
    try:
        rows = _query_events(100000)
    except ValueError as ex:
        return fail(str(ex))
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["id", "ts", "category", "model_class", "zone", "conf", "e", "R", "action", "result"])
    for r in rows:
        w.writerow([r[k] for k in ("id", "ts", "category", "model_class", "zone", "conf", "e", "R", "action", "result")])
    return Response("﻿" + buf.getvalue(), mimetype="text/csv; charset=utf-8",
                    headers={"Content-Disposition": "attachment; filename=lich_su.csv"})


@app.route("/dashboard")
def dashboard_page():
    return redirect("/admin#dash")


@app.route("/api/stats-db")
def api_stats_db():
    try:
        return jsonify(db.stats(*_dates()))
    except ValueError as ex:
        return fail(str(ex))


@app.route("/api/me")
def api_me():
    return jsonify({"user": g.sess["user"], "role": g.sess["role"]})


@app.route("/admin")
def admin_page():
    if g.sess["role"] != "admin":
        return redirect("/dashboard")
    return render_template("admin.html")


@app.route("/")
def index():
    return render_template("phanloai.html")


def _mjpeg(slot: int):
    previous = None
    while True:
        frame, ts = cams[slot].get()
        if frame is not None and ts == previous:
            time.sleep(0.005)
            continue
        previous = ts
        if frame is None:
            frame = np.zeros((360, 640, 3), np.uint8)
            msg = "Camera 2 dang tat" if cams[slot].target < 0 else f"Chua co tin hieu camera {slot}"
            cv2.putText(frame, msg, (150, 185), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (180, 180, 180), 2)
        else:
            frame = draw_overlay(frame, slot)
        okk, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if okk:
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"
        time.sleep(0.25 if frame is None or not ts else 1 / 30)


@app.route("/video")
@app.route("/video/<int:slot>")
def video(slot: int = 1):
    if slot not in cams:
        return fail("Camera không hợp lệ", 404)
    return Response(_mjpeg(slot), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/state")
def api_state():
    with job_lock:
        j = dict(job)
        j.pop("place_payload", None)
        conn = serial_conn
        problem = arm_error()
        board = dict(conn.board) if conn else {}
    with _scn_lock:
        counts = {k: len(v) for k, v in scenarios.items()}
    cameras = {str(s): cams[s].status() for s in CAM_SLOTS}
    return jsonify({
        "connected": bool(conn and conn.is_open),
        "esp_alive": esp_connected(),
        "arm_error": problem, "board": board,
        "port": conn.port if conn else None,
        "cameras": cameras, "live_detections": live_detections(cameras),
        "model_ready": model is not None, "model_error": model_error,
        "categories": categories_info(), "model_classes": model_classes_info(),
        "zones": ZONE_IDS, "servo_names": SERVO_NAMES,
        "paused": arm_paused,
        "job": j, "last_result": last_result, "config": config, "fuzzy": last_fuzzy,
        "step_counts": counts, "stats": dict(stats),
        "logs": list(logs)[-60:],
    })


# ---- Cong COM ----
@app.route("/api/ports")
def api_ports():
    return jsonify({"ports": [{"device": p.device, "description": p.description or ""}
                              for p in serial.tools.list_ports.comports()]})


@app.route("/api/connect", methods=["POST"])
def api_connect():
    global serial_conn, last_pong
    d = request.get_json(silent=True) or {}
    port = d.get("port")
    if not port:
        return fail("Chưa chọn cổng COM")
    with job_lock, serial_lock:
        reset_job("Đang kết nối ESP32")
        last_pong = 0.0
        if serial_conn:
            serial_conn.send("STOP")
            serial_conn.disconnect()
        conn = SerialConnection(port, int(d.get("baud", DEFAULT_BAUD)))
        conn.callbacks.append(lambda line: on_esp32_message(line, conn))
        if not conn.connect():
            serial_conn = None
            add_log("SYS", conn.last_error)
            return fail(conn.last_error)
        serial_conn = conn
    add_log("SYS", f"Đã kết nối {port}")
    send_servo_setup()  # Neu board reset, READY se yeu cau gui lai.
    return ok(port=port)


@app.route("/api/disconnect", methods=["POST"])
def api_disconnect():
    global serial_conn
    with job_lock, serial_lock:
        reset_job("Đã ngắt kết nối ESP32")
        if serial_conn:
            serial_conn.send("STOP")
            serial_conn.disconnect()
        serial_conn = None
    add_log("SYS", "Đã ngắt kết nối")
    return ok()


# ---- Camera ----
@app.route("/api/cameras")
def api_cameras():
    return jsonify({"cameras": list_cameras(),
                    "current": {str(s): cams[s].target for s in CAM_SLOTS}})


@app.route("/api/camera", methods=["POST"])
def api_camera():
    d = request.get_json(silent=True) or {}
    with camera_config_lock:
        targets = {slot: worker.target for slot, worker in cams.items()}
        try:
            if "cameras" in d:
                targets = {s: int(d["cameras"][str(s)]) for s in CAM_SLOTS}
            else:
                slot = int(d.get("slot", 1))
                if slot not in cams:
                    return fail("Chỉ có Camera 1 và Camera 2")
                targets[slot] = int(d["index"])
        except (TypeError, ValueError, KeyError, IndexError):
            return fail("Index camera không hợp lệ")
        if targets[1] < 0 or targets[2] < -1:
            return fail("Chọn camera chính và chọn hoặc tắt camera phụ")
        if targets[1] == targets[2]:
            return fail("Hai camera phải khác nhau")
        if os.name == "nt" and any(i >= 0 and str(i) not in config.get("usb_cameras", {})
                                   for i in targets.values()):
            return fail("Chỉ sử dụng camera USB đã cấu hình")
        for slot, idx in targets.items():
            cams[slot].set_target(idx)
        config.update(camera=targets[1], camera2=targets[2])
        _save_json(CONFIG_FILE, config)
    return ok(current=targets)


# ---- Canh tay ----
@app.route("/api/servo", methods=["POST"])
def api_servo():
    d = request.get_json(silent=True) or {}
    try:
        sid, ang = int(d["id"]), int(d["angle"])
    except Exception:
        return fail("Thiếu id/angle")
    if not (0 <= sid < SERVO_COUNT and 0 <= ang <= 180):
        return fail("Ngoài phạm vi")
    # Giao dien dung id 0..5, firmware ESP32 dung id 1..6 -> +1
    return teach_motion(f"SERVO:{sid + 1}:{ang}")


def teach_motion(cmd):
    with job_lock:
        problem = arm_error()
        if problem:
            return fail(problem, 503)
        pause_for_teaching()
        return ok() if send_to_esp32(cmd) else fail("Gửi UART thất bại", 503)


@app.route("/api/pca-map", methods=["POST"])
def api_pca_map():
    """Doi kenh PCA9685 cua tung servo ngay tren web (khong can sua Arduino)."""
    m = (request.get_json(silent=True) or {}).get("map")
    try:
        m = [int(c) for c in m]
    except Exception:
        return fail("Bảng kênh không hợp lệ")
    if len(m) != SERVO_COUNT or not all(0 <= c < PCA_CHANNELS for c in m):
        return fail(f"Cần {SERVO_COUNT} kênh, mỗi kênh từ 0 đến {PCA_CHANNELS - 1}")
    if len(set(m)) != SERVO_COUNT:
        return fail("Hai servo không được dùng chung một kênh")
    with pca_map_lock:
        conn = serial_conn
        sent = bool(conn and conn.is_open)
        if sent:
            # Không thử servo trên bảng kênh cũ nếu ESP32 từ chối SETMAP.
            with job_lock:
                if conn is not serial_conn or not esp_connected():
                    return fail("ESP32 chưa phản hồi.", 503)
                if conn.board.get("pca") != "OK":
                    return fail(board_arm_error(conn.board), 503)
                conn.board["map"] = "WAIT"
                conn.map_ack.clear()
                if not send_pca_map(m):
                    return fail("Gửi bảng kênh thất bại.", 503)
            if not conn.map_ack.wait(1.5):
                return fail("ESP32 chưa xác nhận bảng kênh.", 504)
            with job_lock:
                if (conn is not serial_conn or not esp_connected() or conn.board.get("pca") != "OK"
                        or conn.map_reply != "MAP_SET:" + ",".join(map(str, m))):
                    return fail("ESP32 chưa nhận đúng bảng kênh. Kiểm tra tay máy và thử lại.", 409)
                conn.board["map"] = "OK"
                if job.get("map_pending") and conn.board.get("drive") == "OK":
                    reset_job("ESP32 đã nhận bảng kênh servo")
        config["pca_map"] = m
        _save_json(CONFIG_FILE, config)
    add_log("SYS", "Kênh PCA: " + ", ".join(f"{SERVO_NAMES[i]}→CH{c}" for i, c in enumerate(m)))
    return ok(map=m, sent=sent)


@app.route("/api/positions")
def api_positions():
    pos = request_positions()
    return ok(angles=pos) if pos else fail("Không đọc được vị trí từ ESP32", 504)


@app.route("/api/home", methods=["POST"])
def api_home():
    """Ve vi tri ban dau (HOME)."""
    return teach_motion("HOME")


@app.route("/api/home/save", methods=["POST"])
def api_home_save():
    """Luu vi tri hien tai lam HOME moi."""
    pos = request_positions()
    if not pos:
        return fail("Không đọc được vị trí hiện tại", 504)
    send_to_esp32("SETHOME:" + ",".join(map(str, pos)) + "|0")
    _save_json(os.path.join(DATA_DIR, "home.json"), {"angles": pos, "delay_ms": 0})
    return ok(angles=pos)


@app.route("/api/skip", methods=["POST"])
def api_skip():
    # Trang cũ có thể vẫn còn nút Bỏ qua.
    return fail("Đã tắt bỏ qua vật. Hãy hoàn tất gắp và thả.", 409)


@app.route("/api/retry-pick", methods=["POST"])
def api_retry_pick():
    with job_lock:
        if job["stage"] != "WAITING":
            return fail("Không có vật đang chờ gắp", 409)
        if arm_paused:
            return fail("Tay máy đang tạm dừng. Hãy bật lại chế độ tự động.", 409)
        if not esp_connected():
            return fail("Kiểm tra kết nối ESP32 trước khi gắp.", 503)
        start_detection()
        return ok()


def manual_run(cmd, **result):
    """Không để lệnh chạy thử đưa ESP32 ra khỏi trạng thái đang giữ vật."""
    with job_lock:
        if job["stage"] == "ERROR":
            return fail(job["note"], 409)
        if job["stage"] != "IDLE":
            return fail("Đang xử lý vật. Không thể chạy băng chuyền hoặc chạy thử kịch bản.", 409)
        problem = arm_error()
        if problem:
            return fail(problem, 503)
        return ok(**result) if send_to_esp32(cmd) else fail("UART chưa kết nối", 503)


@app.route("/api/pause", methods=["POST"])
def api_pause():
    """Bat/tat TAM DUNG cánh tay. Body: {"paused": true|false}; bo trong -> dao trang thai."""
    d = request.get_json(silent=True) or {}
    on = (not arm_paused) if "paused" not in d else bool(d["paused"])
    return ok(paused=set_pause(on))


@app.route("/api/belt", methods=["POST"])
def api_belt():
    d = request.get_json(silent=True) or {}
    act = d.get("action")
    if act == "start":
        return manual_run("BELT:START")
    elif act == "stop":
        cmd = "BELT:STOP"
    elif act == "speed":
        cmd = f"BELT:SPEED:{max(0, min(100, int(d.get('value', 60))))}"
    else:
        return fail("action không hợp lệ")
    return ok() if send_to_esp32(cmd) else fail("UART chưa kết nối", 503)


@app.route("/api/stop", methods=["POST"])
def api_stop():
    with job_lock:
        sent = send_to_esp32("STOP")
        reset_job("Đã dừng cánh tay và băng tải" if sent else "Không gửi được STOP qua UART")
        return ok() if sent else fail("Không gửi được STOP qua UART", 503)


# ---- Kich ban ----
@app.route("/api/scenarios")
def api_scenarios():
    with _scn_lock:
        return jsonify({"scenarios": scenarios})


@app.route("/api/scenarios/<key>", methods=["POST"])
def api_scn_save(key):
    if key not in valid_keys():
        return fail("Khóa kịch bản không hợp lệ")
    good, msg, steps = validate_steps((request.get_json(silent=True) or {}).get("steps"))
    if not good:
        return fail(msg)
    pause_for_teaching()
    with _scn_lock:
        scenarios[key] = steps
        _save_json(SCENARIO_FILE, scenarios)
    return ok(steps=steps)


@app.route("/api/scenarios/<key>/append", methods=["POST"])
def api_scn_append(key):
    """Them buoc = vi tri hien tai cua canh tay."""
    if key not in valid_keys():
        return fail("Khóa kịch bản không hợp lệ")
    pause_for_teaching()
    angles = request_positions()
    source = "esp32"
    if angles is None:
        angles = (request.get_json(silent=True) or {}).get("angles")
        source = "ui"
    if angles is None:
        return fail("Không đọc được vị trí hiện tại", 504)
    with _scn_lock:
        cur = [list(s) for s in scenarios.get(key, [])]
        cur.append(list(angles))
        good, msg, steps = validate_steps(cur)
        if not good:
            return fail(msg)
        scenarios[key] = steps
        _save_json(SCENARIO_FILE, scenarios)
    return ok(steps=steps, source=source)


@app.route("/api/scenarios/play-both", methods=["POST"])
def api_scn_play_both():
    """Chay thu LIEN MACH: kich ban GAP cua 1 vung + kich ban THA cua 1 nhom (nhu luc chay tu dong)."""
    d = request.get_json(silent=True) or {}
    zone, cat = d.get("zone"), d.get("category")
    if zone not in ZONE_IDS:
        return fail("Vùng gắp không hợp lệ")
    if cat not in CATEGORY_IDS:
        return fail("Nhóm trái cây không hợp lệ")
    pick, place, reason = pick_and_place(zone, cat)
    if reason:
        return fail(reason)
    payload, why = merged_payload(pick, place)
    if not payload:
        return fail("Không gộp được: " + why)
    return manual_run("RUN:" + payload, steps=len(pick) + len(place))


@app.route("/api/scenarios/<key>/play", methods=["POST"])
def api_scn_play(key):
    if key not in valid_keys():
        return fail("Khóa kịch bản không hợp lệ")
    with _scn_lock:
        steps = scenarios.get(key, [])
    if not steps:
        return fail("Kịch bản đang trống")
    return manual_run("RUN:" + steps_to_payload(steps))


# ---- Cau hinh nhan dien ----
def _parse_roi(v):
    x, y, w, h = [float(a) for a in v]
    if not (0 <= x < 1 and 0 <= y < 1 and 0.05 <= w <= 1 and 0.05 <= h <= 1 and x + w <= 1.001 and y + h <= 1.001):
        raise ValueError
    return [x, y, w, h]


@app.route("/api/config", methods=["POST"])
def api_config():
    d = request.get_json(silent=True) or {}
    if "center_radius_pct" in d:
        pct = d["center_radius_pct"]
        if type(pct) is not int or not 10 <= pct <= MAX_CENTER_RADIUS_PCT:
            return fail(f"Bán kính vòng tâm phải từ 10% đến {MAX_CENTER_RADIUS_PCT}%")
    for key in ("roi", "roi2"):
        if key in d:
            try:
                config[key] = _parse_roi(d[key])
            except Exception:
                return fail("ROI không hợp lệ / vượt khung hình")
    if "min_conf" in d:
        config["min_conf"] = max(YOLO_MIN_CONF, min(0.99, float(d["min_conf"])))
    if "min_agree" in d:
        config["min_agree"] = max(0.34, min(1.0, float(d["min_agree"])))
    if "r_pick" in d or "r_verify" in d:
        rp = float(d.get("r_pick", config.get("r_pick", 70.0)))
        rv = float(d.get("r_verify", config.get("r_verify", 40.0)))
        if not (0 <= rv < rp <= 100):
            return fail("Cần 0 ≤ ngưỡng VERIFY < ngưỡng PICK ≤ 100")
        config["r_pick"], config["r_verify"] = rp, rv
    if "settle_s" in d:
        config["settle_s"] = max(0.0, min(5.0, float(d["settle_s"])))
    if "use_fuzzy" in d:
        config["use_fuzzy"] = bool(d["use_fuzzy"])
    if "merge_phases" in d:
        config["merge_phases"] = bool(d["merge_phases"])
    if "live_detect" in d:
        config["live_detect"] = bool(d["live_detect"])
    if "center_radius_pct" in d:
        config["center_radius_pct"] = pct
    _save_json(CONFIG_FILE, config)
    return ok(config=config)


@app.route("/api/class-map", methods=["POST"])
def api_class_map():
    """Gan lop cua model vao 1 trong 3 nhom rac."""
    d = request.get_json(silent=True) or {}
    cls, cat = d.get("cls"), d.get("category")
    if cls not in model_names.values():
        return fail("Lớp không có trong model")
    if cat not in CATEGORY_IDS:
        return fail("Nhóm trái cây không hợp lệ")
    config.setdefault("class_map", {})[cls] = cat
    _save_json(CONFIG_FILE, config)
    add_log("SYS", f"Lớp '{cls}' -> nhóm '{CATEGORY_LABEL[cat]}'")
    return ok(model_classes=model_classes_info())


@app.route("/api/test-detect", methods=["POST"])
def api_test_detect():
    """Thu nhan dien (khong gui lenh cho robot)."""
    if model is None:
        load_model()
    r = run_detection()
    last_result.clear()
    last_result.update(r, ts=time.time())
    if r["ok"]:
        r["fuzzy"] = score_detection(r, 0)
    return jsonify({"success": r["ok"], **r})


def already_running() -> bool:
    """Windows cho 2 server cung nghe 1 cong -> request roi vao server nay, luc vao server kia, serial 'bi ban'.
    Neu da co server tra loi tren cong nay thi KHONG chay them."""
    import socket
    try:
        with socket.create_connection(("127.0.0.1", SERVER_PORT), timeout=0.6):
            return True
    except OSError:
        return False


def main():
    if already_running():
        print(f"[!] Đã có một server đang chạy ở http://localhost:{SERVER_PORT}. "
              "Tắt nó (Ctrl+C trong cửa sổ đó) rồi chạy lại, tránh 2 server tranh cổng COM.")
        sys.exit(1)
    db.init()
    load_model()
    for w in cams.values():
        threading.Thread(target=w.run, daemon=True).start()
    threading.Thread(target=live_detect_thread, daemon=True).start()
    threading.Thread(target=heartbeat_thread, daemon=True).start()
    print(f"Mở trình duyệt: http://localhost:{SERVER_PORT}")
    app.run(host=SERVER_HOST, port=SERVER_PORT, debug=False, threaded=True)


if __name__ == "__main__":
    main()
