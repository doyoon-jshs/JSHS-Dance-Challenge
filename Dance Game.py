# Dance Game.py — Windowed UI (English) + Unicode Font Fallback + Centered Menu
# + Smooth Countdown (optional pose on countdown) + Bigger In-Game Fonts
# + Complete + [R]=Back to Menu, [Q]=Exit
# + DPI awareness for crisp 1920x1080 rendering on Windows
import os
import sys
import time
import json
import math
import glob
import cv2
import numpy as np
import mediapipe as mp
import ctypes
from types import SimpleNamespace

# ================ User Settings =================
# Folder to scan *.json recorded by recorder.py
DANCES_DIR = r"C:\Users\clovy\OneDrive\바탕 화면\Dance Game"

# Audio: leave empty to use audio_path inside each JSON
AUDIO_MP3_OVERRIDE = r""

# If VLC is in a non-standard path (e.g., r"C:\Program Files\VideoLAN\VLC")
VLC_DIR_OVERRIDE = ""

# Window (no fullscreen for smoother perf)
WINDOW_WIDTH  = 1920
WINDOW_HEIGHT = 1080
TARGET_FPS = 60

# Countdown
COUNTDOWN_SEC = 3
COUNTDOWN_FPS = 60
COUNTDOWN_POSE_PREVIEW = True   # True: draw webcam stickman during countdown (can cause lag)

AUDIO_PREROLL_SEC = 0.15   # small preroll; also shifts timeline origin

# Webcam
WEBCAM_INDEX = 0
WEBCAM_MIRROR = True
MAX_CAM_PROC_HEIGHT = 720

# MediaPipe Pose
MODEL_COMPLEXITY = 1
MIN_DET_CONF = 0.5

# Accuracy smoothing (EMA)
ACCURACY_SMOOTH_ALPHA = 0.2

# Stickman style
VIS_THRESH = 0.3
LINE_THICKNESS = 10
HEAD_THICKNESS = 10
HEAD_SCALE_FROM_EARS = 0.35
HEAD_SCALE_FROM_EYES = 0.60
HEAD_SCALE_FROM_SHOULDERS = 0.18
DEFAULT_HEAD_RADIUS_PX = 16

# -------- Similarity guard (IMPORTANT) -----------
MIN_BONES_FOR_SCORE = 6         # out of 12 bones
COVERAGE_PENALTY_GAMMA = 1.2
# =================================================

# Optional custom font path (leave empty to auto-detect)
FONT_PATH = ""  # e.g., r"C:\Windows\Fonts\malgun.ttf"

# ---------------- DPI Awareness (Windows) ----------------
def enable_dpi_awareness():
    try:
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))  # PerMonitorV2
        return
    except Exception:
        pass
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # Per-monitor DPI aware
        return
    except Exception:
        pass
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass
# --------------------------------------------------------

# ---------------- VLC Loader ---------------------
def make_vlc_player(audio_path: str):
    if not audio_path or not os.path.exists(audio_path):
        return None

    candidates = []
    if VLC_DIR_OVERRIDE:
        candidates.append(VLC_DIR_OVERRIDE)

    pf = os.environ.get("ProgramFiles", r"C:\Program Files")
    pfx86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
    localapp = os.environ.get("LOCALAPPDATA", "")
    candidates += [
        os.path.join(pf, "VideoLAN", "VLC"),
        os.path.join(pfx86, "VideoLAN", "VLC"),
        os.path.join(localapp, "Programs", "VideoLAN", "VLC") if localapp else "",
    ]
    candidates = [c for c in candidates if c and os.path.isdir(c)]

    def try_with_dir(vlc_dir):
        try:
            lib_path = os.path.join(vlc_dir, "libvlc.dll")
            if not os.path.exists(lib_path):
                return None
            try:
                os.add_dll_directory(vlc_dir)  # Python 3.8+
            except Exception:
                os.environ["PATH"] = vlc_dir + os.pathsep + os.environ.get("PATH", "")
            plugins = os.path.join(vlc_dir, "plugins")
            if os.path.isdir(plugins):
                os.environ["VLC_PLUGIN_PATH"] = plugins

            import vlc  # noqa
            instance = vlc.Instance("--no-video", "--intf", "dummy", "--quiet")
            media = instance.media_new(audio_path)
            player = instance.media_player_new()
            player.set_media(media)
            return player
        except Exception:
            return None

    for d in candidates:
        player = try_with_dir(d)
        if player is not None:
            return player

    try:
        import vlc  # noqa
        instance = vlc.Instance("--no-video", "--intf", "dummy", "--quiet")
        media = instance.media_new(audio_path)
        player = instance.media_player_new()
        player.set_media(media)
        return player
    except Exception:
        return None

def get_vlc_progress(player):
    if player is None:
        return None, None, False
    try:
        cur_ms = player.get_time()
        tot_ms = player.get_length()
        state  = str(player.get_state())
        ended = ("Ended" in state) or (tot_ms > 0 and cur_ms >= 0 and cur_ms >= tot_ms - 5)
        cur_s = None if cur_ms < 0 else cur_ms / 1000.0
        tot_s = None if tot_ms < 0 else tot_ms / 1000.0
        return cur_s, tot_s, ended
    except Exception:
        return None, None, False
# -------------------------------------------------

# ------------ MediaPipe Pose / constants ----------
mp_pose = mp.solutions.pose
L = mp_pose.PoseLandmark
# -------------------------------------------------

# ---------------- Text Rendering ------------------
PIL_AVAILABLE = False
try:
    from PIL import Image, ImageDraw, ImageFont
    PIL_AVAILABLE = True
except Exception:
    PIL_AVAILABLE = False

_font_cache = {}  # (size_px, path) -> ImageFont
_detected_font_path = None

def _detect_unicode_font():
    """Choose a Unicode-capable font automatically on Windows if FONT_PATH is not set."""
    # SAFE read to avoid NameError if module-level constant is missing
    user_font = globals().get("FONT_PATH", "")
    if user_font and os.path.isfile(user_font):
        return user_font
    windir = os.environ.get("WINDIR", r"C:\Windows")
    fonts_dir = os.path.join(windir, "Fonts")
    candidates = [
        "malgun.ttf",            # Malgun Gothic (Korean)
        "segoeui.ttf",           # Segoe UI
        "arialuni.ttf",          # Arial Unicode MS (if installed)
        "MSYH.TTC", "msyh.ttc",  # Microsoft YaHei (CJK)
        "NotoSansCJK-Regular.ttc",
        "NotoSans-Regular.ttf",
        "arial.ttf",
    ]
    for name in candidates:
        path = os.path.join(fonts_dir, name)
        if os.path.isfile(path):
            return path
    return ""  # fallback to OpenCV Hershey

def _get_font(size_px):
    global _detected_font_path
    if not PIL_AVAILABLE:
        return None
    if _detected_font_path is None:
        _detected_font_path = _detect_unicode_font()
    key = (size_px, _detected_font_path)
    if key in _font_cache:
        return _font_cache[key]
    try:
        font = ImageFont.truetype(_detected_font_path, size_px) if _detected_font_path else ImageFont.load_default()
    except Exception:
        font = ImageFont.load_default()
    _font_cache[key] = font
    return font

def _draw_text_pil(canvas, text, x_center, y_baseline, size_px=36, center=True):
    img = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img)
    draw = ImageDraw.Draw(pil_img)
    font = _get_font(size_px)
    if font is None:
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
        x = int(x_center - (tw // 2)) if center else x_center
        y = int(y_baseline)
        cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,0), 2, cv2.LINE_AA)
        return
    bbox = draw.textbbox((0,0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    x = int(x_center - (tw // 2)) if center else x_center
    y = int(y_baseline - th * 0.5)
    draw.text((x, y), text, font=font, fill=(0,0,0))
    canvas[:] = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

def draw_text_center(canvas, text, y, font_px=36):
    if PIL_AVAILABLE:
        _draw_text_pil(canvas, text, canvas.shape[1] // 2, y, size_px=font_px, center=True)
    else:
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 3)
        x = (canvas.shape[1] - tw) // 2
        cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,0,0), 3, cv2.LINE_AA)
# -------------------------------------------------

# ----------------- Canvas / Viewports -------------
class Viewport(SimpleNamespace):
    x: int; y: int; w: int; h: int

def make_canvas(width: int, height: int):
    return np.full((height, width, 3), 255, dtype=np.uint8)

def resize_to_max_height(img, max_h):
    h, w = img.shape[:2]
    if h <= 0 or h <= max_h:
        return img
    new_w = int(w * (max_h / h))
    return cv2.resize(img, (new_w, max_h), interpolation=cv2.INTER_AREA)
# -------------------------------------------------

# ----------------- Stickman drawing ----------------
def lm_ok(lm):
    return (getattr(lm, "visibility", 1.0)) >= VIS_THRESH

def to_px(lm, vp: Viewport):
    x = int(np.clip(lm.x * vp.w, 0, vp.w - 1)) + vp.x
    y = int(np.clip(lm.y * vp.h, 0, vp.h - 1)) + vp.y
    return (x, y)

def dist(p1, p2):
    return math.hypot(p1[0]-p2[0], p1[1]-p2[1])

def draw_stickman(canvas, landmarks, vp: Viewport):
    FACE_IDX = {
        L.NOSE.value,
        L.LEFT_EYE_INNER.value, L.LEFT_EYE.value, L.LEFT_EYE_OUTER.value,
        L.RIGHT_EYE_INNER.value, L.RIGHT_EE.value if hasattr(L, "RIGHT_EE") else L.RIGHT_EYE.value, L.RIGHT_EYE_OUTER.value,
        L.LEFT_EAR.value, L.RIGHT_EAR.value,
        L.MOUTH_LEFT.value, L.MOUTH_RIGHT.value
    }
    for a, b in mp_pose.POSE_CONNECTIONS:
        if a in FACE_IDX and b in FACE_IDX:
            continue
        la = landmarks[a]; lb = landmarks[b]
        if lm_ok(la) and lm_ok(lb):
            p1 = to_px(la, vp); p2 = to_px(lb, vp)
            cv2.line(canvas, p1, p2, (0,0,0), LINE_THICKNESS, cv2.LINE_AA)

    nose = landmarks[L.NOSE.value]
    if not lm_ok(nose):
        return
    center = to_px(nose, vp)
    radius = None
    le, re = landmarks[L.LEFT_EAR.value], landmarks[L.RIGHT_EAR.value]
    if lm_ok(le) and lm_ok(re):
        radius = max(2, int(dist(to_px(le, vp), to_px(re, vp)) * HEAD_SCALE_FROM_EARS))
    if radius is None:
        le2, re2 = landmarks[L.LEFT_EYE_OUTER.value], landmarks[L.RIGHT_EYE_OUTER.value]
        if lm_ok(le2) and lm_ok(re2):
            radius = max(2, int(dist(to_px(le2, vp), to_px(re2, vp)) * HEAD_SCALE_FROM_EYES))
    if radius is None:
        lsh, rsh = landmarks[L.LEFT_SHOULDER.value], landmarks[L.RIGHT_SHOULDER.value]
        if lm_ok(lsh) and lm_ok(rsh):
            radius = max(2, int(dist(to_px(lsh, vp), to_px(rsh, vp)) * HEAD_SCALE_FROM_SHOULDERS))
    if radius is None:
        radius = DEFAULT_HEAD_RADIUS_PX
    cv2.circle(canvas, center, radius, (0,0,0), HEAD_THICKNESS, cv2.LINE_AA)

    lsh, rsh = landmarks[L.LEFT_SHOULDER.value], landmarks[L.RIGHT_SHOULDER.value]
    if lm_ok(lsh) and lm_ok(rsh):
        lsp = to_px(lsh, vp); rsp = to_px(rsh, vp)
        shoulder_mid = ((lsp[0] + rsp[0]) // 2, (lsp[1] + rsp[1]) // 2)
        v = (shoulder_mid[0] - center[0], shoulder_mid[1] - center[1])
        n = math.hypot(v[0], v[1])
        if n > 1e-6:
            ux, uy = v[0]/n, v[1]/n
            neck_anchor = (int(center[0] + ux*radius), int(center[1] + uy*radius))
            cv2.line(canvas, neck_anchor, shoulder_mid, (0,0,0), LINE_THICKNESS, cv2.LINE_AA)
# -------------------------------------------------

# --------------- JSON load / convert ---------------
def convert_json_landmarks(lm_list, total=33):
    arr = [SimpleNamespace(x=0.0, y=0.0, z=0.0, visibility=0.0) for _ in range(total)]
    for d in lm_list:
        try:
            idx = int(d.get("id", -1))
            if 0 <= idx < total:
                arr[idx] = SimpleNamespace(
                    x=float(d.get("x", 0.0)),
                    y=float(d.get("y", 0.0)),
                    z=float(d.get("z", 0.0)),
                    visibility=float(d.get("v", d.get("visibility", 0.0)))
                )
        except Exception:
            continue
    return arr

def load_recorder_json(path):
    if not path or not os.path.exists(path):
        print("Error: JSON not found.")
        return [], 0.0, {}
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict) or "frames" not in data:
        print("Error: Not a recorder.py format (dict with 'frames').")
        return [], 0.0, {}
    frames = [fr for fr in data.get("frames", []) if "t" in fr and "landmarks" in fr]
    frames.sort(key=lambda fr: float(fr["t"]))
    last_t = float(frames[-1]["t"]) if frames else 0.0
    meta = {
        "version": data.get("version", ""),
        "source": data.get("source", ""),
        "proc_height": data.get("proc_height", None),
        "landmark_count": int(data.get("landmark_count", 33)),
        "fps_hint": data.get("fps_hint", None),
        "audio_path": data.get("audio_path", None),
        "video_path": data.get("video_path", None),
        "title": data.get("title", None),
    }
    return frames, last_t, meta
# -------------------------------------------------

# --------------- Similarity (normalize/compare) ----
BONES = [
    (L.LEFT_SHOULDER.value,  L.LEFT_ELBOW.value),
    (L.LEFT_ELBOW.value,     L.LEFT_WRIST.value),
    (L.RIGHT_SHOULDER.value, L.RIGHT_ELBOW.value),
    (L.RIGHT_ELBOW.value,    L.RIGHT_WRIST.value),
    (L.LEFT_HIP.value,       L.LEFT_KNEE.value),
    (L.LEFT_KNEE.value,      L.LEFT_ANKLE.value),
    (L.RIGHT_HIP.value,      L.RIGHT_KNEE.value),
    (L.RIGHT_KNEE.value,     L.RIGHT_ANKLE.value),
    (L.LEFT_SHOULDER.value,  L.LEFT_HIP.value),
    (L.RIGHT_SHOULDER.value, L.RIGHT_HIP.value),
    (L.LEFT_SHOULDER.value,  L.RIGHT_SHOULDER.value),
    (L.LEFT_HIP.value,       L.RIGHT_HIP.value),
]
LR_SWAP = {
    L.LEFT_SHOULDER.value:  L.RIGHT_SHOULDER.value,
    L.RIGHT_SHOULDER.value: L.LEFT_SHOULDER.value,
    L.LEFT_ELBOW.value:     L.RIGHT_ELBOW.value,
    L.RIGHT_ELBOW.value:    L.LEFT_ELBOW.value,
    L.LEFT_WRIST.value:     L.RIGHT_WRIST.value,
    L.RIGHT_WRIST.value:    L.LEFT_WRIST.value,
    L.LEFT_HIP.value:       L.RIGHT_HIP.value,
    L.RIGHT_HIP.value:      L.LEFT_HIP.value,
    L.LEFT_KNEE.value:      L.RIGHT_KNEE.value,
    L.RIGHT_KNEE.value:     L.LEFT_KNEE.value,
    L.LEFT_ANKLE.value:     L.RIGHT_ANKLE.value,
    L.RIGHT_ANKLE.value:    L.LEFT_ANKLE.value,
    L.LEFT_EAR.value:       L.RIGHT_EAR.value,
    L.RIGHT_EAR.value:      L.LEFT_EAR.value,
}

def _get_point(lms, idx):
    lm = lms[idx]
    return np.array([lm.x, lm.y], dtype=np.float32), float(getattr(lm, "visibility", 1.0))

def _midpoint(p1, p2):
    return (p1 + p2) * 0.5

def normalize_skeleton(lms):
    p_lh, v_lh = _get_point(lms, L.LEFT_HIP.value)
    p_rh, v_rh = _get_point(lms, L.RIGHT_HIP.value)
    p_ls, v_ls = _get_point(lms, L.LEFT_SHOULDER.value)
    p_rs, v_rs = _get_point(lms, L.RIGHT_SHOULDER.value)
    p_nose, v_nose = _get_point(lms, L.NOSE.value)

    have_hips = (v_lh >= VIS_THRESH and v_rh >= VIS_THRESH)
    have_sh   = (v_ls >= VIS_THRESH and v_rs >= VIS_THRESH)
    if have_hips:
        center = _midpoint(p_lh, p_rh)
    elif have_sh:
        center = _midpoint(p_ls, p_rs)
    elif v_nose >= VIS_THRESH:
        center = p_nose.copy()
    else:
        return None

    scale = None
    if have_hips and have_sh:
        scale = np.linalg.norm(_midpoint(p_ls, p_rs) - _midpoint(p_lh, p_rh))
    if scale is None or scale < 1e-6:
        if have_sh:
            scale = np.linalg.norm(p_ls - p_rs)
    if scale is None or scale < 1e-6:
        if have_hips:
            scale = np.linalg.norm(p_lh - p_rh)
    if scale is None or scale < 1e-6:
        return None

    angle = 0.0
    if have_sh:
        vec = p_rs - p_ls
        angle = math.atan2(vec[1], vec[0])
    cos_a = math.cos(-angle)
    sin_a = math.sin(-angle)
    R = np.array([[cos_a, -sin_a],
                  [sin_a,  cos_a]], dtype=np.float32)

    pts = {}
    needed = set([i for pair in BONES for i in pair] + [L.NOSE.value, L.LEFT_EAR.value, L.RIGHT_EAR.value])
    for idx in needed:
        lm = lms[idx]
        v = float(getattr(lm, "visibility", 1.0))
        if v < VIS_THRESH:
            continue
        p = np.array([lm.x, lm.y], dtype=np.float32)
        p = (p - center)
        p = (R @ p)
        p = p / scale
        pts[idx] = (p, v)
    return pts

def mirror_skeleton_pts(pts):
    mirrored = {}
    for idx, (p, v) in pts.items():
        swap_idx = LR_SWAP.get(idx, idx)
        mirrored[swap_idx] = (p.copy(), v)
    return mirrored

def bone_unit_vectors_with_weights(pts):
    vecs = {}
    wts = {}
    for a, b in BONES:
        if a in pts and b in pts:
            pa, va = pts[a]; pb, vb = pts[b]
            v = pb - pa
            n = np.linalg.norm(v)
            if n > 1e-6:
                vecs[(a, b)] = v / n
                wts[(a, b)] = float(min(max(va, 0.0), 1.0) * min(max(vb, 0.0), 1.0))
    return vecs, wts, len(vecs)

def compare_skeletons(pts_cam, pts_ref):
    vc, wc, cnt_cam = bone_unit_vectors_with_weights(pts_cam)
    vr, wr, cnt_ref = bone_unit_vectors_with_weights(pts_ref)
    if cnt_ref == 0:
        return None
    keys = [k for k in vc.keys() if k in vr]
    if len(keys) < MIN_BONES_FOR_SCORE:
        return None
    dots = []
    weights = []
    for k in keys:
        d = float(np.clip(np.dot(vc[k], vr[k]), -1.0, 1.0))
        w = min(wc.get(k, 1.0), wr.get(k, 1.0))
        dots.append((d + 1.0) * 0.5)
        weights.append(w)
    sum_w = float(np.sum(weights))
    if sum_w < 1e-6:
        return None
    raw = float(np.sum(np.array(dots) * np.array(weights)) / sum_w)
    coverage = len(keys) / float(cnt_ref)
    score = raw * (coverage ** COVERAGE_PENALTY_GAMMA)
    return float(np.clip(score, 0.0, 1.0))
# -------------------------------------------------

# --------------------- Start UI -------------------
def list_dance_jsons(directory):
    paths = sorted(glob.glob(os.path.join(directory, "*.json")))
    return [p for p in paths if os.path.isfile(p)]

def draw_menu_center(canvas, items, sel_idx):
    h, w = canvas.shape[:2]
    draw_text_center(canvas, "JSHS DANCE CHALLENGE", 60, font_px=92)
    draw_text_center(canvas, "Select: Enter, Up: W, Down: S, Quit: Q", 170, font_px=28)

    top_gap_y = 230
    if not items:
        draw_text_center(canvas, "No JSON files found", h//2, font_px=40)
        draw_text_center(canvas, f"Folder: {DANCES_DIR}", h//2 + 50, font_px=22)
        return

    visible = 9
    line_gap_px = 50
    center_y = (h + top_gap_y) // 2
    top_index = max(0, min(sel_idx - visible//2, max(0, len(items) - visible)))
    start_y = center_y - (visible//2) * line_gap_px

    for i in range(top_index, min(len(items), top_index + visible)):
        name = os.path.splitext(os.path.basename(items[i]))[0]
        is_sel = (i == sel_idx)
        text = ("> " if is_sel else "  ") + name
        y = start_y + (i - top_index) * line_gap_px
        draw_text_center(canvas, text, y, font_px=(38 if is_sel else 32))

    draw_text_center(canvas, f"{sel_idx+1}/{len(items)}", h - 36, font_px=22)

def select_dance_ui(win_title, out_w, out_h):
    items = list_dance_jsons(DANCES_DIR)
    if not items:
        while True:
            canvas = make_canvas(out_w, out_h)
            draw_menu_center(canvas, items, 0)
            cv2.imshow(win_title, canvas)
            key = cv2.waitKey(1)
            if key in (ord('q'), ord('Q'), 27):
                return None
    sel = 0
    while True:
        canvas = make_canvas(out_w, out_h)
        draw_menu_center(canvas, items, sel)
        cv2.imshow(win_title, canvas)
        key = cv2.waitKey(1)
        if key == -1:
            continue
        if key in (ord('q'), ord('Q'), 27):
            return None
        if key in (ord('w'), ord('W'), 2490368):
            sel = (sel - 1) % len(items)
        elif key in (ord('s'), ord('S'), 2621440):
            sel = (sel + 1) % len(items)
        elif key in (2424832,):
            sel = (sel - 5) % len(items)
        elif key in (2555904,):
            sel = (sel + 5) % len(items)
        elif key in (13,):
            return items[sel]
# -------------------------------------------------

# ------------------- Countdown --------------------
def run_countdown(win_title, out_w, out_h, lms0, vp_left, vp_right, cap, pose_cam):
    start = time.perf_counter()
    duration = float(COUNTDOWN_SEC)
    frame_interval = 1.0 / float(COUNTDOWN_FPS)

    while True:
        loop_start = time.perf_counter()
        elapsed = loop_start - start
        remaining = max(0.0, duration - elapsed)
        number = int(math.ceil(remaining))

        canvas = make_canvas(out_w, out_h)
        draw_text_center(canvas, "JSHS DANCE CHALLENGE", 90, font_px=72)
        draw_text_center(canvas, "Get Ready!", 170, font_px=36)

        draw_stickman(canvas, lms0, vp_left)

        if cap.isOpened():
            ok, frame = cap.read()
            if ok and frame is not None:
                if WEBCAM_MIRROR:
                    frame = cv2.flip(frame, 1)
                frame = resize_to_max_height(frame, MAX_CAM_PROC_HEIGHT)
                if COUNTDOWN_POSE_PREVIEW:
                    frame.flags.writeable = False
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    results = pose_cam.process(rgb)
                    frame.flags.writeable = True
                    if results and results.pose_landmarks:
                        draw_stickman(canvas, results.pose_landmarks.landmark, vp_right)
                else:
                    cv2.rectangle(canvas,
                                  (vp_right.x, vp_right.y),
                                  (vp_right.x + vp_right.w, vp_right.y + vp_right.h),
                                  (0,0,0), 2, cv2.LINE_AA)
                    draw_text_center(canvas, "Stand here", vp_right.y + vp_right.h//2, font_px=28)

        if number > 0:
            draw_text_center(canvas, f"{number}", out_h//2 + 30, font_px=140)
        else:
            cv2.imshow(win_title, canvas)
            cv2.waitKey(1)
            break

        cv2.imshow(win_title, canvas)
        key = cv2.waitKey(1)
        if key in (ord('q'), ord('Q'), 27):
            return False

        elapsed_frame = time.perf_counter() - loop_start
        if elapsed_frame < frame_interval:
            time.sleep(frame_interval - elapsed_frame)

    return True
# -------------------------------------------------

def play_dance(win_title, out_w, out_h, chosen_json):
    frames, last_t, meta = load_recorder_json(chosen_json)
    if not frames:
        return "quit"

    half_w = out_w // 2
    vp_side = min(out_h, half_w)
    pad_x = (half_w - vp_side) // 2
    pad_y = (out_h - vp_side) // 2
    vp_left  = Viewport(x=pad_x, y=pad_y, w=vp_side, h=vp_side)
    vp_right = Viewport(x=half_w + pad_x, y=pad_y, w=vp_side, h=vp_side)

    audio_path = AUDIO_MP3_OVERRIDE if AUDIO_MP3_OVERRIDE else (meta.get("audio_path") or "")
    player = make_vlc_player(audio_path)

    cap = cv2.VideoCapture(WEBCAM_INDEX, cv2.CAP_DSHOW)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    pose_cam = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=MODEL_COMPLEXITY,
        enable_segmentation=False,
        min_detection_confidence=MIN_DET_CONF
    )

    lms0 = convert_json_landmarks(frames[0].get("landmarks", []), total=meta.get("landmark_count", 33))
    ok_go = run_countdown(win_title, out_w, out_h, lms0, vp_left, vp_right, cap, pose_cam)
    if not ok_go:
        try: pose_cam.close()
        except Exception: pass
        if cap.isOpened(): cap.release()
        if player is not None:
            try: player.stop()
            except Exception: pass
        return "quit"

    start_wall = time.perf_counter()
    if player is not None:
        try:
            player.play()
            time.sleep(AUDIO_PREROLL_SEC)
            start_wall = time.perf_counter() - AUDIO_PREROLL_SEC
        except Exception:
            pass

    idx = 0
    last_loop = time.perf_counter()
    frame_interval = 1.0 / float(TARGET_FPS)

    ACC_FONT = 44
    SCORE_FONT = 44

    accuracy_ema = None
    total_score = 0.0
    step_dt = 0.01
    step_accum = 0.0

    game_over = False
    final_score = 0.0

    while True:
        loop_start = time.perf_counter()
        dt = loop_start - last_loop
        last_loop = loop_start

        t_now = loop_start - start_wall
        while (not game_over) and idx + 1 < len(frames) and float(frames[idx + 1]["t"]) <= t_now:
            idx += 1

        cur_s, tot_s, ended_flag = get_vlc_progress(player)
        audio_known = (tot_s is not None and tot_s > 0.0)
        song_ended = ended_flag
        json_ended = (t_now >= last_t)
        if not game_over:
            if audio_known:
                if song_ended:
                    game_over = True
            else:
                if json_ended:
                    game_over = True
            if game_over:
                final_score = total_score
                if player is not None:
                    try: player.stop()
                    except Exception: pass

        canvas = make_canvas(out_w, out_h)

        if not game_over:
            fr = frames[idx]
            lms_json = convert_json_landmarks(fr.get("landmarks", []), total=meta.get("landmark_count", 33))
            draw_stickman(canvas, lms_json, vp_left)
            pts_ref = normalize_skeleton(lms_json)

            lms_cam = None
            if cap.isOpened():
                ok, frame = cap.read()
                if ok and frame is not None:
                    if WEBCAM_MIRROR:
                        frame = cv2.flip(frame, 1)
                    frame = resize_to_max_height(frame, MAX_CAM_PROC_HEIGHT)
                    frame.flags.writeable = False
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    results = pose_cam.process(rgb)
                    frame.flags.writeable = True
                    if results and results.pose_landmarks:
                        lms_cam = results.pose_landmarks.landmark
                        draw_stickman(canvas, lms_cam, vp_right)

            accuracy_now = None
            if pts_ref is not None and lms_cam is not None:
                pts_cam = normalize_skeleton(lms_cam)
                if pts_cam is not None:
                    s1 = compare_skeletons(pts_cam, pts_ref)
                    s2 = compare_skeletons(mirror_skeleton_pts(pts_cam), pts_ref)
                    best = None
                    if s1 is not None and s2 is not None:
                        best = s2 if s2 > s1 else s1
                    else:
                        best = s1 if s1 is not None else s2
                    if best is not None:
                        accuracy_now = best * 100.0

            if accuracy_now is not None:
                if accuracy_ema is None:
                    accuracy_ema = accuracy_now
                else:
                    accuracy_ema = (1.0 - ACCURACY_SMOOTH_ALPHA) * accuracy_ema + ACCURACY_SMOOTH_ALPHA * accuracy_now

            step_accum += dt
            acc_for_score = accuracy_ema if (accuracy_ema is not None) else 0.0
            while step_accum >= step_dt:
                total_score += acc_for_score * step_dt
                step_accum -= step_dt

            draw_text_center(canvas, "Accuracy: " + (f"{accuracy_ema:5.1f}%" if accuracy_ema is not None else "---"),
                             60, font_px=ACC_FONT)
            draw_text_center(canvas, f"Score: {total_score:7.1f}", 60 + 50, font_px=SCORE_FONT)

        else:
            draw_text_center(canvas, "Complete!", WINDOW_HEIGHT//2 - 60, font_px=72)
            draw_text_center(canvas, f"Final Score: {final_score:7.1f}", WINDOW_HEIGHT//2 + 10, font_px=56)
            draw_text_center(canvas, "Press R to return to Menu  |  Q to Exit", WINDOW_HEIGHT//2 + 70, font_px=28)

        cv2.imshow(win_title, canvas)

        key = cv2.waitKey(1)
        if not game_over:
            if key in (ord('q'), ord('Q')):
                try:
                    pose_cam.close()
                except Exception:
                    pass
                if cap.isOpened(): cap.release()
                if player is not None:
                    try: player.stop()
                    except Exception: pass
                return "quit"
        else:
            if key in (ord('q'), ord('Q')):
                try:
                    pose_cam.close()
                except Exception:
                    pass
                if cap.isOpened(): cap.release()
                return "quit"
            if key in (ord('r'), ord('R')):
                try:
                    pose_cam.close()
                except Exception:
                    pass
                if cap.isOpened(): cap.release()
                return "menu"

        elapsed_frame = time.perf_counter() - loop_start
        if elapsed_frame < (1.0 / float(TARGET_FPS)):
            time.sleep((1.0 / float(TARGET_FPS)) - elapsed_frame)

# -------------------------------------------------

def main():
    enable_dpi_awareness()  # crisp text at 1080p

    out_w, out_h = int(WINDOW_WIDTH), int(WINDOW_HEIGHT)
    window_title = 'JSHS Dance Challenge'
    cv2.namedWindow(window_title, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_title, out_w, out_h)

    while True:
        chosen_json = select_dance_ui(window_title, out_w, out_h)
        if not chosen_json:
            break
        result = play_dance(window_title, out_w, out_h, chosen_json)
        if result == "quit":
            break
        elif result == "menu":
            continue

    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
