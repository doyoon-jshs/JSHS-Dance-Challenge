# recorder.py
import os
import sys
import time
import math
import json
import argparse
from typing import Optional
import cv2
import numpy as np
import mediapipe as mp

"""
Dance Game - Pose Recorder
- 영상(파일) 또는 웹캠에서 포즈를 추정해 시간축과 함께 JSON으로 저장
- 프리뷰: 흰 배경 스틱맨
- 옵션: MP3 동시 재생(VLC 탐색)

JSON에는 다음의 오디오 관련 필드가 항상 포함됩니다:
  "audio_path": "C:/.../track.mp3"         # 절대경로(없으면 null)
  "music_path": "C:/.../track.mp3"         # 호환용 동등 키
  "audio_exists": true/false                # 파일 존재 여부
  "audio_filename": "track.mp3"            # 베이스 파일명(없으면 null)
"""

# ===================== 기본 설정(필요시 하드코딩) =====================
MODE = "video"          # "video" 또는 "webcam"
VIDEO_PATH = r"C:\Users\clovy\OneDrive\바탕 화면\Dance Game\Takedown.mp4"
WEBCAM_INDEX = 0
WEBCAM_MIRROR = True

# 비워두면 오디오 재생 안 함. CLI --audio 로 덮어쓰기 가능.
AUDIO_MP3_PATH = r"C:\Users\clovy\OneDrive\바탕 화면\Dance Game\Takedown.mp3"

# VLC가 비표준 경로에 설치된 경우 지정(비우면 자동 탐색)
VLC_DIR_OVERRIDE = ""

# 기본 저장 파일명(경로 미지정 시 현재 폴더)
OUTPUT_JSON = r"C:\Users\clovy\OneDrive\바탕 화면\Dance Game\Takedown.json"

# 추정/프리뷰 설정
MAX_PROC_HEIGHT = 720
PREVIEW_HEIGHT = 720
MODEL_COMPLEXITY = 1    # 0(lite), 1, 2
MIN_DET_CONF = 0.5
VIS_THRESH = 0.3

# 스틱맨 스타일
LINE_THICKNESS = 10
HEAD_THICKNESS = 10
HEAD_SCALE_FROM_EARS = 0.35
HEAD_SCALE_FROM_EYES = 0.60
HEAD_SCALE_FROM_SHOULDERS = 0.18
DEFAULT_HEAD_RADIUS_PX = 16
# =====================================================


# ===================== VLC 로더 (MP3 재생) =======================
def make_vlc_player(audio_path: Optional[str]):
    """
    Windows에서 libvlc.dll 경로를 자동으로 잡아 오디오(MP3)를 재생하는 player를 반환.
    실패 시 None 반환. audio_path가 없거나 존재하지 않으면 None.
    """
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

            import vlc  # noqa: F401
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
        import vlc  # noqa: F401
        instance = vlc.Instance("--no-video", "--intf", "dummy", "--quiet")
        media = instance.media_new(audio_path)
        player = instance.media_player_new()
        player.set_media(media)
        return player
    except Exception as e:
        print(f"[오디오] VLC 사용 불가: {e}")
        return None
# ===============================================================


# ================== MediaPipe Pose 초기화 ======================
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=MODEL_COMPLEXITY,
    enable_segmentation=False,
    min_detection_confidence=MIN_DET_CONF
)
# ===============================================================


# ========================== 유틸/그리기 =========================
def resize_to_max_height(img, max_h):
    h, w = img.shape[:2]
    if h <= 0 or h <= max_h:
        return img
    new_w = int(w * (max_h / h))
    return cv2.resize(img, (new_w, max_h), interpolation=cv2.INTER_AREA)

def resize_to_height(img, target_h):
    h, w = img.shape[:2]
    if h == 0 or h == target_h:
        return img
    new_w = int(w * (target_h / h))
    return cv2.resize(img, (new_w, target_h), interpolation=cv2.INTER_AREA)

def lm_ok(lm):
    return (getattr(lm, "visibility", 1.0)) >= VIS_THRESH

def to_px(lm, w, h):
    x = int(np.clip(lm.x * w, 0, w - 1))
    y = int(np.clip(lm.y * h, 0, h - 1))
    return (x, y)

def dist(p1, p2):
    return math.hypot(p1[0]-p2[0], p1[1]-p2[1])

def draw_stickman(canvas, landmarks, w, h):
    L = mp_pose.PoseLandmark
    FACE_IDX = {
        L.NOSE.value,
        L.LEFT_EYE_INNER.value, L.LEFT_EYE.value, L.LEFT_EYE_OUTER.value,
        L.RIGHT_EYE_INNER.value, L.RIGHT_EYE.value, L.RIGHT_EYE_OUTER.value,
        L.LEFT_EAR.value, L.RIGHT_EAR.value,
        L.MOUTH_LEFT.value, L.MOUTH_RIGHT.value
    }

    for a, b in mp_pose.POSE_CONNECTIONS:
        if a in FACE_IDX and b in FACE_IDX:
            continue
        la = landmarks[a]
        lb = landmarks[b]
        if lm_ok(la) and lm_ok(lb):
            p1 = to_px(la, w, h)
            p2 = to_px(lb, w, h)
            cv2.line(canvas, p1, p2, (0, 0, 0), LINE_THICKNESS, cv2.LINE_AA)

    color = (0, 0, 0)
    nose = landmarks[L.NOSE.value]
    if not lm_ok(nose):
        return
    center = to_px(nose, w, h)

    radius = None
    left_ear, right_ear = landmarks[L.LEFT_EAR.value], landmarks[L.RIGHT_EAR.value]
    if lm_ok(left_ear) and lm_ok(right_ear):
        le = to_px(left_ear, w, h)
        re = to_px(right_ear, w, h)
        radius = max(2, int(dist(le, re) * HEAD_SCALE_FROM_EARS))

    if radius is None:
        left_eye, right_eye = landmarks[L.LEFT_EYE_OUTER.value], landmarks[L.RIGHT_EYE_OUTER.value]
        if lm_ok(left_eye) and lm_ok(right_eye):
            le = to_px(left_eye, w, h)
            re = to_px(right_eye, w, h)
            radius = max(2, int(dist(le, re) * HEAD_SCALE_FROM_EYES))

    if radius is None:
        l_sh, r_sh = landmarks[L.LEFT_SHOULDER.value], landmarks[L.RIGHT_SHOULDER.value]
        if lm_ok(l_sh) and lm_ok(r_sh):
            ls = to_px(l_sh, w, h)
            rs = to_px(r_sh, w, h)
            radius = max(2, int(dist(ls, rs) * HEAD_SCALE_FROM_SHOULDERS))

    if radius is None:
        radius = DEFAULT_HEAD_RADIUS_PX

    cv2.circle(canvas, center, radius, color, HEAD_THICKNESS, cv2.LINE_AA)

    l_sh, r_sh = landmarks[L.LEFT_SHOULDER.value], L.RIGHT_SHOULDER.value
    l_sh = landmarks[L.LEFT_SHOULDER.value]
    r_sh = landmarks[L.RIGHT_SHOULDER.value]
    if lm_ok(l_sh) and lm_ok(r_sh):
        shoulder_mid = (int((l_sh.x + r_sh.x) * 0.5 * w), int((l_sh.y + r_sh.y) * 0.5 * h))
        v = (shoulder_mid[0] - center[0], shoulder_mid[1] - center[1])
        norm = math.hypot(v[0], v[1])
        if norm > 1e-6:
            ux, uy = v[0] / norm, v[1] / norm
            neck_anchor = (int(center[0] + ux * radius), int(center[1] + uy * radius))
            cv2.line(canvas, neck_anchor, shoulder_mid, (0, 0, 0), LINE_THICKNESS, cv2.LINE_AA)
# ===============================================================


# ========================= 경로 해석기 ==========================
def resolve_output_path(default_name: str, out_arg: Optional[str], outdir_arg: Optional[str]) -> str:
    """
    우선순위: --out > --outdir > default_name
    --out 이 파일 경로(.json 확장자)면 그대로 사용
    --out 이 디렉터리이거나 확장자가 없으면 그 디렉터리에 타임스탬프 파일명
    --outdir 은 디렉터리로 간주
    상위 폴더가 없으면 생성
    """
    ts = time.strftime("%Y%m%d_%H%M%S")
    auto_name = f"pose_recording_{ts}.json"

    if out_arg:
        looks_like_dir = (
            out_arg.endswith(os.sep) or
            os.path.isdir(out_arg) or
            os.path.splitext(out_arg)[1].lower() != ".json"
        )
        if looks_like_dir:
            dirpath = out_arg if out_arg.strip() else "."
            os.makedirs(dirpath, exist_ok=True)
            return os.path.abspath(os.path.join(dirpath, auto_name))
        parent = os.path.dirname(out_arg)
        if parent:
            os.makedirs(parent, exist_ok=True)
        return os.path.abspath(out_arg)

    if outdir_arg:
        os.makedirs(outdir_arg, exist_ok=True)
        return os.path.abspath(os.path.join(outdir_arg, auto_name))

    parent = os.path.dirname(default_name)
    if parent:
        os.makedirs(parent, exist_ok=True)
    return os.path.abspath(default_name)
# ===============================================================


def main(output_path: Optional[str] = None, audio_path_cli: Optional[str] = None):
    # 오디오 경로 결정(상수 < CLI --audio)
    audio_path = audio_path_cli if audio_path_cli is not None else AUDIO_MP3_PATH
    audio_abs = os.path.abspath(audio_path) if audio_path else None
    audio_exists = bool(audio_abs and os.path.exists(audio_abs))
    audio_filename = os.path.basename(audio_abs) if audio_abs else None

    # 캡처 소스 준비
    if MODE == "video":
        cap = cv2.VideoCapture(VIDEO_PATH)
        if not cap.isOpened():
            print(f"오류: 동영상 파일({VIDEO_PATH})을 열 수 없습니다.")
            sys.exit(1)
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 1e-3:
            fps = 30.0
        frame_duration = 1.0 / fps
        fps_hint = float(fps)
    elif MODE == "webcam":
        cap = cv2.VideoCapture(WEBCAM_INDEX, cv2.CAP_DSHOW)
        if not cap.isOpened():
            print("[웹캠] 열 수 없습니다.")
            sys.exit(1)
        frame_duration = None
        fps_hint = None
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        if WEBCAM_MIRROR:
            print("[웹캠] 미러 모드 ON")
    else:
        print("MODE는 'video' 또는 'webcam'이어야 합니다.")
        sys.exit(1)

    # 오디오 플레이어 준비(파일 존재할 때만)
    player = None
    if audio_exists:
        player = make_vlc_player(audio_abs)
        if player is None:
            print("[오디오] VLC를 찾지 못해 MP3 재생 없이 진행합니다.")
        else:
            try:
                player.play()
                time.sleep(0.2)
            except Exception as e:
                print(f"[오디오] 재생 실패: {e}")
                player = None
    else:
        if audio_abs:
            print(f"[오디오] 파일이 존재하지 않습니다: {audio_abs}")

    # JSON 버퍼/메타데이터
    out = {
        "version": "dg_pose_v1",
        "source": MODE,
        "video_path": os.path.abspath(VIDEO_PATH) if (MODE == "video" and VIDEO_PATH) else None,
        "audio_path": audio_abs,           # 요청사항: mp3 절대경로 저장
        "music_path": audio_abs,           # 호환용 키(메인 코드가 music_path를 기대할 수도 있음)
        "audio_exists": audio_exists,      # 파일 존재 여부
        "audio_filename": audio_filename,  # 파일명만
        "proc_height": MAX_PROC_HEIGHT,
        "landmark_count": 33,
        "fps_hint": fps_hint,
        "frames": []
    }

    resolved_output = output_path if output_path else os.path.abspath(OUTPUT_JSON)
    print("녹화를 시작합니다. 'q' 키를 누르면 종료 및 JSON 저장.")
    print(f"[저장 예정] {resolved_output}")
    print(f"[오디오 경로] {audio_abs if audio_abs else 'None'} (exists={audio_exists})")

    start_wall = time.perf_counter()
    frame_index = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                if MODE == "video":
                    print("영상 종료.")
                else:
                    print("웹캠 프레임 수신 실패.")
                break

            if MODE == "webcam" and WEBCAM_MIRROR:
                frame = cv2.flip(frame, 1)

            frame = resize_to_max_height(frame, MAX_PROC_HEIGHT)
            h, w = frame.shape[:2]
            canvas = np.full((h, w, 3), 255, dtype=np.uint8)

            frame.flags.writeable = False
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(rgb)
            frame.flags.writeable = True

            # 타임스탬프
            if MODE == "video":
                t = frame_index * frame_duration
            else:
                t = time.perf_counter() - start_wall

            if results and results.pose_landmarks:
                lms = results.pose_landmarks.landmark
                landmarks_json = [
                    {"id": i, "x": lm.x, "y": lm.y, "z": lm.z, "v": lm.visibility}
                    for i, lm in enumerate(lms)
                ]
                draw_stickman(canvas, lms, w, h)
            else:
                landmarks_json = []

            out["frames"].append({"t": float(t), "landmarks": landmarks_json})

            # 프리뷰
            preview = resize_to_height(canvas, PREVIEW_HEIGHT)
            cv2.imshow("Recorder Preview (Stickman, White BG)", preview)

            # 비디오 모드이면 과속 방지
            if MODE == "video":
                target_elapsed = frame_index * frame_duration
                now_elapsed = time.perf_counter() - start_wall
                if target_elapsed > now_elapsed:
                    time.sleep(min(target_elapsed - now_elapsed, 0.05))

            frame_index += 1

            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("사용자 종료.")
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()
        pose.close()
        if 'player' in locals() and player is not None:
            try:
                player.stop()
            except Exception:
                pass

        # JSON 저장
        try:
            parent = os.path.dirname(resolved_output)
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(resolved_output, "w", encoding="utf-8") as f:
                json.dump(out, f, ensure_ascii=False, indent=2)
            print(f"[저장 완료] {resolved_output} (frames={len(out['frames'])})")
        except Exception as e:
            print(f"[저장 실패] {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Dance Game - Pose Recorder")
    parser.add_argument(
        "--out",
        help="출력 경로를 지정. 파일(.json) 또는 디렉터리. 디렉터리나 확장자 미지정 시 자동 파일명으로 저장.",
        default=None
    )
    parser.add_argument(
        "--outdir",
        help="출력 디렉터리 지정. 타임스탬프가 포함된 파일명으로 저장.",
        default=None
    )
    parser.add_argument(
        "--audio",
        help="재생/기록할 MP3 경로. JSON의 audio_path/music_path로 저장됩니다.",
        default=None
    )
    args = parser.parse_args()

    resolved_path = resolve_output_path(OUTPUT_JSON, args.out, args.outdir)
    main(output_path=resolved_path, audio_path_cli=args.audio)
