"""
PRO-STARK: Douyin Visual Interaction Control System
Hand-gesture control for douyin.com video browsing.

Gesture Map (all static — no swipes):
  Palm Open  (all five extended)        → Space        (play/pause)
  Thumbs Up  (thumb up, others folded)  → Z            (like)
  V Sign     (index+middle extended)    → C            (collect)
  Index Up   (index pointing up)        → Down Arrow   (next video)
  Index Down (index pointing down)      → Up Arrow     (previous video)
  Thumb Right (thumb pointing right)    → G            (follow/unfollow)
  Thumb Left  (thumb pointing left)     → X            (toggle comment panel)
"""

import cv2
import mediapipe as mp
import numpy as np
from collections import deque
import pyautogui
import pygetwindow as gw
import time
import math
import sys

# pydirectinput bypasses Chromium's isTrusted filter on synthetic keys.
# Empirically verified: pyautogui.press('z') is rejected by Douyin's React
# listeners, but pydirectinput.press('z') is accepted. Mouse-click is still
# provided by pyautogui because pydirectinput's click has quirks.
import pydirectinput

# ============================================================
# Configuration
# ============================================================

CAMERA_ID = 0
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720

MODEL_COMPLEXITY = 1
MIN_DETECTION_CONFIDENCE = 0.7
MIN_TRACKING_CONFIDENCE = 0.7

SMOOTHING_WINDOW = 10
ONE_EURO_MIN_CUTOFF = 0.3
ONE_EURO_BETA = 0.007
ONE_EURO_DCUTOFF = 1.0

DIRECTION_THRESHOLD = 0.06  # minimum finger vector magnitude (normalized)
DIRECTION_RATIO = 0.5      # dominant component ratio for direction (cos 60deg ≈ 0.5)
# ThumbsUp must point distinctly upward, otherwise a casually-held fist with the
# thumb resting at ~20deg off vertical would be falsely classified as 'Like'.
# 0.95 ≈ cos 18deg, i.e. ±18deg tolerance from straight up.
THUMBS_UP_RATIO = 0.95

ACTION_COOLDOWN = 0.8
# Confidence metric: longest side of the hand bounding box, normalized by frame.
# 'Span' is preferred over 'area' because thin gestures (IndexUp/Down) have
# inherently small bbox area even when the hand is at a comfortable distance.
MIN_HAND_SPAN_RATIO = 0.18
DOUYIN_WINDOW_KEYWORDS = ["抖音", "Douyin", "douyin"]

# Button positions relative to Douyin window (0.0 to 1.0)
# NOTE: All actions now use Douyin's native keyboard shortcuts (Z/X/C/G/Space/etc),
# so these ratios and the _click_at helper are no longer used in the main flow.
# Kept for reference / future fallback when a target lacks a shortcut.
LIKE_BTN_X_RATIO = 0.93
LIKE_BTN_Y_RATIO = 0.40
COMMENT_BTN_X_RATIO = 0.93
COMMENT_BTN_Y_RATIO = 0.55
COLLECT_BTN_X_RATIO = 0.93
COLLECT_BTN_Y_RATIO = 0.72

FONT = cv2.FONT_HERSHEY_SIMPLEX
HUD_COLOR_ACTIVE = (0, 255, 0)
HUD_COLOR_IDLE = (0, 0, 255)
HUD_COLOR_INFO = (255, 255, 255)
HUD_COLOR_WARN = (0, 255, 255)

# PyAutoGUI safety
pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.05

# Suppress harmless libpng sRGB warnings from bundled assets
import warnings
warnings.filterwarnings("ignore", message=".*iCCP.*")


# ============================================================
# 1€ Filter (One Euro Filter) for signal smoothing
# ---
# Adaptive low-pass filter: tight smoothing at low velocity,
# responsive at high velocity.
# ============================================================

class OneEuroFilter:
    def __init__(self, min_cutoff=0.3, beta=0.007, d_cutoff=1.0, freq=30.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.freq = freq
        self.x_prev = None
        self.dx_prev = None
        self.last_time = None

    def _alpha(self, cutoff):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        te = 1.0 / self.freq
        return 1.0 / (1.0 + tau / te)

    def reset(self):
        self.x_prev = None
        self.dx_prev = None
        self.last_time = None

    def __call__(self, x, timestamp=None):
        if timestamp is None:
            timestamp = time.perf_counter()

        if self.x_prev is None:
            self.x_prev = x
            self.dx_prev = 0.0
            self.last_time = timestamp
            return x

        dt = timestamp - self.last_time
        if dt <= 0:
            dt = 1.0 / self.freq

        # Derivative
        dx = (x - self.x_prev) / dt

        # Smooth derivative
        alpha_d = self._alpha(self.d_cutoff)
        dx_hat = alpha_d * dx + (1.0 - alpha_d) * self.dx_prev

        # Adaptive cutoff
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)

        # Smooth signal
        alpha = self._alpha(cutoff)
        x_hat = alpha * x + (1.0 - alpha) * self.x_prev

        self.x_prev = x_hat
        self.dx_prev = dx_hat
        self.last_time = timestamp

        return x_hat


# ============================================================
# System State
# ============================================================

class SystemState:
    ACTIVE = "ACTIVE"
    IDLE = "IDLE"


# ============================================================
# Gesture Recognizer
# ============================================================

class GestureRecognizer:
    """MediaPipe Hands wrapper with smoothing and gesture classification."""

    # Landmark indices
    IDX_THUMB_MCP, IDX_THUMB_IP, IDX_THUMB_TIP = 2, 3, 4
    IDX_INDEX_MCP, IDX_INDEX_PIP, IDX_INDEX_TIP = 5, 6, 8
    IDX_MIDDLE_MCP, IDX_MIDDLE_PIP, IDX_MIDDLE_TIP = 9, 10, 12
    IDX_RING_MCP, IDX_RING_PIP, IDX_RING_TIP = 13, 14, 16
    IDX_PINKY_MCP, IDX_PINKY_PIP, IDX_PINKY_TIP = 17, 18, 20

    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            model_complexity=MODEL_COMPLEXITY,
            min_detection_confidence=MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
        )
        self.mp_draw = mp.solutions.drawing_utils
        self.mp_styles = mp.solutions.drawing_styles

        self.filter_x = OneEuroFilter(
            min_cutoff=ONE_EURO_MIN_CUTOFF, beta=ONE_EURO_BETA,
            d_cutoff=ONE_EURO_DCUTOFF,
        )
        self.filter_y = OneEuroFilter(
            min_cutoff=ONE_EURO_MIN_CUTOFF, beta=ONE_EURO_BETA,
            d_cutoff=ONE_EURO_DCUTOFF,
        )

        self.pos_history_x = deque(maxlen=SMOOTHING_WINDOW)
        self.pos_history_y = deque(maxlen=SMOOTHING_WINDOW)

        self.current_gesture = "None"
        self.smoothed_tip = (0.0, 0.0)
        self.hand_span_ratio = 0.0
        self.current_landmarks = None
        self.frame_shape = (CAMERA_HEIGHT, CAMERA_WIDTH)

    @staticmethod
    def _joint_angle(lm, a_id, b_id, c_id):
        a = np.array([lm.landmark[a_id].x, lm.landmark[a_id].y])
        b = np.array([lm.landmark[b_id].x, lm.landmark[b_id].y])
        c = np.array([lm.landmark[c_id].x, lm.landmark[c_id].y])
        ba, bc = a - b, c - b
        dot = np.dot(ba, bc)
        norm = np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6
        return float(np.degrees(np.arccos(np.clip(dot / norm, -1.0, 1.0))))

    def _is_finger_extended(self, lm, mcp_id, pip_id, tip_id):
        return self._joint_angle(lm, mcp_id, pip_id, tip_id) > 150

    def _is_finger_folded(self, lm, mcp_id, pip_id, tip_id):
        return self._joint_angle(lm, mcp_id, pip_id, tip_id) < 110

    def _other_four_folded(self, lm, exclude_mcp):
        """Tolerant check: at most ONE of the other four fingers may be extended.
        Allows a single stray finger so 'thumb left/right' and 'index up/down'
        still trigger when one neighbouring finger relaxes open."""
        extended_count = 0
        for mcp in [2, 5, 9, 13, 17]:
            if mcp == exclude_mcp:
                continue
            if mcp == 2:
                if self._is_finger_extended(lm, self.IDX_THUMB_MCP, self.IDX_THUMB_IP, self.IDX_THUMB_TIP):
                    extended_count += 1
            else:
                if self._is_finger_extended(lm, *self._finger_ids(mcp)):
                    extended_count += 1
        return extended_count <= 1

    @staticmethod
    def _dominant_component(dx, dy, target):
        """Return the ratio of the target direction component to Euclidean magnitude.
        Equivalent to cos(angle_from_target_axis). 0.5 threshold ≈ ±60deg tolerance.
        target: 'up' -> -dy, 'down' -> +dy, 'left' -> -dx, 'right' -> +dx."""
        mag = math.sqrt(dx * dx + dy * dy)
        if mag < DIRECTION_THRESHOLD:
            return 0.0
        if target == "up":
            return -dy / mag
        elif target == "down":
            return dy / mag
        elif target == "left":
            return -dx / mag
        elif target == "right":
            return dx / mag
        return 0.0

    def _is_index_up(self, lm):
        """Index extended and pointing predominantly upward (within ~60deg)."""
        if not self._is_finger_extended(lm, *self._finger_ids(5)):
            return False
        if not self._other_four_folded(lm, exclude_mcp=5):
            return False
        dx = lm.landmark[8].x - lm.landmark[5].x
        dy = lm.landmark[8].y - lm.landmark[5].y
        return self._dominant_component(dx, dy, "up") > DIRECTION_RATIO

    def _is_index_down(self, lm):
        """Index extended and pointing predominantly downward (within ~60deg)."""
        if not self._is_finger_extended(lm, *self._finger_ids(5)):
            return False
        if not self._other_four_folded(lm, exclude_mcp=5):
            return False
        dx = lm.landmark[8].x - lm.landmark[5].x
        dy = lm.landmark[8].y - lm.landmark[5].y
        return self._dominant_component(dx, dy, "down") > DIRECTION_RATIO

    def _is_thumb_right(self, lm):
        """Thumb extended and pointing predominantly rightward (within ~60deg)."""
        if not self._is_finger_extended(lm, self.IDX_THUMB_MCP, self.IDX_THUMB_IP, self.IDX_THUMB_TIP):
            return False
        if not self._other_four_folded(lm, exclude_mcp=2):
            return False
        dx = lm.landmark[4].x - lm.landmark[2].x
        dy = lm.landmark[4].y - lm.landmark[2].y
        return self._dominant_component(dx, dy, "right") > DIRECTION_RATIO

    def _is_thumb_left(self, lm):
        """Thumb extended and pointing predominantly leftward (within ~60deg)."""
        if not self._is_finger_extended(lm, self.IDX_THUMB_MCP, self.IDX_THUMB_IP, self.IDX_THUMB_TIP):
            return False
        if not self._other_four_folded(lm, exclude_mcp=2):
            return False
        dx = lm.landmark[4].x - lm.landmark[2].x
        dy = lm.landmark[4].y - lm.landmark[2].y
        return self._dominant_component(dx, dy, "left") > DIRECTION_RATIO

    @staticmethod
    def _finger_ids(mcp):
        """Return (mcp, pip, tip) for a finger given its MCP index."""
        return mcp, mcp + 1, mcp + 3

    def _is_thumb_up(self, lm):
        """Thumb extended and pointing predominantly up (within ~18deg),
        other four fingers folded. Uses a stricter ratio than left/right thumb
        gestures because a casually-resting thumb on a fist easily lands within
        ±60deg of vertical and would otherwise hijack 'Like'."""
        thumb_ext = self._is_finger_extended(lm, self.IDX_THUMB_MCP, self.IDX_THUMB_IP, self.IDX_THUMB_TIP)
        index_folded = self._is_finger_folded(lm, *self._finger_ids(5))
        middle_folded = self._is_finger_folded(lm, *self._finger_ids(9))
        ring_folded = self._is_finger_folded(lm, *self._finger_ids(13))
        pinky_folded = self._is_finger_folded(lm, *self._finger_ids(17))

        dx = lm.landmark[4].x - lm.landmark[2].x
        dy = lm.landmark[4].y - lm.landmark[2].y
        upward = self._dominant_component(dx, dy, "up") > THUMBS_UP_RATIO

        return thumb_ext and index_folded and middle_folded and ring_folded and pinky_folded and upward

    def _is_palm_open(self, lm):
        """All five fingers extended."""
        return (self._is_finger_extended(lm, self.IDX_THUMB_MCP, self.IDX_THUMB_IP, self.IDX_THUMB_TIP) and
                self._is_finger_extended(lm, *self._finger_ids(5)) and
                self._is_finger_extended(lm, *self._finger_ids(9)) and
                self._is_finger_extended(lm, *self._finger_ids(13)) and
                self._is_finger_extended(lm, *self._finger_ids(17)))

    def _is_v_sign(self, lm):
        """Index and middle fingers extended and spread apart; ring and pinky folded.
        Thumb position is ignored — it can rest naturally anywhere."""
        index_ext = self._is_finger_extended(lm, *self._finger_ids(5))
        middle_ext = self._is_finger_extended(lm, *self._finger_ids(9))
        ring_folded = self._is_finger_folded(lm, *self._finger_ids(13))
        pinky_folded = self._is_finger_folded(lm, *self._finger_ids(17))

        idx_tip = np.array([lm.landmark[8].x, lm.landmark[8].y])
        mid_tip = np.array([lm.landmark[12].x, lm.landmark[12].y])
        spread = np.linalg.norm(idx_tip - mid_tip)

        return index_ext and middle_ext and ring_folded and pinky_folded and spread > 0.06

    def _compute_hand_span(self, lm):
        """Return the longest side of the hand's normalized bounding box.
        Robust to gesture shape: a vertical 'index pointing down' has tall
        but narrow bbox, yet its longest side still reflects camera distance."""
        xs = [lm.landmark[i].x for i in range(21)]
        ys = [lm.landmark[i].y for i in range(21)]
        return max(max(xs) - min(xs), max(ys) - min(ys))

    def _clear_histories(self):
        self.pos_history_x.clear()
        self.pos_history_y.clear()

    def process_frame(self, frame):
        """Process a frame and return (gesture_name, is_confident)."""
        self.frame_shape = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = self.hands.process(rgb)
        rgb.flags.writeable = True

        if not results.multi_hand_landmarks:
            self._clear_histories()
            self.current_gesture = "None"
            self.current_landmarks = None
            self.hand_span_ratio = 0.0
            return "None", False

        lm = results.multi_hand_landmarks[0]
        self.current_landmarks = lm
        self.hand_span_ratio = self._compute_hand_span(lm)

        raw_x = lm.landmark[8].x
        raw_y = lm.landmark[8].y
        now = time.perf_counter()
        sx = self.filter_x(raw_x, now)
        sy = self.filter_y(raw_y, now)
        self.smoothed_tip = (sx, sy)
        self.pos_history_x.append(sx)
        self.pos_history_y.append(sy)

        gesture = "None"

        if self._is_palm_open(lm):
            gesture = "PalmOpen"
        elif self._is_v_sign(lm):
            gesture = "VSign"
        elif self._is_index_up(lm):
            gesture = "IndexUp"
        elif self._is_index_down(lm):
            gesture = "IndexDown"
        elif self._is_thumb_right(lm):
            gesture = "ThumbRight"
        elif self._is_thumb_left(lm):
            gesture = "ThumbLeft"
        elif self._is_thumb_up(lm):
            gesture = "ThumbsUp"

        self.current_gesture = gesture
        is_confident = self.hand_span_ratio >= MIN_HAND_SPAN_RATIO
        return gesture, is_confident

    def draw_landmarks(self, frame):
        if self.current_landmarks:
            self.mp_draw.draw_landmarks(
                frame,
                self.current_landmarks,
                self.mp_hands.HAND_CONNECTIONS,
                self.mp_styles.get_default_hand_landmarks_style(),
                self.mp_styles.get_default_hand_connections_style(),
            )


# ============================================================
# Action Mapper
# ============================================================

class ActionMapper:
    """Maps gestures to keyboard actions and mouse clicks."""

    @staticmethod
    def _get_douyin_window():
        """Get the Douyin browser window object."""
        for title in DOUYIN_WINDOW_KEYWORDS:
            windows = gw.getWindowsWithTitle(title)
            if windows:
                return windows[0]
        return None

    @staticmethod
    def _get_douyin_window_rect():
        win = ActionMapper._get_douyin_window()
        if win is None:
            return None
        return (win.left, win.top, win.width, win.height)

    @staticmethod
    def _focus_douyin():
        """Bring the Douyin window to the foreground so keystrokes reach it.
        Returns True if the window is verified as active afterwards, else False."""
        win = ActionMapper._get_douyin_window()
        if win is None:
            print("  [FOCUS] Douyin window NOT FOUND")
            return False
        # Strategy 1: direct activate
        try:
            if win.isMinimized:
                win.restore()
                time.sleep(0.05)
            win.activate()
        except Exception as e:
            # Strategy 2: minimize/restore trick to bypass Win10/11 focus-stealing prevention
            try:
                win.minimize()
                time.sleep(0.03)
                win.restore()
            except Exception as e2:
                print(f"  [FOCUS] activate FAIL: {e} / restore FAIL: {e2}")
                return False
        time.sleep(0.05)
        # Verify
        try:
            active = gw.getActiveWindow()
            active_title = active.title if active else ""
            ok = any(kw.lower() in active_title.lower() for kw in DOUYIN_WINDOW_KEYWORDS)
            if not ok:
                print(f"  [FOCUS] still NOT douyin, active='{active_title}'")
            return ok
        except Exception:
            return False

    @staticmethod
    def _click_at(x_ratio, y_ratio):
        """Click at a position relative to the Douyin window."""
        rect = ActionMapper._get_douyin_window_rect()
        if rect is None:
            print("[WARN] Douyin window not found, cannot click")
            return False
        left, top, width, height = rect
        x = left + int(width * x_ratio)
        y = top + int(height * y_ratio)
        ActionMapper._focus_douyin()
        pyautogui.click(x, y)
        return True

    # Keys that pydirectinput handles unreliably on Windows due to its
    # KEYEVENTF_EXTENDEDKEY flag bug (scancode lacks 0xE0 prefix). Route these
    # back to pyautogui, which sends extended keys correctly. Letter keys and
    # Space stay on pydirectinput because they need the isTrusted bypass.
    _PYAUTOGUI_KEYS = {"up", "down", "left", "right", "home", "end",
                       "pageup", "pagedown", "insert", "delete"}

    @staticmethod
    def _press(key):
        """Hybrid key sender:
          - Letter / Space keys via pydirectinput (bypasses Chromium isTrusted filter
            which rejects pyautogui for Z/C/X/G/Space on Douyin's React listeners).
          - Arrow / extended keys via pyautogui (pydirectinput has a known
            extended-key bug: scancodes lack the 0xE0 prefix, so browsers
            receive a wrong keyCode and ignore the press).
        Empirically verified on Douyin web: 5/7 gestures work via pydirectinput,
        IndexUp/IndexDown (arrow keys) only work via pyautogui."""
        focused = ActionMapper._focus_douyin()
        if key in ActionMapper._PYAUTOGUI_KEYS:
            pyautogui.press(key)
            backend = "pyautogui"
        else:
            pydirectinput.press(key)
            backend = "pydirectinput"
        time.sleep(0.10)
        print(f"  [PRESS] key='{key}' backend={backend} focused={focused}")

    @staticmethod
    def execute(gesture):
        """Execute the action for a gesture. Returns action description.
        Every action first focuses the Douyin window to ensure keystrokes
        reach the browser, since OpenCV's imshow/waitKey can steal focus."""
        if gesture == "IndexUp":
            ActionMapper._press("down")
            return "Next Video (↓)"

        elif gesture == "IndexDown":
            ActionMapper._press("up")
            return "Prev Video (↑)"

        elif gesture == "ThumbLeft":
            ActionMapper._press("x")
            return "Open Comment (X)"

        elif gesture == "ThumbRight":
            ActionMapper._press("g")
            return "Follow (G)"

        elif gesture == "ThumbsUp":
            ActionMapper._press("z")
            return "Like (Z)"

        elif gesture == "VSign":
            ActionMapper._press("c")
            return "Collect (C)"

        elif gesture == "PalmOpen":
            ActionMapper._press("space")
            return "Play/Pause"

        return None


# ============================================================
# Guard
# ============================================================

class Guard:
    """Safety guard: window focus, cooldown, confidence."""

    def __init__(self):
        self.last_action_time = 0.0
        self.cooldown = ACTION_COOLDOWN

    def is_douyin_focused(self):
        """Check if active window title contains Douyin keywords."""
        try:
            win = gw.getActiveWindow()
            if win is None:
                return False
            title = win.title
            return any(kw.lower() in title.lower() for kw in DOUYIN_WINDOW_KEYWORDS)
        except Exception:
            return False

    def is_in_cooldown(self):
        """Check if we're still in the cooldown period."""
        return (time.perf_counter() - self.last_action_time) < self.cooldown

    def record_action(self):
        """Record that an action was just executed."""
        self.last_action_time = time.perf_counter()

    def is_douyin_present(self):
        """Looser check: Douyin browser window EXISTS (even if not currently active).
        Used by Guard so the user can keep OpenCV HUD in foreground while doing
        gestures; ActionMapper._press() will activate Douyin just-in-time."""
        try:
            for kw in DOUYIN_WINDOW_KEYWORDS:
                if gw.getWindowsWithTitle(kw):
                    return True
            return False
        except Exception:
            return False

    def can_act(self, is_confident):
        """Check all guard conditions. Returns (can_act, reason)."""
        if not self.is_douyin_present():
            return False, "No Douyin window"
        if self.is_in_cooldown():
            return False, "Cooldown"
        if not is_confident:
            return False, "Low conf"
        return True, "OK"


# ============================================================
# HUD Renderer
# ============================================================

class HUDRenderer:
    """Renders status overlay on OpenCV frame."""

    @staticmethod
    def draw(frame, gesture, action, focus, cooldown, hand_span):
        overlay = frame.copy()
        panel_w, panel_h = 380, 155
        cv2.rectangle(overlay, (10, 10), (10 + panel_w, 10 + panel_h), (30, 30, 30), -1)
        frame = cv2.addWeighted(overlay, 0.5, frame, 0.5, 0)

        y0 = 40
        dy = 24

        def row(label, value, color=HUD_COLOR_INFO):
            nonlocal y0
            cv2.putText(frame, f"{label}: {value}", (20, y0), FONT, 0.6, color, 1, cv2.LINE_AA)
            y0 += dy

        row("Gesture", gesture, HUD_COLOR_ACTIVE)
        row("Action", action or "—")
        focus_color = HUD_COLOR_ACTIVE if focus else HUD_COLOR_WARN
        row("Focus", "YES" if focus else "NO", focus_color)
        row("HandSpan", f"{hand_span*100:.1f}%")
        cd_str = f"{max(0, ACTION_COOLDOWN - cooldown):.1f}s" if cooldown > 0 else "Ready"
        row("Cooldown", cd_str)

        return frame


# ============================================================
# Startup Verification
# ============================================================

def startup_check():
    """Verify camera and environment integrity before main loop."""
    print("[PRO-STARK] Running startup verification...")

    # Check camera
    cap = cv2.VideoCapture(CAMERA_ID)
    if not cap.isOpened():
        print(f"[FAIL] Cannot open camera {CAMERA_ID}")
        print("       Try changing CAMERA_ID in the config section.")
        return False

    ret, frame = cap.read()
    if not ret or frame is None:
        print("[FAIL] Camera opened but could not read a frame.")
        cap.release()
        return False

    cap.release()
    print(f"[ OK ] Camera {CAMERA_ID} — {frame.shape[1]}x{frame.shape[0]}")

    # Check MediaPipe
    try:
        test_hands = mp.solutions.hands.Hands(
            static_image_mode=True, max_num_hands=1, model_complexity=0
        )
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        test_hands.process(rgb)
        test_hands.close()
        print("[ OK ] MediaPipe Hands — initialized")
    except Exception as e:
        print(f"[FAIL] MediaPipe initialization error: {e}")
        return False

    # Check pyautogui
    try:
        screen_w, screen_h = pyautogui.size()
        print(f"[ OK ] PyAutoGUI — screen {screen_w}x{screen_h}")
    except Exception as e:
        print(f"[FAIL] PyAutoGUI error: {e}")
        return False

    print("[PRO-STARK] All checks passed. Starting control loop.\n")
    return True


# ============================================================
# Main Loop
# ============================================================

def main():
    print("=" * 60)
    print("  PRO-STARK: Douyin Visual Interaction Control System")
    print("=" * 60)

    if not startup_check():
        print("[EXIT] Startup verification failed. Check your environment.")
        sys.exit(1)

    cap = cv2.VideoCapture(CAMERA_ID)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)

    recognizer = GestureRecognizer()
    guard = Guard()

    print("Controls:")
    print("  Palm Open                  → Space  (Play/Pause)")
    print("  V Sign (index+middle)      → C      (Collect)")
    print("  Index Pointing Up          → ↓      (Next Video)")
    print("  Index Pointing Down        → ↑      (Prev Video)")
    print("  Thumbs Up                  → Z      (Like)")
    print("  Thumb Pointing Right       → G      (Follow)")
    print("  Thumb Pointing Left        → X      (Comment Toggle)")
    print("  Press 'q' → Quit")
    print()
    print("[!] 运行提示：字母键 (Z/C/X/G/Space) 走 pydirectinput，方向键 (↑/↓) 走 pyautogui。")
    print("    抖音页面不需要手动 click。7 个手势都应该直接生效。")
    print()

    frame_times = deque(maxlen=30)

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[WARN] Frame read failed, retrying...")
                continue

            frame = cv2.flip(frame, 1)
            gesture, is_confident = recognizer.process_frame(frame)
            hand_span = recognizer.hand_span_ratio

            action_desc = None
            elapsed = time.perf_counter() - guard.last_action_time
            focus = guard.is_douyin_focused()

            if gesture != "None":
                can_act, reason = guard.can_act(is_confident)
                if can_act:
                    action_desc = ActionMapper.execute(gesture)
                    if action_desc:
                        guard.record_action()
                        print(f"[ACTION] {gesture} → {action_desc}")

            recognizer.draw_landmarks(frame)
            frame = HUDRenderer.draw(
                frame, gesture, action_desc, focus,
                elapsed if elapsed < ACTION_COOLDOWN else 0,
                hand_span,
            )

            frame_times.append(time.perf_counter())
            if len(frame_times) >= 2:
                fps = len(frame_times) / (frame_times[-1] - frame_times[0])
                cv2.putText(frame, f"FPS: {fps:.0f}", (frame.shape[1] - 120, 30),
                            FONT, 0.6, (200, 200, 200), 1, cv2.LINE_AA)

            cv2.imshow("PRO-STARK | Douyin Control", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                print("[EXIT] User quit.")
                break

    except KeyboardInterrupt:
        print("[EXIT] Interrupted.")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        recognizer.hands.close()
        print("[PRO-STARK] Shutdown complete.")


if __name__ == "__main__":
    main()
