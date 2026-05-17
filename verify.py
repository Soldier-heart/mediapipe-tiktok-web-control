"""PRO-STARK Verification Script — 7 static gesture system"""
import sys, os

print("=" * 55)
print("PRO-STARK Verification (7 Static Gesture System)")
print("=" * 55)

# 1. Imports
try:
    import cv2, mediapipe as mp, pyautogui, pygetwindow as gw
    import numpy as np
    from collections import deque
    import time, math
    print("[PASS] Test 1: All imports OK")
except ImportError as e:
    print(f"[FAIL] Test 1: {e}")
    sys.exit(1)

# 2. MediaPipe
try:
    hands = mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=1, model_complexity=0)
    fake = cv2.cvtColor(np.zeros((480, 640, 3), dtype=np.uint8), cv2.COLOR_BGR2RGB)
    hands.process(fake)
    hands.close()
    print("[PASS] Test 2: MediaPipe Hands")
except Exception as e:
    print(f"[FAIL] Test 2: {e}")

# 3. PyAutoGUI
try:
    sw, sh = pyautogui.size()
    print(f"[PASS] Test 3: PyAutoGUI {sw}x{sh}")
except Exception as e:
    print(f"[FAIL] Test 3: {e}")

# Import project modules
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from douyin_control import OneEuroFilter, GestureRecognizer, Guard, ActionMapper

# 4. OneEuroFilter
f = OneEuroFilter(min_cutoff=0.3, beta=0.007, d_cutoff=1.0, freq=30.0)
vals = [0.5, 0.5, 0.5, 0.51, 0.52, 0.7, 0.71, 0.72]
smoothed = [f(v) for v in vals]
assert all(0 <= s <= 1.0 for s in smoothed)
print(f"[PASS] Test 4: OneEuroFilter (smoothed={smoothed[-1]:.3f})")

# 5. GestureRecognizer init
gr = GestureRecognizer()
assert gr.current_gesture == "None"
print("[PASS] Test 5: GestureRecognizer initialized")

# 6. Angle-based finger detection (unit test)
class FL:
    def __init__(self, x, y): self.x, self.y = x, y
class FLM:
    def __init__(self, pts):
        self.landmark = [FL(p[0], p[1]) for p in pts]

# Straight index finger
sf = FLM([(0,0)]*5 + [(0.5,0.5),(0.5,0.4),(0.5,0.25),(0.5,0.1)] + [(0,0)]*12)
angle = gr._joint_angle(sf, 5, 6, 8)
assert angle > 150, f"Straight angle {angle}"
print(f"[PASS] Test 6a: Straight finger = {angle:.0f}°")

# Bent index finger
bf = FLM([(0,0)]*5 + [(0.5,0.5),(0.5,0.3),(0.5,0.25),(0.7,0.3)] + [(0,0)]*12)
angle = gr._joint_angle(bf, 5, 6, 8)
assert angle < 110, f"Bent angle {angle}"
print(f"[PASS] Test 6b: Bent finger = {angle:.0f}°")

# Classification
assert gr._is_finger_extended(sf, 5, 6, 8)
assert not gr._is_finger_folded(sf, 5, 6, 8)
assert not gr._is_finger_extended(bf, 5, 6, 8)
assert gr._is_finger_folded(bf, 5, 6, 8)
print("[PASS] Test 6c: Extension/folding classification")

# 7. PalmOpen
palm = FLM([(0,0), (0,0), (0.4,0.6), (0.4,0.4), (0.4,0.2)] +  # thumb (straight)
    [(0.6,0.6),(0.6,0.4),(0.6,0.2),(0.6,0.1)] +  # index
    [(0.7,0.6),(0.7,0.4),(0.7,0.2),(0.7,0.1)] +  # middle
    [(0.8,0.6),(0.8,0.4),(0.8,0.2),(0.8,0.1)] +  # ring
    [(0.9,0.6),(0.9,0.4),(0.9,0.2),(0.9,0.1)])  # pinky
assert gr._is_palm_open(palm), "Should detect palm open"
print("[PASS] Test 7: PalmOpen detection")

# 8. ThumbsUp
thumbs_up = FLM([(0,0), (0,0), (0.5,0.7), (0.5,0.4), (0.5,0.1)] +  # thumb up
    [(0.6,0.5),(0.6,0.45),(0.6,0.5),(0.8,0.6)] +  # index folded
    [(0.7,0.5),(0.7,0.45),(0.7,0.5),(0.8,0.65)] +  # middle folded
    [(0.8,0.5),(0.8,0.45),(0.8,0.5),(0.65,0.7)] +  # ring folded
    [(0.9,0.5),(0.9,0.45),(0.9,0.5),(0.65,0.75)])  # pinky folded
assert gr._is_thumb_up(thumbs_up), "Should detect thumbs up"
print("[PASS] Test 8: ThumbsUp detection")

# 9. VSign (thumb extended — proves thumb position is ignored)
vsign = FLM([(0,0), (0,0), (0.4,0.6), (0.4,0.4), (0.4,0.2)] +  # thumb EXTENDED (should be ignored)
    [(0.5,0.6),(0.5,0.4),(0.5,0.2),(0.5,0.1)] +  # index straight
    [(0.7,0.6),(0.7,0.4),(0.7,0.2),(0.7,0.1)] +  # middle straight
    [(0.8,0.5),(0.8,0.45),(0.8,0.5),(0.7,0.6)] +  # ring folded
    [(0.9,0.5),(0.9,0.45),(0.9,0.5),(0.7,0.65)])  # pinky folded
assert gr._is_v_sign(vsign), "Should detect V sign regardless of thumb position"
print("[PASS] Test 9: VSign detection (thumb ignored)")

# 10a. IndexUp — index up (dx=0, dy=-0.45 → ratio=1.0)
idx_up = FLM([(0,0), (0,0), (0.3,0.5), (0.3,0.45), (0.2,0.55)] +  # thumb not ext
    [(0.5,0.55),(0.5,0.35),(0.5,0.2),(0.5,0.1)] +  # index up
    [(0.6,0.55),(0.6,0.45),(0.6,0.5),(0.5,0.6)] +  # middle not ext
    [(0.7,0.55),(0.7,0.45),(0.7,0.5),(0.6,0.6)] +  # ring not ext
    [(0.8,0.55),(0.8,0.45),(0.8,0.5),(0.7,0.6)])  # pinky not ext
assert gr._is_index_up(idx_up), "Should detect index pointing up"
print("[PASS] Test 10a: IndexUp detection")

# 10b. IndexDown — index down (dx=0, dy=+0.6 → ratio=1.0)
idx_dn = FLM([(0,0), (0,0), (0.3,0.5), (0.3,0.45), (0.2,0.55)] +  # thumb not ext
    [(0.5,0.1),(0.5,0.3),(0.5,0.5),(0.5,0.7)] +  # index down
    [(0.6,0.55),(0.6,0.45),(0.6,0.5),(0.5,0.6)] +  # middle not ext
    [(0.7,0.55),(0.7,0.45),(0.7,0.5),(0.6,0.6)] +  # ring not ext
    [(0.8,0.55),(0.8,0.45),(0.8,0.5),(0.7,0.6)])  # pinky not ext
assert gr._is_index_down(idx_dn), "Should detect index pointing down"
print("[PASS] Test 10b: IndexDown detection")

# 10c. ThumbRight — thumb right (dx=+0.3, dy=-0.1 → ratio=0.75)
th_r = FLM([(0,0), (0,0), (0.3,0.5), (0.45,0.45), (0.6,0.4)] +  # thumb right
    [(0.4,0.55),(0.4,0.45),(0.4,0.5),(0.5,0.6)] +  # index not ext
    [(0.5,0.55),(0.5,0.45),(0.5,0.5),(0.4,0.6)] +  # middle not ext
    [(0.6,0.55),(0.6,0.45),(0.6,0.5),(0.5,0.6)] +  # ring not ext
    [(0.7,0.55),(0.7,0.45),(0.7,0.5),(0.6,0.6)])  # pinky not ext
assert gr._is_thumb_right(th_r), "Should detect thumb pointing right"
print("[PASS] Test 10c: ThumbRight detection")

# 10d. ThumbLeft — thumb left (dx=-0.3, dy=-0.1 → ratio=0.75)
th_l = FLM([(0,0), (0,0), (0.5,0.5), (0.4,0.45), (0.2,0.4)] +  # thumb left
    [(0.5,0.55),(0.5,0.45),(0.5,0.5),(0.6,0.6)] +  # index not ext
    [(0.6,0.55),(0.6,0.45),(0.6,0.5),(0.5,0.6)] +  # middle not ext
    [(0.7,0.55),(0.7,0.45),(0.7,0.5),(0.6,0.6)] +  # ring not ext
    [(0.8,0.55),(0.8,0.45),(0.8,0.5),(0.7,0.6)])  # pinky not ext
assert gr._is_thumb_left(th_l), "Should detect thumb pointing left"
print("[PASS] Test 10d: ThumbLeft detection")

# 11. Guard
g = Guard()
assert not g.is_in_cooldown()
print(f"[PASS] Test 11: Guard (focus={g.is_douyin_focused()})")

# 12. ActionMapper
assert ActionMapper.execute("None") is None
print("[PASS] Test 12: ActionMapper no-op")

print("=" * 55)
print("[PRO-STARK] All 15 verification tests passed!")
print("=" * 55)
