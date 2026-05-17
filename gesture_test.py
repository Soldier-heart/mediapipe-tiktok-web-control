"""
PRO-STARK Gesture Detection Test Tool
Camera-based gesture recognition only — no actions executed.
Use this to verify gesture recognition accuracy before enabling full control.
"""

import cv2
import time
from collections import deque


# ============================================================
# Constants (mirrored from douyin_control.py to keep it independent)
# ============================================================
CAMERA_ID = 0
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
FONT = cv2.FONT_HERSHEY_SIMPLEX

# Color map for gesture display
GESTURE_COLORS = {
    "None":       (128, 128, 128),
    "PalmOpen":   (255, 128, 0),
    "VSign":      (0, 200, 255),
    "IndexUp":    (0, 255, 255),
    "IndexDown":  (0, 255, 255),
    "ThumbsUp":   (0, 255, 0),
    "ThumbRight": (255, 0, 255),
    "ThumbLeft":  (255, 0, 255),
}

GESTURE_LABELS = {
    "None":       "No Hand",
    "PalmOpen":   "Palm Open -> Play/Pause (Space)",
    "VSign":      "V Sign -> Collect (C)",
    "IndexUp":    "Index Up -> Next Video (Down)",
    "IndexDown":  "Index Down -> Prev Video (Up)",
    "ThumbsUp":   "Thumbs Up -> Like (Z)",
    "ThumbRight": "Thumb Right -> Follow (G)",
    "ThumbLeft":  "Thumb Left -> Comment Toggle (X)",
}


def main():
    from douyin_control import GestureRecognizer

    print("=" * 60)
    print("  PRO-STARK Gesture Detection Test (detection only)")
    print("=" * 60)
    print("  Gesture map:")
    for g in ["PalmOpen", "VSign", "IndexUp", "IndexDown",
              "ThumbsUp", "ThumbRight", "ThumbLeft"]:
        print(f"    {g:12s} -> {GESTURE_LABELS.get(g, '?')}")
    print()
    print("  Press Q to quit")
    print()

    cap = cv2.VideoCapture(CAMERA_ID)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)

    recognizer = GestureRecognizer()
    frame_times = deque(maxlen=30)

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Frame read failed, retrying...")
            continue

        frame = cv2.flip(frame, 1)
        gesture, is_confident = recognizer.process_frame(frame)
        hand_span = recognizer.hand_span_ratio

        # Draw landmarks
        recognizer.draw_landmarks(frame)

        # ── Left panel: gesture info ──
        overlay = frame.copy()
        panel_w, panel_h = 420, 200
        cv2.rectangle(overlay, (10, 10), (10 + panel_w, 10 + panel_h), (20, 20, 20), -1)
        frame = cv2.addWeighted(overlay, 0.70, frame, 0.30, 0)

        y = 42
        color = GESTURE_COLORS.get(gesture, (255, 255, 255))
        cv2.putText(frame, f"Gesture: {gesture}", (22, y),
                    FONT, 0.7, color, 2, cv2.LINE_AA)
        y += 32

        label = GESTURE_LABELS.get(gesture, "Unknown")
        cv2.putText(frame, f"  -> {label}", (22, y),
                    FONT, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        y += 32

        conf_color = (0, 255, 0) if is_confident else (0, 0, 255)
        cv2.putText(frame, f"Confident: {'YES' if is_confident else 'NO'}",
                    (22, y), FONT, 0.6, conf_color, 1, cv2.LINE_AA)
        y += 28
        cv2.putText(frame, f"HandSpan: {hand_span*100:.1f}%",
                    (22, y), FONT, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

        # ── Right panel: all gesture status ──
        rh = 28
        rx = frame.shape[1] - 370
        ry = 10
        cv2.rectangle(overlay, (rx, ry),
                      (frame.shape[1] - 10, ry + 7 * rh + 12), (20, 20, 20), -1)
        frame = cv2.addWeighted(overlay, 0.70, frame, 0.30, 0)

        all_gestures = ["PalmOpen", "VSign", "IndexUp", "IndexDown",
                        "ThumbsUp", "ThumbRight", "ThumbLeft"]
        for i, g in enumerate(all_gestures):
            active = (g == gesture)
            prefix = ">>" if active else "  "
            gcolor = GESTURE_COLORS[g] if active else (200, 200, 200)
            cv2.putText(frame, f"{prefix} {GESTURE_LABELS[g]}",
                        (rx + 10, ry + 20 + i * rh),
                        FONT, 0.5, gcolor, 1 + int(active), cv2.LINE_AA)

        # ── Debug: finger states & direction values ──
        if recognizer.current_landmarks is not None:
            lm = recognizer.current_landmarks
            dbg_y = frame.shape[0] - 155
            cv2.rectangle(overlay, (10, dbg_y), (430, frame.shape[0] - 10),
                          (20, 20, 20), -1)
            frame = cv2.addWeighted(overlay, 0.70, frame, 0.30, 0)

            FINGER_NAMES = ["Thumb", "Index", "Middle", "Ring", "Pinky"]
            # (mcp, pip/ip, tip) for each finger — thumb uses (2,3,4), others (mcp, mcp+1, mcp+3)
            FINGER_JOINTS = [(2, 3, 4), (5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20)]

            for i, (name, (mcp, pip, tip)) in enumerate(zip(FINGER_NAMES, FINGER_JOINTS)):
                angle = recognizer._joint_angle(lm, mcp, pip, tip)
                if angle > 150:
                    state, sc = "EXT", (0, 255, 0)
                elif angle < 110:
                    state, sc = "FLD", (255, 100, 100)
                else:
                    state, sc = "MID", (255, 200, 100)

                col = i % 3
                row = i // 3
                tx = 22 + col * 140
                ty = dbg_y + 22 + row * 36

                cv2.putText(frame, f"{name}:", (tx, ty),
                            FONT, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
                cv2.putText(frame, f"{state} {angle:.0f}d",
                            (tx + 50, ty), FONT, 0.45, sc, 1, cv2.LINE_AA)

            # Direction values with ratios
            tip = lm.landmark[8]  # index tip
            mcp = lm.landmark[5]  # index MCP
            idx_dx = tip.x - mcp.x
            idx_dy = tip.y - mcp.y
            idx_mag = (idx_dx*idx_dx + idx_dy*idx_dy) ** 0.5
            if idx_mag > 0.001:
                idx_up_r = -idx_dy / idx_mag
                idx_dn_r = idx_dy / idx_mag
            else:
                idx_up_r = idx_dn_r = 0.0

            tip_t = lm.landmark[4]  # thumb tip
            mcp_t = lm.landmark[2]  # thumb MCP
            th_dx = tip_t.x - mcp_t.x
            th_dy = tip_t.y - mcp_t.y
            th_mag = (th_dx*th_dx + th_dy*th_dy) ** 0.5
            if th_mag > 0.001:
                th_lt_r = -th_dx / th_mag
                th_rt_r = th_dx / th_mag
            else:
                th_lt_r = th_rt_r = 0.0

            dir_y = dbg_y + 22 + 2 * 36 + 6
            color_ok = (0, 255, 0)
            color_lo = (255, 100, 100)
            cv2.putText(frame, f"Idx: dx={idx_dx:+.3f} dy={idx_dy:+.3f}",
                        (22, dir_y), FONT, 0.45, (255, 255, 200), 1, cv2.LINE_AA)
            cv2.putText(frame, f"     upR={idx_up_r:.2f}",
                        (180, dir_y), FONT, 0.45,
                        color_ok if idx_up_r > 0.5 else color_lo, 1, cv2.LINE_AA)
            cv2.putText(frame, f" dnR={idx_dn_r:.2f}",
                        (290, dir_y), FONT, 0.45,
                        color_ok if idx_dn_r > 0.5 else color_lo, 1, cv2.LINE_AA)
            cv2.putText(frame, f"Th:  dx={th_dx:+.3f} dy={th_dy:+.3f}",
                        (22, dir_y + 22), FONT, 0.45, (255, 255, 200), 1, cv2.LINE_AA)
            cv2.putText(frame, f"     ltR={th_lt_r:.2f}",
                        (180, dir_y + 22), FONT, 0.45,
                        color_ok if th_lt_r > 0.5 else color_lo, 1, cv2.LINE_AA)
            cv2.putText(frame, f" rtR={th_rt_r:.2f}",
                        (290, dir_y + 22), FONT, 0.45,
                        color_ok if th_rt_r > 0.5 else color_lo, 1, cv2.LINE_AA)
            cv2.putText(frame, f"(need ratio > 0.5, upR/dnR/ltR/rtR)",
                        (22, dir_y + 44), FONT, 0.4, (160, 160, 160), 1, cv2.LINE_AA)

        # ── FPS ──
        frame_times.append(time.perf_counter())
        if len(frame_times) >= 2:
            fps = len(frame_times) / (frame_times[-1] - frame_times[0])
            cv2.putText(frame, f"FPS: {fps:.0f}", (frame.shape[1] - 100, 30),
                        FONT, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

        cv2.imshow("PRO-STARK | Gesture Test (detection only)", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("[EXIT] User quit.")
            break

    cap.release()
    cv2.destroyAllWindows()
    recognizer.hands.close()


if __name__ == "__main__":
    main()
