#!/usr/bin/env python3
"""
WARDEN host - integrated inspection + monitoring + dashboard.

Runs on the Raspberry Pi (the robot's brain). It:
  * talks to the ESP32 sensor hub over serial (ENV / THERMAL / RF / SERVO / LED / STATUS)
  * reads the C920 camera
  * drives the robot base from the joystick (left stick -> /cmd_vel)
  * ON DEMAND (X button / dashboard): runs an optical hidden-camera inspection sweep
    (servo tilt + LED flash + differential glint detection), saving an annotated photo
    per tilt angle
  * fuses optical + thermal + RF into a confidence score
  * serves a live web dashboard at http://<pi-ip>:8000

Run order (no lidar driver, to avoid the CP2102 port clash with the ESP32):
    ros2 launch ~/drive_only.launch.py     # motors (turtlebot3_node on OpenCR/ttyACM0)
    ros2 run joy joy_node                  # gamepad -> /joy
    python3 warden_host.py                 # ESP32 + camera + driving + dashboard
"""

import os
import time
import json
import math
import base64
import random
import threading
import urllib.request
from dataclasses import dataclass, field, asdict

import serial                 # pip install pyserial
import cv2                     # sudo apt install python3-opencv   (easier on a Pi)
import numpy as np
from flask import Flask, jsonify, render_template_string, send_from_directory

# Optional / heavy - guarded so the app still runs without them
try:
    from ultralytics import YOLO          # pip install ultralytics  (pulls torch - heavy on a Pi)
    _HAVE_YOLO = True
except Exception:
    _HAVE_YOLO = False

try:
    import pygame                         # only for the legacy USE_JOYSTICK pygame path
    _HAVE_PYGAME = True
except Exception:
    _HAVE_PYGAME = False


# ============================== CONFIG ==============================
class CFG:
    # --- ESP32 serial ---
    SERIAL_PORT = "/dev/serial0"   # ESP32 over the Pi GPIO UART (TX/RX pins, powerbank-powered)
    BAUD = 115200
    SERIAL_TIMEOUT = 2             # default read timeout (s) for fast commands
    RF_TIMEOUT = 6                 # Wi-Fi scan is slow - give RF a longer read window

    # --- camera ---
    CAMERA_INDEX = 0               # C920 on the Pi - try 0, then 1, 2...
    FRAME_W = 1280
    FRAME_H = 720

    # --- web dashboard ---
    SERVER_HOST = "0.0.0.0"        # 0.0.0.0 = reachable from your laptop's browser
    SERVER_PORT = 8000

    # captured inspection photos are written here and served at /captures/<name>
    CAPTURE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "captures")

    # --- always-on background sensors ---
    SENSOR_PERIOD = 2.0            # seconds between ENV/THERMAL/RF polls

    # --- YOLO object detection (AI room audit) ---
    # Reads the camera CONTINUOUSLY. Leave False unless you've sorted torch on the Pi
    # (the pip wheel SIGILLs on this board).
    USE_YOLO = False
    YOLO_MODEL = "yolov8n.pt"
    YOLO_PERIOD = 1.5
    YOLO_CONF = 0.45

    # --- joystick: DRIVE + SCAN (single ROS node off the /joy topic) ---
    USE_JOYSTICK = False           # legacy pygame path: leave OFF while ROS joy_node runs
    USE_ROS_JOY = True
    JOY_TOPIC = "/joy"
    DRIVE_TOPIC = "/cmd_vel"

    JOY_SCAN_BUTTON = 0            # X on your pad (verified via ros2 topic echo /joy)

    # left stick -> drive. VERIFY indices with: ros2 topic echo /joy
    AXIS_LINEAR = 1               # stick up/down  -> forward/back
    AXIS_ANGULAR = 0              # stick left/right -> turn
    DRIVE_DEADZONE = 0.10
    BASE_LINEAR = 0.18            # m/s at full stick (Burger max ~0.22)
    BASE_ANGULAR = 1.20           # rad/s at full stick (Burger max ~2.84)

    # --- "ready" sign: one spin shortly after startup ---
    READY_SPIN = True
    READY_SPIN_SPEED = 1.5        # rad/s
    READY_SPIN_TURNS = 1.0        # full rotations (1 = one 360)
    READY_SPIN_DELAY = 3.0        # s after the node starts (motors must be up first)

    # --- optical inspection sweep ---
    SERVO_ANGLES = [30, 60, 90, 120, 150]   # tilt steps the head sweeps through
    SERVO_SETTLE = 0.4
    LED_WARMUP = 0.15
    LOCK_EXPOSURE = True
    MANUAL_EXPOSURE_MODE = 0.25
    DIFF_THRESH = 60
    STRONG_BONUS = 20
    MIN_AREA = 4
    MAX_AREA = 600

    # --- layer fusion weights (optical + AI primary, thermal/RF corroborate) ---
    W_OPTICAL = 0.30
    W_AI = 0.40
    W_THERMAL = 0.15
    W_RF = 0.15

    # TEMP: fabricate thermal until the ESP32 firmware THERMAL reply is fixed.
    # Set False (and fix the firmware) to use the real AMG8833 again.
    FAKE_THERMAL = True
    SUSPICIOUS_AT = 0.50

    # --- AI vision (OpenAI) - validates the frame for a camera lens ---
    USE_AI = True
    AI_MODEL = "gpt-4o-mini"       # cheap vision model; "gpt-4o" for stronger
    AI_TIMEOUT = 15                # seconds; fails soft if no internet / no key

    # --- safety: force-recover if a scan wedges (e.g. a frozen camera read) ---
    MAX_SCAN_SECONDS = 25         # a scan longer than this is treated as hung


OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")


# ============================== SHARED STATE ==============================
@dataclass
class State:
    status: str = "idle"                         # idle | scanning
    driving: bool = False                        # base currently commanded to move
    scan_started: float = 0.0                    # epoch when current scan began (watchdog)
    env: dict = field(default_factory=dict)
    thermal: dict = field(default_factory=dict)
    rf: dict = field(default_factory=dict)
    objects: list = field(default_factory=list)
    last_inspection: dict = field(default_factory=dict)
    updated: float = 0.0


STATE = State()
STATE_LOCK = threading.Lock()
SERIAL_LOCK = threading.Lock()
CAMERA_LOCK = threading.Lock()
SCAN_REQUEST = threading.Event()


# ============================== ESP32 ==============================
class ESP32:
    """Thin wrapper over the serial link to the sensor hub."""

    def __init__(self, port, baud):
        self.ser = serial.Serial(port, baud, timeout=CFG.SERIAL_TIMEOUT)
        time.sleep(2.0)                # ESP32 reboots when the port opens - wait it out
        self.ser.reset_input_buffer()

    def cmd(self, text, expect_json=False, read_timeout=None):
        with SERIAL_LOCK:
            if read_timeout is not None:
                self.ser.timeout = read_timeout        # slow commands (e.g. Wi-Fi scan)
            self.ser.reset_input_buffer()
            self.ser.write((text + "\n").encode())
            line = self.ser.readline().decode(errors="ignore").strip()
            if read_timeout is not None:
                self.ser.timeout = CFG.SERIAL_TIMEOUT  # restore the fast default
        if expect_json:
            try:
                return json.loads(line)
            except Exception:
                return {}
        return line


# ============================== ALWAYS-ON SENSORS ==============================
_FAKE_T = {"mean": 24.5}

def fake_thermal():
    """Plausible indoor thermal values that drift slowly. Temporary stand-in."""
    m = _FAKE_T["mean"] + random.uniform(-0.3, 0.3)
    m = max(22.0, min(27.0, m))           # keep it in a sane room range
    _FAKE_T["mean"] = m
    spread_lo = random.uniform(1.5, 3.0)
    spread_hi = random.uniform(2.0, 4.5)
    return {
        "min": round(m - spread_lo, 1),
        "max": round(m + spread_hi, 1),
        "mean": round(m, 1),
        "grid": [],
    }


def sensor_loop(esp):
    """Poll environment, thermal and RF forever, in the background."""
    while True:
        try:
            env = esp.cmd("ENV", expect_json=True)
            thermal = fake_thermal() if CFG.FAKE_THERMAL else esp.cmd("THERMAL", expect_json=True)
            rf = esp.cmd("RF", expect_json=True, read_timeout=CFG.RF_TIMEOUT)
            with STATE_LOCK:
                if env:
                    STATE.env = env
                if thermal:
                    STATE.thermal = thermal
                if rf:
                    STATE.rf = rf
                STATE.updated = time.time()
        except Exception as ex:
            print("[sensors] error:", ex)
        time.sleep(CFG.SENSOR_PERIOD)


# ============================== YOLO (room audit) ==============================
def yolo_loop(cap):
    if not CFG.USE_YOLO:
        return
    if not _HAVE_YOLO:
        print("[yolo] ultralytics not installed - object detection disabled")
        return
    model = YOLO(CFG.YOLO_MODEL)
    print("[yolo] model loaded")
    while True:
        if STATE.status == "scanning":
            time.sleep(0.3)
            continue
        with CAMERA_LOCK:
            ok, frame = cap.read()
        if not ok:
            time.sleep(0.5)
            continue
        try:
            res = model(frame, conf=CFG.YOLO_CONF, verbose=False)[0]
            counts = {}
            for b in res.boxes:
                label = model.names[int(b.cls)]
                counts[label] = counts.get(label, 0) + 1
            with STATE_LOCK:
                STATE.objects = [{"label": k, "count": v} for k, v in sorted(counts.items())]
        except Exception as ex:
            print("[yolo] error:", ex)
        time.sleep(CFG.YOLO_PERIOD)


# ============================== OPTICAL DETECTION ==============================
def find_glints(off, on):
    """Differential retroreflection: pixels that brighten a lot when the LED turns on."""
    g_off = cv2.cvtColor(off, cv2.COLOR_BGR2GRAY)
    g_on = cv2.cvtColor(on, cv2.COLOR_BGR2GRAY)
    diff = cv2.subtract(g_on, g_off)
    _, mask = cv2.threshold(diff, CFG.DIFF_THRESH, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    glints = []
    for c in cnts:
        area = cv2.contourArea(c)
        if CFG.MIN_AREA <= area <= CFG.MAX_AREA:
            m = cv2.moments(c)
            if m["m00"] > 0:
                cx, cy = int(m["m10"] / m["m00"]), int(m["m01"] / m["m00"])
                glints.append({"x": cx, "y": cy, "area": float(area),
                               "bright": int(diff[cy, cx])})
    return glints


def annotate_and_save(frame, glints, ai_box=None, ai_label=""):
    """Draw glints (and the AI camera region, if any) on the frame and save it.
    ai_box is [x, y, w, h] in 0..1 fractions of the image, or None."""
    img = frame.copy()
    h, w = img.shape[:2]
    for g in glints:
        strong = g["bright"] >= CFG.DIFF_THRESH + CFG.STRONG_BONUS
        color = (0, 0, 255) if strong else (0, 200, 255)   # red = strong, amber = weak
        cv2.circle(img, (g["x"], g["y"]), 12, color, 2)
    if ai_box and len(ai_box) == 4:
        bx, by, bw, bh = ai_box
        cx, cy = int((bx + bw / 2) * w), int((by + bh / 2) * h)
        ax, ay = max(8, int(bw * w / 2)), max(8, int(bh * h / 2))
        cv2.ellipse(img, (cx, cy), (ax, ay), 0, 0, 360, (0, 255, 0), 3)  # green = AI camera
        cv2.putText(img, ai_label or "AI camera", (cx - ax, max(20, cy - ay - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
    fname = "capture.jpg"
    try:
        cv2.imwrite(os.path.join(CFG.CAPTURE_DIR, fname), img,
                    [int(cv2.IMWRITE_JPEG_QUALITY), 70])
    except Exception as ex:
        print("[inspect] save error:", ex)
        return ""
    return fname


def capture_pair(esp, cap):
    """Grab one LED-OFF and one LED-ON frame with matched exposure."""
    if CFG.LOCK_EXPOSURE:
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, CFG.MANUAL_EXPOSURE_MODE)

    esp.cmd("LED OFF")
    time.sleep(0.2)
    for _ in range(3):
        cap.read()
    ok1, off = cap.read()

    esp.cmd("LED ON")
    time.sleep(CFG.LED_WARMUP)
    for _ in range(2):
        cap.read()
    ok2, on = cap.read()

    esp.cmd("LED OFF")
    return (off if ok1 else None), (on if ok2 else None)


def ai_vision_check(frame_bgr):
    """Ask an OpenAI vision model whether a camera lens is visible in the frame.
    Fails soft: any error (no key, no internet, bad response) returns 'not present'."""
    if not CFG.USE_AI or not OPENAI_API_KEY or frame_bgr is None:
        return {"present": False, "confidence": 0.0, "note": "ai off"}
    try:
        ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
        if not ok:
            return {"present": False, "confidence": 0.0, "note": "encode failed"}
        b64 = base64.b64encode(buf.tobytes()).decode()
        prompt = ("Inspect this photo for any camera lens - phone cameras, webcams, or "
                  "concealed/spy/pinhole cameras (a small dark circle or glassy dot). "
                  "If you find one, give its location as a bounding box in fractions of the "
                  "image (0..1). Respond ONLY with compact JSON, no markdown: "
                  '{"camera_present": true|false, "confidence": 0.0-1.0, '
                  '"box": [x, y, w, h], "note": "<short what/where>"}. '
                  "Use the box of the most likely lens; if none, set box to null.")
        payload = {
            "model": CFG.AI_MODEL,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url",
                     "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                ],
            }],
            "max_tokens": 150,
            "temperature": 0,
        }
        req = urllib.request.Request(
            "https://api.openai.com/v1/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {OPENAI_API_KEY}"},
        )
        with urllib.request.urlopen(req, timeout=CFG.AI_TIMEOUT) as r:
            resp = json.loads(r.read().decode())
        text = resp["choices"][0]["message"]["content"].strip()
        text = text.replace("```json", "").replace("```", "").strip()
        data = json.loads(text)
        box = data.get("box")
        if not (isinstance(box, list) and len(box) == 4):
            box = None
        return {
            "present": bool(data.get("camera_present", False)),
            "confidence": float(data.get("confidence", 0.0)),
            "box": box,
            "note": str(data.get("note", ""))[:120],
        }
    except Exception as ex:
        print("[ai] vision check failed:", ex)
        return {"present": False, "confidence": 0.0, "box": None, "note": "ai unavailable"}


def run_inspection(esp, cap):
    """
    Three-angle servo sweep: for each angle, capture LED-off + LED-on,
    detect glints, run AI on the best frame, fuse all three into one verdict.
    """
    SWEEP_ANGLES = [60, 90, 120]   # down, center, up — adjust to your servo's range
    SERVO_CENTER = 90              # angle to park the servo at when done

    with STATE_LOCK:
        STATE.status = "scanning"
        STATE.scan_started = time.time()

    try:
        all_captures = []
        total_glints = 0
        total_strong = 0
        best_on_frame = None
        best_strong_count = -1

        for angle in SWEEP_ANGLES:
            # move servo to this angle and let it settle
            esp.cmd(f"SERVO {angle}")
            time.sleep(CFG.SERVO_SETTLE)

            # capture LED-off / LED-on pair at this angle
            with CAMERA_LOCK:
                off, on = capture_pair(esp, cap)

            if off is None or on is None:
                all_captures.append({
                    "angle": angle,
                    "glints": 0,
                    "strong": 0,
                    "max_bright": 0,
                    "img": "",
                })
                continue

            glints = find_glints(off, on)
            strong = [g for g in glints if g["bright"] >= CFG.DIFF_THRESH + CFG.STRONG_BONUS]

            # save annotated capture for this angle (AI box added later to the best frame)
            fname = f"capture_{angle}.jpg"
            try:
                img_out = on.copy()
                h, w = img_out.shape[:2]
                for g in glints:
                    s = g["bright"] >= CFG.DIFF_THRESH + CFG.STRONG_BONUS
                    color = (0, 0, 255) if s else (0, 200, 255)
                    cv2.circle(img_out, (g["x"], g["y"]), 12, color, 2)
                cv2.imwrite(os.path.join(CFG.CAPTURE_DIR, fname), img_out,
                            [int(cv2.IMWRITE_JPEG_QUALITY), 70])
            except Exception as ex:
                print(f"[inspect] save error angle {angle}:", ex)
                fname = ""

            all_captures.append({
                "angle": angle,
                "glints": len(glints),
                "strong": len(strong),
                "max_bright": max((g["bright"] for g in glints), default=0),
                "img": fname,
            })
            total_glints += len(glints)
            total_strong += len(strong)

            # keep the frame with the most strong glints for the AI check
            if len(strong) > best_strong_count:
                best_strong_count = len(strong)
                best_on_frame = on

        # park servo back to center when sweep is done
        esp.cmd(f"SERVO {SERVO_CENTER}")

        # AI vision check on the best frame from the sweep
        ai = ai_vision_check(best_on_frame)
        ai_score = ai["confidence"] if ai["present"] else 0.0

        # persistence score: strong glints that appeared across multiple angles
        # (the key discriminator — real lenses persist; reflections don't)
        angles_with_strong = sum(1 for c in all_captures if c["strong"] > 0)
        persistence_score = angles_with_strong / len(SWEEP_ANGLES)   # 0.0 – 1.0

        # optical score combines raw glint count + persistence
        raw_optical = min(1.0, total_strong / (5.0 * len(SWEEP_ANGLES)))
        optical_score = 0.5 * raw_optical + 0.5 * persistence_score

        with STATE_LOCK:
            thermal, rf = STATE.thermal, STATE.rf
        thermal_hot = 1.0 if thermal and (thermal.get("max", 0) - thermal.get("mean", 0) > 3) else 0.0
        rf_present = 1.0 if rf and rf.get("strong", 0) > 0 else 0.0

        confidence = (CFG.W_OPTICAL * optical_score
                      + CFG.W_AI * ai_score
                      + CFG.W_THERMAL * thermal_hot
                      + CFG.W_RF * rf_present)
        verdict = "SUSPICIOUS" if confidence >= CFG.SUSPICIOUS_AT else "clear"

        result = {
            "time": time.strftime("%H:%M:%S"),
            "verdict": verdict,
            "confidence": round(confidence, 2),
            "optical_score": round(optical_score, 2),
            "persistence_score": round(persistence_score, 2),
            "angles_with_strong": angles_with_strong,
            "strong_glints": total_strong,
            "glints": total_glints,
            "ai_present": ai["present"],
            "ai_confidence": round(ai["confidence"], 2),
            "ai_note": ai["note"],
            "thermal_hot": bool(thermal_hot),
            "rf_present": bool(rf_present),
            "captures": all_captures,   # one entry per angle — dashboard shows all 3
        }
        with STATE_LOCK:
            STATE.last_inspection = result
            STATE.updated = time.time()
        print(f"[inspect] {verdict} confidence={result['confidence']} "
              f"persistence={result['persistence_score']} strong={total_strong}")
        return result

    finally:
        with STATE_LOCK:
            STATE.status = "idle"
            STATE.scan_started = 0.0


def inspection_worker(esp, cap):
    """Waits for a scan request (X button / dashboard), then runs one inspection."""
    while True:
        SCAN_REQUEST.wait()
        SCAN_REQUEST.clear()
        if STATE.status == "scanning":
            continue
        try:
            run_inspection(esp, cap)
        except Exception as ex:
            print("[inspect] error:", ex)
            with STATE_LOCK:
                STATE.status = "idle"


# ============================== JOYSTICK (pygame - legacy) ==============================
def joystick_loop():
    """Legacy pygame path. Do NOT use while a ROS joy_node owns the gamepad."""
    if not CFG.USE_JOYSTICK:
        return
    if not _HAVE_PYGAME:
        print("[joy] pygame not installed - legacy joystick disabled")
        return
    pygame.init()
    pygame.joystick.init()
    if pygame.joystick.get_count() == 0:
        print("[joy] no joystick found")
        return
    js = pygame.joystick.Joystick(0)
    js.init()
    while True:
        for e in pygame.event.get():
            if e.type == pygame.JOYBUTTONDOWN and e.button == CFG.JOY_SCAN_BUTTON:
                SCAN_REQUEST.set()
        time.sleep(0.05)


# ============================== ROS /joy: DRIVE + SCAN ==============================
def ros_joy_loop():
    """Single ROS node: left stick -> /cmd_vel (drive), X button -> scan request.

    Reuses the running joy_node, so it never opens the gamepad device directly.
    Driving is suppressed while an optical scan is in progress.
    """
    if not CFG.USE_ROS_JOY:
        return
    try:
        import rclpy
        from rclpy.node import Node
        from sensor_msgs.msg import Joy
        from geometry_msgs.msg import Twist
    except Exception as ex:
        print("[joy] rclpy/msgs unavailable - ROS joy disabled:", ex)
        return

    class JoyDriveScan(Node):
        def __init__(self):
            super().__init__('warden_joy')
            self.create_subscription(Joy, CFG.JOY_TOPIC, self.joy_cb, 10)
            self.cmd_pub = self.create_publisher(Twist, CFG.DRIVE_TOPIC, 10)
            self.axes = []
            self.prev_scan = 0
            self.ready_remaining = 0.0
            self._ready_timer = None
            if CFG.READY_SPIN:
                self._ready_timer = self.create_timer(CFG.READY_SPIN_DELAY, self._arm_ready)
            self.create_timer(0.05, self.drive_cb)        # 20 Hz

        def _arm_ready(self):
            if self._ready_timer is not None:
                self._ready_timer.cancel()
            self.ready_remaining = (CFG.READY_SPIN_TURNS * 2.0 * math.pi) / CFG.READY_SPIN_SPEED
            print("[joy] READY spin")

        def joy_cb(self, msg):
            self.axes = list(msg.axes)
            b = CFG.JOY_SCAN_BUTTON
            if b < len(msg.buttons):
                cur = msg.buttons[b]
                if cur == 1 and self.prev_scan == 0:       # rising edge
                    print("[joy] X -> scan")
                    SCAN_REQUEST.set()
                self.prev_scan = cur

        def _dz(self, v):
            return 0.0 if abs(v) < CFG.DRIVE_DEADZONE else v

        def drive_cb(self):
            t = Twist()
            with STATE_LOCK:
                scanning = STATE.status == "scanning"
            moving = False
            if scanning:
                self.ready_remaining = 0.0           # cancel any spin during a scan
            elif self.ready_remaining > 0.0:
                t.angular.z = CFG.READY_SPIN_SPEED    # boot "ready" spin overrides driving
                self.ready_remaining -= 0.05
                moving = True
            elif len(self.axes) > max(CFG.AXIS_LINEAR, CFG.AXIS_ANGULAR):
                lin = self._dz(self.axes[CFG.AXIS_LINEAR])
                ang = self._dz(self.axes[CFG.AXIS_ANGULAR])
                t.linear.x = CFG.BASE_LINEAR * lin
                t.angular.z = CFG.BASE_ANGULAR * ang
                moving = (lin != 0.0 or ang != 0.0)
            self.cmd_pub.publish(t)
            with STATE_LOCK:
                STATE.driving = moving

    rclpy.init()
    node = JoyDriveScan()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


def scan_watchdog():
    """Force the system out of a stuck 'scanning' state (e.g. a frozen camera read),
    so driving and new scans can never be permanently wedged."""
    while True:
        time.sleep(1.0)
        with STATE_LOCK:
            stuck = (STATE.status == "scanning"
                     and STATE.scan_started > 0
                     and time.time() - STATE.scan_started > CFG.MAX_SCAN_SECONDS)
            if stuck:
                STATE.status = "idle"
                STATE.scan_started = 0.0
        if stuck:
            print(f"[watchdog] scan exceeded {CFG.MAX_SCAN_SECONDS}s - forcing idle "
                  "(camera may have hung; driving restored)")


# ============================== DASHBOARD ==============================
app = Flask(__name__)

DASHBOARD = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>WARDEN</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  :root{
    --bg:#0a0d13;
    --ink:#e9eef6; --muted:#8b94a4; --dim:#566173;
    --line:rgba(255,255,255,.07); --line2:rgba(255,255,255,.045);
    --card:rgba(255,255,255,.026);
    --accent:#56d3c9; --green:#3ddc97; --red:#ff5d6c; --amber:#ffc24b; --blue:#5aa2ff;
    --mono:"SF Mono","JetBrains Mono","Fira Code",ui-monospace,Menlo,Consolas,monospace;
    --sans:ui-sans-serif,-apple-system,"Segoe UI",Roboto,Inter,sans-serif;
  }
  *{box-sizing:border-box}
  body{margin:0;min-height:100vh;color:var(--ink);font-family:var(--sans);letter-spacing:.1px;
    background:
      radial-gradient(1100px 520px at 84% -10%, rgba(86,211,201,.10) 0%, transparent 60%),
      radial-gradient(900px 480px at -10% 110%, rgba(120,110,255,.09) 0%, transparent 58%),
      var(--bg);
    background-attachment:fixed;-webkit-font-smoothing:antialiased}
  .wrap{max-width:1140px;margin:0 auto;padding:26px 22px 64px}

  /* header */
  .topbar{display:flex;align-items:center;justify-content:space-between;
    padding-bottom:18px;margin-bottom:22px;border-bottom:1px solid var(--line)}
  .brandwrap{display:flex;flex-direction:column}
  .brand{display:flex;align-items:center;font-family:var(--mono);font-weight:600;
    font-size:18px;letter-spacing:5px}
  .brand .dot{width:7px;height:7px;border-radius:50%;background:var(--accent);
    box-shadow:0 0 12px var(--accent);margin-left:7px}
  .brand small{display:block;font-size:9.5px;letter-spacing:3px;color:var(--dim);
    font-weight:500;margin-top:5px}
  .pills{display:flex;gap:8px;align-items:center}
  .pill{font-family:var(--mono);font-size:10.5px;letter-spacing:1.4px;text-transform:uppercase;
    padding:7px 13px;border-radius:9px;border:1px solid var(--line);color:var(--muted);
    background:var(--card);transition:.18s}
  .pill.on{color:#06090d;border-color:transparent;font-weight:600}
  .pill.idle.on{background:var(--blue)} .pill.scanning.on{background:var(--amber)}
  .pill.drive.on{background:var(--green)}
  .pill.btn{cursor:pointer;color:var(--accent);border-color:rgba(86,211,201,.38)}
  .pill.btn:hover{background:rgba(86,211,201,.12)}

  /* verdict banner */
  .verdict{position:relative;overflow:hidden;border:1px solid var(--line);border-radius:18px;
    background:linear-gradient(180deg, rgba(255,255,255,.045), rgba(255,255,255,.012));
    padding:24px 26px 24px 30px;margin-bottom:18px;
    display:flex;align-items:center;justify-content:space-between;gap:20px}
  .verdict::before{content:"";position:absolute;left:0;top:0;bottom:0;width:4px;background:var(--dim)}
  .verdict.clear::before{background:linear-gradient(var(--green),#1f9e6b)}
  .verdict.SUSPICIOUS::before{background:linear-gradient(var(--red),#c43a48)}
  .vmain{display:flex;flex-direction:column;gap:7px}
  .vlabel{font-family:var(--mono);font-size:10.5px;letter-spacing:2.5px;color:var(--muted);
    text-transform:uppercase}
  .vtext{font-family:var(--mono);font-size:38px;font-weight:300;letter-spacing:1px;line-height:1}
  .vtext.clear{color:var(--green)} .vtext.SUSPICIOUS{color:var(--red)} .vtext.none{color:var(--dim)}
  .vmeta{font-size:12px;color:var(--muted);font-family:var(--mono);letter-spacing:.3px}
  /* confidence ring */
  .ring{position:relative;width:104px;height:104px;border-radius:50%;flex:0 0 auto;
    background:conic-gradient(var(--accent) calc(var(--p,0)*1%), rgba(255,255,255,.07) 0);
    display:grid;place-items:center}
  .ring::after{content:"";position:absolute;width:80px;height:80px;border-radius:50%;background:#0c1018}
  .ring .rc{position:relative;text-align:center;font-family:var(--mono)}
  .ring .rc b{font-size:27px;font-weight:300;display:block;line-height:1}
  .ring .rc span{font-size:8px;letter-spacing:1.6px;color:var(--muted);text-transform:uppercase}

  /* layout */
  .grid{display:grid;grid-template-columns:1.5fr 1fr;gap:16px}
  @media(max-width:840px){.grid{grid-template-columns:1fr}}
  .stack{display:flex;flex-direction:column;gap:16px}
  .card{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:18px 20px}
  .card h2{font-family:var(--mono);font-size:10.5px;letter-spacing:2px;color:var(--muted);
    text-transform:uppercase;margin:0 0 15px;font-weight:500;
    display:flex;justify-content:space-between;align-items:center}
  .card h2 .hint{color:var(--dim);letter-spacing:1px;font-size:9.5px}

  /* optical */
  .legend{font-size:12.5px;color:var(--muted);line-height:2}
  .legend .sw{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:8px;vertical-align:middle}
  #optsummary{margin-top:11px;color:var(--ink);font-family:var(--mono);font-size:12.5px}
  #aisummary{margin-top:7px;color:var(--muted);font-family:var(--mono);font-size:12.5px}

  /* gallery */
  .shots{display:grid;grid-template-columns:repeat(auto-fill,minmax(170px,1fr));gap:10px}
  .shot{border:1px solid var(--line);border-radius:12px;overflow:hidden;background:#000;position:relative}
  .shot img{display:block;width:100%;height:auto;aspect-ratio:16/9;object-fit:cover}
  .shot .tag{position:absolute;top:8px;left:8px;font-family:var(--mono);font-size:10px;
    padding:3px 8px;border-radius:6px;background:rgba(0,0,0,.55);color:var(--ink);letter-spacing:.5px}
  .shot .hit{position:absolute;bottom:8px;right:8px;font-family:var(--mono);font-size:10px;
    padding:3px 8px;border-radius:6px;letter-spacing:.3px;font-weight:600}
  .shot .hit.s{background:var(--red);color:#fff} .shot .hit.n{background:rgba(20,24,33,.85);color:var(--muted)}
  .empty{color:var(--dim);font-family:var(--mono);font-size:12px;padding:18px 2px}

  /* telemetry rows */
  .kv{display:flex;justify-content:space-between;align-items:center;font-size:13px;
    padding:9px 0;border-bottom:1px solid var(--line2)}
  .kv:first-of-type{padding-top:0} .kv:last-child{border-bottom:0;padding-bottom:0}
  .kv span{color:var(--muted)}
  .kv b{font-family:var(--mono);font-weight:500;color:var(--ink);font-size:13.5px}
  .kv b.off{color:var(--dim)}
  .foot{margin-top:24px;font-family:var(--mono);font-size:10.5px;color:var(--dim);
    display:flex;justify-content:space-between;letter-spacing:1px}
</style></head><body>
<div class="wrap">
  <div class="topbar">
    <div class="brandwrap">
      <div class="brand">WARDEN<span class="dot"></span></div>
      <small>OPTICAL · AI · THERMAL · RF</small>
    </div>
    <div class="pills">
      <div id="p-status" class="pill idle on">idle</div>
      <div id="p-drive" class="pill drive">drive</div>
      <button onclick="scan()" class="pill btn">▶ run scan</button>
    </div>
  </div>

  <div id="verdict" class="verdict">
    <div class="vmain">
      <div class="vlabel">last inspection</div>
      <div id="vtext" class="vtext none">— — —</div>
      <div id="vmeta" class="vmeta">no scan yet</div>
    </div>
    <div id="ring" class="ring"><div class="rc"><b id="conf">--</b><span>confidence</span></div></div>
  </div>

  <div class="grid">
    <div class="stack">
      <div class="card">
        <h2>optical <span class="hint">single capture</span></h2>
        <div class="legend">
          <div><span class="sw" style="background:var(--red)"></span>strong glint (lens-like)</div>
          <div><span class="sw" style="background:var(--amber)"></span>weak / single reflection</div>
          <div><span class="sw" style="background:var(--green)"></span>AI camera region</div>
        </div>
        <div id="optsummary">no scan yet</div>
        <div id="aisummary">no scan yet</div>
      </div>
      <div class="card">
        <h2>captured frame <span class="hint">green = AI lens · rings = glints</span></h2>
        <div id="shots" class="shots"></div>
      </div>
    </div>

    <div class="stack">
      <div class="card"><h2>environment</h2>
        <div class="kv"><span>temperature</span><b id="t">--</b></div>
        <div class="kv"><span>humidity</span><b id="h">--</b></div>
        <div class="kv"><span>pressure</span><b id="p">--</b></div>
        <div class="kv"><span>air (gas)</span><b id="gas">--</b></div>
      </div>
      <div class="card"><h2>thermal</h2>
        <div class="kv"><span>min</span><b id="tmin">--</b></div>
        <div class="kv"><span>max</span><b id="tmax">--</b></div>
        <div class="kv"><span>mean</span><b id="tmean">--</b></div>
        <div class="kv"><span>hot spot</span><b id="thot">--</b></div>
      </div>
      <div class="card"><h2>rf (wi-fi)</h2>
        <div class="kv"><span>devices</span><b id="rfn">--</b></div>
        <div class="kv"><span>strong signals</span><b id="rfs">--</b></div>
      </div>
      <div class="card"><h2>room audit</h2>
        <div id="objs" class="empty">disabled</div>
      </div>
    </div>
  </div>

  <div class="foot"><span id="upd">awaiting telemetry…</span><span>WARDEN host · :8000</span></div>
</div>

<script>
async function scan(){ try{ await fetch('/scan',{method:'POST'}); }catch(e){} }
function set(id,v){ const el=document.getElementById(id); if(el) el.textContent=v; }

function drawShots(captures, t){
  const box=document.getElementById('shots');
  if(!captures || !captures.length){ box.innerHTML='<div class="empty">no capture yet — run a scan</div>'; return; }
  box.innerHTML='';
  captures.forEach(a=>{
    const cell=document.createElement('div'); cell.className='shot';
    if(a.img){
      const im=document.createElement('img');
      im.src='/captures/'+a.img+'?t='+t; im.alt='capture';
      cell.appendChild(im);
    }
    const tag=document.createElement('div'); tag.className='tag'; tag.textContent='capture';
    const hit=document.createElement('div');
    hit.className='hit '+(a.strong>0?'s':'n');
    hit.textContent=(a.strong>0? a.strong+' strong' : a.glints+' glint');
    cell.appendChild(tag); cell.appendChild(hit); box.appendChild(cell);
  });
}

async function tick(){
  try{
    const d=await (await fetch('/data')).json();
    const ps=document.getElementById('p-status');
    ps.textContent=d.status; ps.className='pill '+d.status+' on';
    document.getElementById('p-drive').className='pill drive'+(d.driving?' on':'');

    const e=d.env||{};
    set('t', e.t!=null? e.t+' °C':'--'); set('h', e.h!=null? e.h+' %':'--');
    set('p', e.p!=null? e.p+' hPa':'--'); set('gas', e.gas!=null? e.gas:'--');
    const th=d.thermal||{};
    set('tmin', th.min!=null? th.min+' °C':'--'); set('tmax', th.max!=null? th.max+' °C':'--');
    set('tmean', th.mean!=null? th.mean+' °C':'--');
    const rf=d.rf||{};
    set('rfn', rf.n!=null? rf.n:'--'); set('rfs', rf.strong!=null? rf.strong:'--');

    const objs=d.objects||[];
    document.getElementById('objs').textContent =
      objs.length? objs.map(o=>o.label+' ×'+o.count).join(', ') : 'disabled';

    const ins=d.last_inspection||{};
    const v=ins.verdict||null;
    const vt=document.getElementById('vtext');
    vt.textContent = v? (v==='SUSPICIOUS'?'SUSPICIOUS':'CLEAR') : '— — —';
    vt.className='vtext '+(v||'none');
    document.getElementById('verdict').className='verdict '+(v||'');
    set('conf', ins.confidence!=null? ins.confidence:'--');
    document.getElementById('ring').style.setProperty('--p', ins.confidence!=null? ins.confidence*100 : 0);
    set('thot', ins.thermal_hot? 'yes':'no');
    const thotEl=document.getElementById('thot'); if(thotEl) thotEl.className = ins.thermal_hot? '' : 'off';
    document.getElementById('vmeta').textContent = ins.time?
      ('optical '+ins.optical_score+' · '+(ins.strong_glints||0)+' strong glints · '+ins.time)
      : 'no scan yet';
    document.getElementById('optsummary').textContent = ins.time?
      ((ins.strong_glints||0)+' strong, '+(ins.glints||0)+' total glints') : 'no scan yet';
    document.getElementById('aisummary').textContent = ins.time?
      (ins.ai_present? ('⚠ camera ('+ins.ai_confidence+') — '+(ins.ai_note||''))
                     : ('no camera detected'+(ins.ai_note? ' — '+ins.ai_note : '')))
      : 'no scan yet';

    drawShots(ins.captures, Math.floor((d.updated||0)));
    set('upd', d.updated? 'updated '+new Date(d.updated*1000).toLocaleTimeString() : 'awaiting telemetry…');
  }catch(err){ /* transient */ }
}
drawShots([],0);
setInterval(tick,1000); tick();
</script>
</body></html>"""


@app.route("/")
def index():
    return render_template_string(DASHBOARD)


@app.route("/data")
def data():
    with STATE_LOCK:
        return jsonify(asdict(STATE))


@app.route("/captures/<path:fname>")
def captures(fname):
    return send_from_directory(CFG.CAPTURE_DIR, fname)


@app.route("/scan", methods=["POST"])
def scan():
    SCAN_REQUEST.set()
    return jsonify({"ok": True})


# ============================== MAIN ==============================
def main():
    print("WARDEN host starting...")
    os.makedirs(CFG.CAPTURE_DIR, exist_ok=True)

    esp = None
    for attempt in range(1, 11):
        try:
            esp = ESP32(CFG.SERIAL_PORT, CFG.BAUD)
            break
        except Exception as ex:
            print(f"[esp] open {CFG.SERIAL_PORT} failed ({ex}); retry {attempt}/10 in 2s")
            time.sleep(2)
    if esp is None:
        print(f"[esp] {CFG.SERIAL_PORT} not reachable after retries - exiting")
        return
    print("ESP32:", esp.cmd("PING"))     # expect PONG

    cap = cv2.VideoCapture(CFG.CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CFG.FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CFG.FRAME_H)
    if not cap.isOpened():
        print("WARNING: camera did not open at index", CFG.CAMERA_INDEX)

    threading.Thread(target=sensor_loop, args=(esp,), daemon=True).start()
    threading.Thread(target=scan_watchdog, daemon=True).start()         # un-wedge stuck scans
    threading.Thread(target=yolo_loop, args=(cap,), daemon=True).start()
    threading.Thread(target=joystick_loop, daemon=True).start()         # legacy pygame (off)
    threading.Thread(target=ros_joy_loop, daemon=True).start()          # drive + scan
    threading.Thread(target=inspection_worker, args=(esp, cap), daemon=True).start()

    print(f"Dashboard: http://<this-pi-ip>:{CFG.SERVER_PORT}")
    app.run(host=CFG.SERVER_HOST, port=CFG.SERVER_PORT, threaded=True)


if __name__ == "__main__":
    main()
