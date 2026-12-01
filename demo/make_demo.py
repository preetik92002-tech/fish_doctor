"""Build a polished demo video of Fish Doctor for sharing (e.g. LinkedIn).

Every number, box, trail, probability and verdict in the video comes from
Fish Doctor's real models running on real footage and photos. Only the styling
(fonts, panels, animation of bars appearing) is added for presentation.

    python demo/make_demo.py            -> demo/fish_doctor_demo.mp4

Scenes
  1. Title
  2. How it works: the model pipeline (architecture diagram)
  3. Live tracking HUD on an aquarium video: corner boxes, motion trails,
     Kalman next-move prediction, both-sides scan progress, activity heatmap
  4. Phone video of a tetra tank (same HUD)
  5. Disease cases: scan animation -> CLIP zero-shot probabilities -> findings -> care plan
  6. Results card, disclaimer, photo credits
"""
from __future__ import annotations

import gc
import os
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from fish_doctor import FishDoctor, advice, health  # noqa: E402
from fish_doctor.clip_disease import DISEASES, ClipDiseaseScreen  # noqa: E402
from fish_doctor.detector import WorldDetector, YoloDetector  # noqa: E402
from fish_doctor.disease import DiseaseModel  # noqa: E402

W, H, FPS = 1280, 720, 25
UPLOADS = os.path.join(os.path.expanduser("~"), ".kiro", "crew", "uploads")

# Palette (BGR)
NAVY = (38, 20, 8)
CYAN = (230, 200, 40)
TEAL = (170, 210, 60)
GREEN = (110, 215, 80)
RED = (90, 80, 245)
ORANGE = (40, 160, 255)
WHITE = (250, 250, 250)
GREY = (175, 170, 165)
DIM = (110, 100, 90)

CASES = [
    ("ich_3.jpg", "Case 1", "White spots on the skin"),
    ("fin_rot.jpg", "Case 2", "Betta with a torn tail"),
]
# ich_1.jpg (cichlid with Ich) is left out: Fish Doctor called it hole-in-the-head, which is wrong.
CREDITS = ("Photos: Wikimedia Commons - 'White Spot disease causing Ichthyophthirius multifiliis' by Premgarg.d "
           "(CC BY-SA 4.0); 'Fin Rot on Betta Fish' by Dizzy Respect (CC BY-SA 4.0). Annotations by Fish Doctor.")


# ======================================================================= text
_FONTS: dict = {}


def font(size: int, weight: str = "regular"):
    key = (size, weight)
    if key not in _FONTS:
        name = {"regular": "segoeui.ttf", "semi": "seguisb.ttf", "bold": "segoeuib.ttf", "mono": "consola.ttf"}[weight]
        try:
            _FONTS[key] = ImageFont.truetype(os.path.join(r"C:\Windows\Fonts", name), size)
        except OSError:
            _FONTS[key] = ImageFont.load_default()
    return _FONTS[key]


class Frame:
    """A BGR image plus queued text; text is drawn with real fonts in one PIL pass."""

    def __init__(self, img: np.ndarray):
        self.img = img
        self.texts: list = []

    def text(self, s, xy, size=22, color=WHITE, weight="regular", anchor="la", alpha=1.0):
        if alpha > 0.02:
            self.texts.append((s, xy, size, color, weight, anchor, alpha))

    def render(self) -> np.ndarray:
        if not self.texts:
            return self.img
        pil = Image.fromarray(cv2.cvtColor(self.img, cv2.COLOR_BGR2RGB)).convert("RGBA")
        layer = Image.new("RGBA", pil.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        for s, xy, size, c, weight, anchor, alpha in self.texts:
            d.text(xy, s, font=font(size, weight), fill=(c[2], c[1], c[0], int(255 * alpha)), anchor=anchor)
        out = Image.alpha_composite(pil, layer).convert("RGB")
        return cv2.cvtColor(np.array(out), cv2.COLOR_RGB2BGR)


def text_w(s, size, weight="regular") -> int:
    return int(font(size, weight).getlength(s))


# ===================================================================== shapes
def ease(t: float) -> float:
    t = min(max(t, 0.0), 1.0)
    return 1 - (1 - t) ** 3


_BG = None


def background() -> np.ndarray:
    """Dark navy gradient with a faint grid, built once."""
    global _BG
    if _BG is None:
        y = np.linspace(0, 1, H)[:, None, None]
        top, bottom = np.array([46, 26, 10], np.float32), np.array([20, 10, 4], np.float32)
        bg = (top * (1 - y) + bottom * y).repeat(W, axis=1).astype(np.uint8)
        for x in range(0, W, 40):
            bg[:, x] = (bg[:, x] * 0.85 + np.array(DIM) * 0.15).astype(np.uint8)
        for yy in range(0, H, 40):
            bg[yy, :] = (bg[yy, :] * 0.85 + np.array(DIM) * 0.15).astype(np.uint8)
        _BG = bg
    return _BG.copy()


def glass(img, x1, y1, x2, y2, alpha=0.55, border=CYAN):
    """Semi-transparent dark panel with a thin accent border."""
    x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, img.shape[1]), min(y2, img.shape[0])
    roi = img[y1:y2, x1:x2]
    roi[:] = (roi * (1 - alpha) + np.array((22, 12, 5)) * alpha).astype(np.uint8)
    cv2.rectangle(img, (x1, y1), (x2 - 1, y2 - 1), border, 1, cv2.LINE_AA)


def brackets(img, box, color, t=2):
    """Corner brackets instead of a full box: cleaner look."""
    x1, y1, x2, y2 = box
    L = max(8, min(x2 - x1, y2 - y1) // 4)
    for (ax, ay, bx, by) in [(x1, y1, x1 + L, y1), (x1, y1, x1, y1 + L), (x2, y1, x2 - L, y1), (x2, y1, x2, y1 + L),
                             (x1, y2, x1 + L, y2), (x1, y2, x1, y2 - L), (x2, y2, x2 - L, y2), (x2, y2, x2, y2 - L)]:
        cv2.line(img, (ax, ay), (bx, by), color, t, cv2.LINE_AA)


def glow(img, draw_fn, strength=0.9):
    """Draw shapes on a layer, blur it and add it: a soft neon glow."""
    layer = np.zeros_like(img)
    draw_fn(layer)
    blur = cv2.GaussianBlur(layer, (0, 0), 6)
    cv2.add(img, (blur * strength).astype(np.uint8), dst=img)
    cv2.add(img, layer, dst=img)


def tick(img, x, y, color, s=1.0):
    cv2.line(img, (x, y), (int(x + 5 * s), int(y + 6 * s)), color, 2, cv2.LINE_AA)
    cv2.line(img, (int(x + 5 * s), int(y + 6 * s)), (int(x + 14 * s), int(y - 6 * s)), color, 2, cv2.LINE_AA)


def fit(img, bw, bh):
    s = min(bw / img.shape[1], bh / img.shape[0])
    return cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)), interpolation=cv2.INTER_AREA), s


def long_side(img, n):
    s = n / max(img.shape[:2])
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img


def top_bar(f: Frame, title, step):
    cv2.rectangle(f.img, (0, 0), (W, 54), (30, 16, 6), -1)
    cv2.line(f.img, (0, 54), (W, 54), CYAN, 1, cv2.LINE_AA)
    f.text("FISH DOCTOR", (24, 15), 20, CYAN, "bold")
    f.text(title, (190, 14), 21, WHITE, "semi")
    f.text(step, (W - 24, 16), 16, GREY, "regular", anchor="ra")


# ===================================================================== writer
class _FfmpegPipe:
    """Streams raw BGR frames into ffmpeg, which encodes H.264 (plays everywhere: Windows,
    phones, LinkedIn). OpenCV's own mp4v codec does not play in the Windows player."""

    def __init__(self, path):
        import subprocess

        import imageio_ffmpeg

        self.tmp = path + ".part.mp4"  # write to a temp name, rename only when complete
        self.path = path
        self.p = subprocess.Popen(
            [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
             "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
             "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
             "-movflags", "+faststart", self.tmp],
            stdin=subprocess.PIPE)

    def write(self, img):
        self.p.stdin.write(np.ascontiguousarray(img).tobytes())

    def release(self):
        self.p.stdin.close()
        if self.p.wait() != 0:
            raise RuntimeError("ffmpeg failed to encode the video")
        os.replace(self.tmp, self.path)


class Writer:
    def __init__(self, path):
        self.v = _FfmpegPipe(path)
        self.n = 0
        self.last = None

    def put(self, img, times=1):
        for _ in range(times):
            self.v.write(img)
            self.n += 1
        self.last = img

    def fade_to(self, img, seconds=0.4):
        if self.last is None:
            return
        k = int(seconds * FPS)
        a = self.last
        for i in range(1, k + 1):
            self.v.write(cv2.addWeighted(a, 1 - i / k, img, i / k, 0))
            self.n += 1

    def close(self):
        self.v.release()


# ===================================================================== scenes
def scene_title(wr):
    tags = ["YOLOv8", "ByteTrack", "Kalman filter", "CLIP zero-shot", "Streamlit"]
    for i in range(int(3.6 * FPS)):
        t = i / FPS
        f = Frame(background())
        a = ease(t / 0.8)
        y = int(300 - 30 * (1 - a))
        f.text("Fish Doctor", (W // 2, y), 96, WHITE, "bold", anchor="mm", alpha=a)
        b = ease((t - 0.5) / 0.8)
        f.text("AI health check for aquarium fish", (W // 2, 380), 30, CYAN, "semi", anchor="mm", alpha=b)
        x = W // 2 - (sum(text_w(s, 18, "semi") + 40 for s in tags) - 16) // 2
        for k, s in enumerate(tags):
            c = ease((t - 1.0 - 0.12 * k) / 0.5)
            w = text_w(s, 18, "semi") + 24
            if c > 0:
                cv2.rectangle(f.img, (x, 440), (x + w, 474), tuple(int(v * c) for v in CYAN), 1, cv2.LINE_AA)
                f.text(s, (x + w // 2, 457), 18, WHITE, "semi", anchor="mm", alpha=c)
            x += w + 16
        img = f.render()
        if i == 0:
            wr.put(img)
        else:
            wr.put(img)


def scene_pipeline(wr):
    """Animated architecture diagram of the real pipeline."""
    nodes = [  # (label, sub, x, y)
        ("Video / Camera", "any tank, any phone", 120, 330),
        ("YOLOv8n detector", "trained, mAP50 0.85", 380, 330),
        ("ByteTrack + Kalman", "ids, trails, next move", 640, 330),
        ("HSV colour rules", "spots, patches", 920, 150),
        ("YOLOv8 disease", "7 classes", 920, 270),
        ("CLIP zero-shot", "12 disease prompts", 920, 390),
        ("Behaviour engine", "10 movement rules", 920, 510),
        ("Verdict + care plan", "both sides checked", 1150, 330),
    ]
    edges = [(0, 1), (1, 2), (2, 3), (2, 4), (2, 5), (2, 6), (3, 7), (4, 7), (5, 7), (6, 7)]
    nw, nh = 200, 66
    total = int(5.0 * FPS)
    wr.fade_to(Frame(background()).render())
    for i in range(total):
        t = i / FPS
        f = Frame(background())
        top_bar(f, "How it works", "Architecture")
        for k, (a, b) in enumerate(edges):
            p = ease((t - 0.3 - 0.18 * k) / 0.5)
            if p <= 0:
                continue
            (x1, y1), (x2, y2) = nodes[a][2:], nodes[b][2:]
            sx, sy = x1 + nw // 2 if x1 < x2 else x1, y1
            ex, ey = x2 - nw // 2, y2
            mx, my = int(sx + (ex - sx) * p), int(sy + (ey - sy) * p)
            glow(f.img, lambda L, sx=sx, sy=sy, mx=mx, my=my: cv2.line(L, (sx, sy), (mx, my), CYAN, 2, cv2.LINE_AA), 0.6)
            # data packet travelling along the edge
            q = ((t * 0.8 + k * 0.13) % 1.0)
            if p >= 1:
                px, py = int(sx + (ex - sx) * q), int(sy + (ey - sy) * q)
                cv2.circle(f.img, (px, py), 4, WHITE, -1, cv2.LINE_AA)
        for k, (label, sub, x, y) in enumerate(nodes):
            p = ease((t - 0.15 * k) / 0.5)
            if p <= 0:
                continue
            color = GREEN if k == len(nodes) - 1 else CYAN
            glass(f.img, x - nw // 2, y - nh // 2, x + nw // 2, y + nh // 2, 0.75 * p, color)
            f.text(label, (x, y - 10), 19, WHITE, "semi", anchor="mm", alpha=p)
            f.text(sub, (x, y + 15), 15, GREY, anchor="mm", alpha=p)
        f.text("Every fish is screened by four engines. A verdict is given only after both sides were seen.",
               (W // 2, 640), 19, GREY, anchor="mm", alpha=ease((t - 2.5) / 0.6))
        wr.put(f.render())


class Capture:
    """Wraps a detector to keep the latest detections for custom drawing."""

    def __init__(self, det):
        self.det = det
        self.last: list = []

    def detect(self, frame):
        self.last = self.det.detect(frame)
        return self.last

    def reset(self):
        self.det.reset()


def status_of(st):
    if st.checked:
        return ("ATTENTION", RED) if st.issues else ("HEALTHY", GREEN)
    return "SCANNING", CYAN


def draw_tracks(f: Frame, doc: FishDoctor, cap: Capture, scale: float, ox: int, oy: int):
    """Neon brackets, fading trails, Kalman prediction and status pills."""
    items = []
    for tid, box in cap.last:
        uid = doc.track_to_uid.get(tid)
        if uid is None:
            continue
        st = doc.fish[uid]
        b = [int(v * scale) for v in box]
        b = (b[0] + ox, b[1] + oy, b[2] + ox, b[3] + oy)
        label, color = status_of(st)
        tr = doc.motion.tracks.get(tid)
        hist = [(int(x * scale) + ox, int(y * scale) + oy) for x, y in list(tr.hist)[-24:]] if tr else []
        pred = doc.motion.predict(tid)
        pred = (int(pred[0] * scale) + ox, int(pred[1] * scale) + oy) if pred else None
        items.append((st, b, label, color, hist, pred))

    def neon(L):
        for st, b, label, color, hist, pred in items:
            brackets(L, b, color, 2)
            for j in range(1, len(hist)):  # trail fades from old to new
                a = j / len(hist)
                cv2.line(L, hist[j - 1], hist[j], tuple(int(c * a) for c in color), 2, cv2.LINE_AA)
            if pred and hist:
                cx, cy = hist[-1]
                for k in range(0, 10, 2):  # dotted prediction line
                    p0 = (int(cx + (pred[0] - cx) * k / 10), int(cy + (pred[1] - cy) * k / 10))
                    p1 = (int(cx + (pred[0] - cx) * (k + 1) / 10), int(cy + (pred[1] - cy) * (k + 1) / 10))
                    cv2.line(L, p0, p1, ORANGE, 2, cv2.LINE_AA)
                cv2.circle(L, pred, 5, ORANGE, 1, cv2.LINE_AA)

    glow(f.img, neon, 0.8)
    for st, b, label, color, hist, pred in items:
        if (b[2] - b[0]) * (b[3] - b[1]) < 1800:
            continue  # small fish: brackets only, keeps the view clean
        x, y = b[0], max(b[1] - 26, 58)
        name = f"#{st.uid}  {label}"
        w = text_w(name, 14, "semi") + (30 if st.checked else 16)
        glass(f.img, x, y, x + w, y + 22, 0.7, color)
        if st.checked:
            tick(f.img, x + 6, y + 11, color, 0.8)
        f.text(name, (x + (24 if st.checked else 8), y + 3), 14, WHITE, "semi")
        if not st.checked:  # both-sides scan progress bar
            p = (min(st.sides["L"], doc.side_frames) + min(st.sides["R"], doc.side_frames)) / (2 * doc.side_frames)
            cv2.rectangle(f.img, (x, y + 22), (x + int(w * p), y + 25), CYAN, -1)


def hud(f: Frame, doc: FishDoctor, cap: Capture, heat, ms, x0):
    """Right-hand telemetry panel."""
    glass(f.img, x0, 70, W - 20, H - 20, 0.7)
    x = x0 + 18
    f.text("LIVE TELEMETRY", (x, 84), 15, CYAN, "bold")
    vis = len(cap.last)
    checked = sum(s.checked for s in doc.fish.values())
    sick = sum(bool(s.issues) for s in doc.fish.values())
    rows = [("Fish in view", str(vis), WHITE), ("Checked", str(checked), GREEN),
            ("Need attention", str(sick), RED if sick else WHITE), ("Inference", f"{ms:.0f} ms", WHITE)]
    for k, (a, b, c) in enumerate(rows):
        y = 118 + 46 * k
        f.text(a, (x, y), 15, GREY)
        f.text(b, (W - 38, y - 4), 24, c, "bold", anchor="ra")
        cv2.line(f.img, (x, y + 30), (W - 38, y + 30), DIM, 1)
    status, reason = doc.water
    f.text("WATER", (x, 312), 15, CYAN, "bold")
    f.text("Clear" if status == "good" else reason.split(":")[0], (x, 334), 17,
           GREEN if status == "good" else ORANGE, "semi")
    f.text("ACTIVITY HEATMAP", (x, 380), 15, CYAN, "bold")
    hm = heat / (heat.max() + 1e-6)
    hm = cv2.applyColorMap((hm * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    tw = W - 38 - x
    th = int(tw * heat.shape[0] / heat.shape[1])
    hm = cv2.resize(hm, (tw, min(th, 210)), interpolation=cv2.INTER_CUBIC)
    f.img[405:405 + hm.shape[0], x:x + tw] = hm
    f.text("Where fish spend time", (x, 410 + hm.shape[0]), 13, GREY)
    f.text("Arrow = Kalman next-move prediction", (x, H - 62), 13, GREY)
    f.text("Bar = both-sides scan progress", (x, H - 42), 13, GREY)


def scene_video(wr, det, disease, path, title, step_label, seconds, start_s, warm_s, width, target_fps=12):
    cap_v = cv2.VideoCapture(path)
    fps = cap_v.get(cv2.CAP_PROP_FPS) or 25
    cap_v.set(cv2.CAP_PROP_POS_FRAMES, int(max(start_s - warm_s, 0) * fps))
    step = max(int(round(fps / target_fps)), 1)
    cap = Capture(det)
    cap.reset()
    doc = FishDoctor(cap, None, disease, max_width=width)
    heat = None

    def read():
        for _ in range(step - 1):
            cap_v.grab()
        ok, fr = cap_v.read()
        return long_side(fr, width) if ok else None

    # Warm-up: real analysis before recording, so fish have verdicts and ticks on screen.
    for _ in range(int(warm_s * fps / step)):
        fr = read()
        if fr is not None:
            doc.process(fr)

    repeat = max(int(round(FPS * step / fps)), 1)
    hud_x = 900
    first = True
    for _ in range(int(seconds * fps / step)):
        fr = read()
        if fr is None:
            break
        t0 = time.time()
        doc.process(fr)
        ms = (time.time() - t0) * 1000
        if heat is None:
            heat = np.zeros((fr.shape[0] // 8 + 1, fr.shape[1] // 8 + 1), np.float32)
        heat *= 0.995
        for _, (x1, y1, x2, y2) in cap.last:
            cv2.circle(heat, (int((x1 + x2) / 16), int((y1 + y2) / 16)), 3, 1.0, -1)

        f = Frame(background())
        top_bar(f, title, step_label)
        view, s = fit(fr, hud_x - 40, H - 90)
        ox, oy = 20 + (hud_x - 40 - view.shape[1]) // 2, 70 + (H - 90 - view.shape[0]) // 2
        f.img[oy:oy + view.shape[0], ox:ox + view.shape[1]] = view
        cv2.rectangle(f.img, (ox - 1, oy - 1), (ox + view.shape[1], oy + view.shape[0]), DIM, 1)
        draw_tracks(f, doc, cap, s, ox, oy)
        hud(f, doc, cap, cv2.GaussianBlur(heat, (0, 0), 1.5), ms, hud_x)
        img = f.render()
        if first:
            wr.fade_to(img)
            first = False
        wr.put(img, repeat)
    cap_v.release()


def clip_probs(screen: ClipDiseaseScreen, crop) -> list[tuple[str, float]]:
    """Full CLIP probability for every class (the pipeline only keeps the top one)."""
    import torch

    img = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    with torch.no_grad():
        feat = screen.clip.encode_image(img)
        p = (screen.temperature * feat @ screen.text.T).softmax(-1)[0].cpu().numpy()
    names = [DISEASES[k][0] for k in screen.keys]
    return sorted(zip(names, p.tolist()), key=lambda t: -t[1])


def scene_case(wr, world, disease, path, tag, caption, step_label):
    img = long_side(cv2.imread(path), 800)
    doc = FishDoctor(world, None, disease, max_width=800)
    if doc.clip_screen is None:
        doc.clip_screen = ClipDiseaseScreen.from_detector(world)
    _, rows = doc.check_photo(img)
    dets = world.detect_once(img) or [(0, (0, 0, img.shape[1], img.shape[0]))]
    idx, (_, box) = max(enumerate(dets), key=lambda d: (d[1][1][2] - d[1][1][0]) * (d[1][1][3] - d[1][1][1]))
    x1, y1, x2, y2 = [max(int(v), 0) for v in box]
    crop = img[y1:y2, x1:x2]
    probs = clip_probs(doc.clip_screen, crop)[:5]
    row = next((r for r in rows if r["id"] == idx + 1), rows[0] if rows else None)
    issues = [i for i in (row["issues"].split("; ") if row and row["issues"] else [])]
    _, pts = health.analyze(crop)
    pts = [(x1 + px, y1 + py) for px, py in pts]
    guide = next((advice.guide_for_issue(i) for i in issues if advice.guide_for_issue(i)), None)
    sick = bool(issues)

    view, s = fit(img, 700, H - 100)
    ox, oy = 30, 70 + (H - 100 - view.shape[0]) // 2
    b = (int(x1 * s) + ox, int(y1 * s) + oy, int(x2 * s) + ox, int(y2 * s) + oy)
    spts = [(int(px * s) + ox, int(py * s) + oy) for px, py in pts[:8]]
    px0 = 760

    total = int(9.5 * FPS)
    first = True
    for i in range(total):
        t = i / FPS
        f = Frame(background())
        top_bar(f, f"{tag}: {caption}", step_label)
        f.img[oy:oy + view.shape[0], ox:ox + view.shape[1]] = view
        if t < 1.8:  # scanning animation over the photo
            sy = int(oy + (view.shape[0]) * ((t / 1.8) % 1.0))
            overlay = f.img.copy()
            cv2.rectangle(overlay, (ox, oy), (ox + view.shape[1], sy), (60, 40, 10), -1)
            f.img = cv2.addWeighted(overlay, 0.35, f.img, 0.65, 0)
            glow(f.img, lambda L: cv2.line(L, (ox, sy), (ox + view.shape[1], sy), CYAN, 2, cv2.LINE_AA))
            glass(f.img, px0, 300, W - 30, 400, 0.7)
            f.text("Analyzing...", (px0 + 24, 318), 26, CYAN, "bold")
            f.text("YOLO-World detector  +  CLIP ViT-B/32  +  colour engine", (px0 + 24, 360), 15, GREY)
        else:
            color = RED if sick else GREEN
            pulse = 0.5 + 0.5 * np.sin(t * 6)

            def marks(L):
                brackets(L, b, color, 3)
                for p in spts:
                    cv2.circle(L, p, int(7 + 4 * pulse), RED, 2, cv2.LINE_AA)
            glow(f.img, marks)
            # Right panel: verdict, CLIP bars, findings, care plan
            glass(f.img, px0, 70, W - 20, H - 20, 0.75, color)
            x = px0 + 22
            f.text("NEEDS ATTENTION" if sick else "LOOKS HEALTHY", (x, 84), 28, color, "bold")
            f.text("CLIP ZERO-SHOT SCREEN", (x, 134), 14, CYAN, "bold")
            a = ease((t - 1.9) / 1.0)
            for k, (name, p) in enumerate(probs):
                y = 162 + 30 * k
                f.text(name, (x, y), 14, WHITE if k == 0 else GREY, "semi" if k == 0 else "regular")
                bx, bw = x + 200, W - 40 - (x + 200) - 50
                cv2.rectangle(f.img, (bx, y + 5), (bx + bw, y + 15), (60, 45, 30), -1)
                c = (RED if name != "Healthy" else GREEN) if k == 0 else DIM
                cv2.rectangle(f.img, (bx, y + 5), (bx + int(bw * p * a), y + 15), c, -1)
                f.text(f"{p * a:.0%}", (W - 40, y), 14, WHITE, "semi", anchor="ra")
            y = 322
            f.text("FINDINGS", (x, y), 14, CYAN, "bold")
            y += 24
            for k, issue in enumerate(issues[:3]):
                al = ease((t - 2.8 - 0.35 * k) / 0.4)
                cv2.circle(f.img, (x + 5, y + 10), 4, RED, -1, cv2.LINE_AA) if al > 0.5 else None
                f.text(issue, (x + 16, y), 15, WHITE, alpha=al)
                y += 24
            if guide:
                y += 12
                f.text("CARE PLAN", (x, y), 14, CYAN, "bold", alpha=ease((t - 3.8) / 0.4))
                y += 24
                for k, st_ in enumerate(guide["steps"][:4]):
                    al = ease((t - 4.0 - 0.5 * k) / 0.4)
                    words, line, lines = st_.split(), "", []
                    for w_ in words:
                        if text_w(line + " " + w_, 14) > W - 70 - x - 22:
                            lines.append(line)
                            line = w_
                        else:
                            line = (line + " " + w_).strip()
                    lines.append(line)
                    for j, ln in enumerate(lines[:2]):
                        f.text((f"{k + 1}.  " if j == 0 else "     ") + ln, (x, y), 14, GREY, alpha=al)
                        y += 20
                    y += 4
        img_ = f.render()
        if first:
            wr.fade_to(img_)
            first = False
        wr.put(img_)
    return sick, issues, probs[0]


def scene_end(wr):
    stats = [("0.85", "detector mAP50"), ("7", "disease classes"), ("12", "CLIP screens"),
             ("10", "behaviour rules"), ("36", "species profiles")]
    first = True
    for i in range(int(6.5 * FPS)):
        t = i / FPS
        f = Frame(background())
        f.text("Fish Doctor", (W // 2, 150), 64, WHITE, "bold", anchor="mm", alpha=ease(t / 0.6))
        f.text("Video  |  Photo  |  Camera  |  Symptom checker", (W // 2, 215), 22, CYAN, "semi",
               anchor="mm", alpha=ease((t - 0.3) / 0.6))
        bw, gap = 200, 24
        x = (W - (len(stats) * bw + (len(stats) - 1) * gap)) // 2
        for k, (num, lab) in enumerate(stats):
            a = ease((t - 0.6 - 0.15 * k) / 0.5)
            if a > 0:
                glass(f.img, x, 290, x + bw, 400, 0.7 * a)
                f.text(num, (x + bw // 2, 330), 40, CYAN, "bold", anchor="mm", alpha=a)
                f.text(lab, (x + bw // 2, 375), 16, GREY, anchor="mm", alpha=a)
            x += bw + gap
        f.text("An AI helper, not a vet. Confirm with a water test and a fish expert.", (W // 2, 470), 19,
               ORANGE, "semi", anchor="mm", alpha=ease((t - 1.6) / 0.6))
        f.text(CREDITS, (W // 2, 660), 12, DIM, anchor="mm")
        img = f.render()
        if first:
            wr.fade_to(img)
            first = False
        wr.put(img)


# ======================================================================= main
def main():
    out_path = os.path.join(HERE, "fish_doctor_demo.mp4")
    wr = Writer(out_path)
    t0 = time.time()

    scene_title(wr)
    scene_pipeline(wr)

    det = YoloDetector(os.path.join(ROOT, "models", "fish_detector.pt"))
    disease = DiseaseModel(os.path.join(ROOT, "models", "fish_disease.pt"))
    det.warmup()
    scene_video(wr, det, disease, os.path.join(ROOT, "samples", "fish.mp4"),
                "Live tracking and health scan", "Community tank", seconds=14, start_s=40, warm_s=20, width=880)
    tetra = os.path.join(UPLOADS, "c3d1ff063b624b7a84213938682a2ea8_videoplayback__3_.mp4")
    if os.path.exists(tetra):
        scene_video(wr, det, disease, tetra, "Works on phone videos", "Lemon tetra tank",
                    seconds=8, start_s=14, warm_s=12, width=720)

    # The CLIP screen lives inside YOLO-World. Free the video detector first (low-memory laptop).
    del det
    gc.collect()
    world = WorldDetector()
    results = []
    for k, (name, tag, caption) in enumerate(CASES, 1):
        p = os.path.join(HERE, "images", name)
        if os.path.exists(p):
            results.append((name, *scene_case(wr, world, disease, p, tag, caption, f"Disease screen {k}/{len(CASES)}")))

    scene_end(wr)
    wr.close()
    print(f"Saved {out_path}  ({wr.n / FPS:.0f} s video, built in {time.time() - t0:.0f} s)")
    for name, sick, issues, top in results:
        print(name, "FOUND" if sick else "missed", issues, "CLIP top:", top)


if __name__ == "__main__":
    main()
