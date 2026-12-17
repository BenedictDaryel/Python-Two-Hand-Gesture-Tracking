import os
import time
import math
import threading
from datetime import datetime
from collections import deque

import cv2
import numpy as np
import mediapipe as mp

# Supaya posisi/ukuran jendela tidak kacau di Windows (DPI scaling)
try:
    import ctypes
    ctypes.windll.user32.SetProcessDPIAware()
except Exception:
    pass

import pygame

# ----------------------------------------------------------------------------
# KONFIGURASI
# ----------------------------------------------------------------------------
W, H = 700, 620
S = 1.0
N = 8000
CAM_W, CAM_H = 640, 480
CAM_INDEX = 1

RENDER_IN_OPENCV = False
RECORD_WITH_CAMERA = True
RECORD_FPS = 30

# Model yang di-swipe
MODELS = ["name", "heart", "earth"]
MODEL_LABELS = {
    "name": "NAMA",
    "heart": "HATI",
    "earth": "BUMI",
    "scatter": "SEBAR",
}

# Ganti tulisan nama sesuai keinginanmu
NAME_TEXT = "Love You 3000"
NAME_FRAC = 0.68
NAME_COLORS = ((255, 255, 255), (255, 255, 255))

# Pengaturan hati
HEART_SPIN = True
HEART_SIZE = 12

# Pengaturan swipe & zoom dua tangan
SWIPE_WINDOW_SEC = 0.50       # rentang waktu deteksi swipe
SWIPE_THRESHOLD = 0.20        # perpindahan X ternormalisasi (0..1) minimal untuk memicu swipe
SWIPE_COOLDOWN_SEC = 0.75     # jeda antar swipe agar tidak lompat ganda

ZOOM_MIN = 1.00               # batas zoom out
ZOOM_MAX = 2.50               # batas zoom in
ZOOM_DIST_MIN = 0.10          # jarak 2 tangan saat zoom out maksimal
ZOOM_DIST_MAX = 0.50          # jarak 2 tangan saat zoom in maksimal

shared_data = {
    "running": True,
    "hands_count": 0,
    "hand_pos": (0.5, 0.5),   # posisi rata-rata tangan (0..1)
    "zoom_target": 1.0,       # faktor zoom dari jarak 2 tangan
    "swipe_dir": 0,           # -1 = swipe kiri, +1 = swipe kanan, 0 = tidak ada
    "swipe_time": 0.0,
    "frame": None,
}

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils


# ----------------------------------------------------------------------------
# DETEKSI SWIPE & ZOOM DUA TANGAN
# ----------------------------------------------------------------------------
def detect_swipe(traj, now):
    """Deteksi gerakan horizontal cepat pada riwayat (timestamp, x)."""
    # buang titik yang sudah lewat dari SWIPE_WINDOW_SEC
    while traj and (now - traj[0][0]) > SWIPE_WINDOW_SEC:
        traj.popleft()
    if len(traj) < 4:
        return 0
    dt = traj[-1][0] - traj[0][0]
    if dt <= 0.05:
        return 0
    dx = traj[-1][1] - traj[0][1]
    if abs(dx) >= SWIPE_THRESHOLD:
        return 1 if dx > 0 else -1
    return 0


def compute_zoom_from_two_hands(p1, p2):
    """Hitung target zoom berdasarkan jarak Euclidean dua telapak tangan (koordinat 0..1)."""
    d = math.hypot(p1[0] - p2[0], p1[1] - p2[1])
    t = (d - ZOOM_DIST_MIN) / max(ZOOM_DIST_MAX - ZOOM_DIST_MIN, 1e-6)
    t = max(0.0, min(1.0, t))
    return ZOOM_MIN + (ZOOM_MAX - ZOOM_MIN) * t


# ----------------------------------------------------------------------------
# THREAD KAMERA
# ----------------------------------------------------------------------------
def camera_loop():
    cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)

    hands = mp_hands.Hands(
        max_num_hands=2,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.6,
    )

    # riwayat posisi X per tangan (berdasarkan landmark telapak tengah #9)
    # dipasangkan secara sederhana berdasarkan kedekatan koordinat agar stabil saat 2 tangan aktif
    tracked_x = []
    trajectories = [deque(), deque()]
    last_swipe_ts = 0.0
    display_swipe = ""
    display_swipe_until = 0.0

    landmark_style = mp_draw.DrawingSpec(color=(80, 120, 255), thickness=3, circle_radius=3)
    connection_style = mp_draw.DrawingSpec(color=(200, 220, 255), thickness=2)

    prev = time.time()
    while shared_data["running"]:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.01)
            continue

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)
        now = time.time()

        centers = []
        if result.multi_hand_landmarks:
            for hl in result.multi_hand_landmarks:
                mp_draw.draw_landmarks(
                    frame, hl, mp_hands.HAND_CONNECTIONS, landmark_style, connection_style
                )
                cx, cy = hl.landmark[9].x, hl.landmark[9].y
                centers.append((cx, cy))

        n_hands = len(centers)
        shared_data["hands_count"] = n_hands

        if n_hands == 0:
            tracked_x = []
            trajectories[0].clear()
            trajectories[1].clear()
            shared_data["hand_pos"] = (0.5, 0.5)
            shared_data["zoom_target"] = 1.0
        elif n_hands == 1:
            c0 = centers[0]
            shared_data["hand_pos"] = c0
            shared_data["zoom_target"] = 1.0

            # cocokkan ke slot trajectory terdekat
            slot = 0
            if tracked_x:
                slot = 0 if abs(c0[0] - tracked_x[0]) <= abs(c0[0] - (tracked_x[1] if len(tracked_x) > 1 else 1e9)) else 1
            tracked_x = [c0[0]]
            trajectories[slot].append((now, c0[0]))
            trajectories[1 - slot].clear()
        else:
            # urutkan kiri ke kanan agar slot 0 & 1 konsisten
            centers_sorted = sorted(centers, key=lambda p: p[0])
            c_left, c_right = centers_sorted[0], centers_sorted[1]
            tracked_x = [c_left[0], c_right[0]]

            shared_data["hand_pos"] = ((c_left[0] + c_right[0]) * 0.5, (c_left[1] + c_right[1]) * 0.5)
            shared_data["zoom_target"] = compute_zoom_from_two_hands(c_left, c_right)

            trajectories[0].append((now, c_left[0]))
            trajectories[1].append((now, c_right[0]))

            # garis penghubung visual zoom dua tangan
            pt1 = (int(c_left[0] * frame.shape[1]), int(c_left[1] * frame.shape[0]))
            pt2 = (int(c_right[0] * frame.shape[1]), int(c_right[1] * frame.shape[0]))
            cv2.line(frame, pt1, pt2, (0, 255, 255), 2)
            mid_pt = ((pt1[0] + pt2[0]) // 2, (pt1[1] + pt2[1]) // 2 - 10)
            cv2.putText(
                frame,
                f"ZOOM {shared_data['zoom_target']:.2f}x",
                mid_pt,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                2,
            )

        # cek swipe jika melewati cooldown
        if n_hands > 0 and (now - last_swipe_ts) >= SWIPE_COOLDOWN_SEC:
            s_dir = 0
            for idx_slot in range(min(2, n_hands)):
                s_dir = detect_swipe(trajectories[idx_slot], now)
                if s_dir != 0:
                    trajectories[idx_slot].clear()
                    break
            if s_dir != 0:
                last_swipe_ts = now
                shared_data["swipe_dir"] = s_dir
                shared_data["swipe_time"] = now
                display_swipe = "SWIPE KANAN >>" if s_dir > 0 else "<< SWIPE KIRI"
                display_swipe_until = now + 0.7

        fps = 1.0 / max(now - prev, 1e-6)
        prev = now
        cv2.putText(
            frame,
            f"HANDS: {n_hands} | ZOOM: {shared_data['zoom_target']:.2f}x | {fps:.0f} FPS",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (0, 255, 0),
            2,
        )
        if now < display_swipe_until and display_swipe:
            cv2.putText(
                frame,
                display_swipe,
                (10, 55),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 180, 0),
                2,
            )

        shared_data["frame"] = frame
        time.sleep(0.01)

    cap.release()
    hands.close()


# ----------------------------------------------------------------------------
# PARTIKEL & MODEL (TULISAN NAMA, HATI, PLANET BUMI)
# ----------------------------------------------------------------------------
rng = np.random.default_rng()


def lerp_colors(c1, c2, n):
    t = rng.random((n, 1))
    return c1 + (c2 - c1) * t


def get_work_area():
    try:
        from ctypes import wintypes
        r = wintypes.RECT()
        ctypes.windll.user32.SystemParametersInfoW(48, 0, ctypes.byref(r), 0)
        return r.left, r.top, r.right, r.bottom
    except Exception:
        return None


def make_writer(width, height):
    folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rekaman")
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, datetime.now().strftime("partikel_%Y%m%d_%H%M%S.mp4"))
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), RECORD_FPS, (width, height))
    return writer, path


def compose_frame(particles_bgr, cam_frame, out_w, out_h):
    img = particles_bgr
    if RECORD_WITH_CAMERA and cam_frame is not None:
        h = particles_bgr.shape[0]
        cam = cv2.resize(cam_frame, (int(cam_frame.shape[1] * h / cam_frame.shape[0]), h))
        img = np.hstack([cam, particles_bgr])
    return np.ascontiguousarray(img[:out_h, :out_w])


def build_scatter():
    local = np.column_stack([
        rng.uniform(-W / 2 * 0.95, W / 2 * 0.95, N),
        rng.uniform(-H / 2 * 0.95, H / 2 * 0.95, N),
        rng.uniform(-300 * S, 300 * S, N),
    ])
    col = lerp_colors(np.array([70, 110, 255], float), np.array([210, 215, 255], float), N)
    return local, col


def build_heart():
    """Model 2: Bentuk hati dari partikel."""
    t = np.linspace(0, 2 * math.pi, 4000)
    hx = 16 * np.sin(t) ** 3
    hy = 13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t)
    sc = HEART_SIZE
    cx, cy = hx * sc, -(hy - 2) * sc
    seg = np.hypot(np.diff(cx), np.diff(cy))
    arc = np.concatenate([[0], np.cumsum(seg)])
    u = rng.uniform(0, arc[-1], N)
    x = np.interp(u, arc, cx) + rng.normal(0, HEART_SIZE * 0.07, N)
    y = np.interp(u, arc, cy) + rng.normal(0, HEART_SIZE * 0.07, N)
    z = rng.normal(0, HEART_SIZE * 0.1, N)
    local = np.column_stack([x, y, z])
    col = lerp_colors(np.array([255, 35, 85], float), np.array([255, 110, 150], float), N)
    return local, col


_earth = {}


def build_earth():
    """Model 3: Planet Bumi (samudra biru, benua hijau/cokelat, dan awan putih)."""
    R = 115.0
    n_surf = int(N * 0.86)
    n_cloud = N - n_surf

    # Fibonacci sphere untuk permukaan Bumi
    i = np.arange(n_surf) + 0.5
    phi = np.arccos(1 - 2 * i / n_surf)       # 0 (kutub utara) .. pi (kutub selatan)
    theta = math.pi * (1 + 5 ** 0.5) * i      # bujur

    # konversi ke koordinat 3D (Y ke atas)
    x = R * np.sin(phi) * np.cos(theta)
    y = R * np.cos(phi)
    z = R * np.sin(phi) * np.sin(theta)
    surf_pts = np.column_stack([x, y, z]) + rng.normal(0, 0.5, (n_surf, 3))

    # pola prosedural benua menggunakan kombinasi gelombang bujur & lintang
    lat = np.cos(phi)  # -1 .. +1
    lon = np.arctan2(z, x)
    continent_field = (
        0.55 * np.sin(lon * 2.2 + 0.5) * np.cos(lat * 2.6)
        + 0.30 * np.cos(lon * 4.5 - lat * 3.2)
        + 0.15 * np.sin(lon * 7.0 + lat * 6.0)
    )

    is_land = continent_field > 0.14
    is_polar = np.abs(lat) > 0.84

    ocean_col = lerp_colors(np.array([20, 95, 220], float), np.array([45, 155, 255], float), n_surf)
    land_col = lerp_colors(np.array([45, 165, 70], float), np.array([150, 130, 65], float), n_surf)
    ice_col = np.tile(np.array([235, 245, 255], float), (n_surf, 1))

    col_surf = ocean_col
    col_surf = np.where(is_land[:, None], land_col, col_surf)
    col_surf = np.where(is_polar[:, None], ice_col, col_surf)
    col_surf = np.clip(col_surf + rng.normal(0, 5, col_surf.shape), 0, 255)

    # lapisan awan sedikit lebih tinggi dari permukaan
    c_i = np.arange(n_cloud) + 0.5
    c_phi = np.arccos(1 - 2 * c_i / n_cloud)
    c_theta = math.pi * (1 + 5 ** 0.5) * c_i
    r_cloud = R * 1.045
    cloud_pts = np.column_stack([
        r_cloud * np.sin(c_phi) * np.cos(c_theta),
        r_cloud * np.cos(c_phi),
        r_cloud * np.sin(c_phi) * np.sin(c_theta),
    ])
    cloud_mask = (
        0.5 * np.sin(c_theta * 3.0 + np.cos(c_phi * 4.0) * 2.0)
        + 0.5 * np.cos(c_phi * 7.0 - c_theta * 2.0)
    ) > 0.25
    cloud_pts = cloud_pts[cloud_mask]
    col_cloud = np.tile(np.array([245, 250, 255], float), (len(cloud_pts), 1))

    _earth["surf"] = surf_pts
    _earth["cloud"] = cloud_pts
    _earth["col_surf"] = col_surf
    _earth["col_cloud"] = col_cloud

    local = np.vstack([surf_pts, cloud_pts])
    col = np.vstack([col_surf, col_cloud])
    # pad jika jumlah partikel hasil cloud_mask sedikit kurang dari N
    if len(local) < N:
        pad_n = N - len(local)
        local = np.vstack([local, surf_pts[:pad_n]])
        col = np.vstack([col, col_surf[:pad_n]])
    elif len(local) > N:
        local = local[:N]
        col = col[:N]
    return local, col


def earth_local(t):
    """Bumi berputar perlahan pada sumbu Y dengan sedikit kemiringan aksial."""
    surf = rotate_y(_earth["surf"], t * 0.45)
    cloud = rotate_y(_earth["cloud"], t * 0.65)  # awan bergerak sedikit lebih cepat
    pts = np.vstack([surf, cloud])
    # kemiringan sumbu Bumi (~23.5 derajat)
    tilt = math.radians(23.5)
    ct, st = math.cos(tilt), math.sin(tilt)
    x2 = pts[:, 0] * ct - pts[:, 1] * st
    y2 = pts[:, 0] * st + pts[:, 1] * ct
    tilted = np.column_stack([x2, y2, pts[:, 2]])
    if len(tilted) < N:
        tilted = np.vstack([tilted, tilted[: N - len(tilted)]])
    elif len(tilted) > N:
        tilted = tilted[:N]
    return tilted


def build_name_text(text, frac, c1, c2):
    """Model 1: Tulisan nama dari partikel."""
    font = pygame.font.SysFont("arialblack", 220)
    surf = font.render(text, True, (255, 255, 255))
    alpha = pygame.surfarray.array_alpha(surf)
    pts = np.argwhere(alpha > 160).astype(float)
    if len(pts) == 0:
        return build_scatter()
    x0, x1 = pts[:, 0].min(), pts[:, 0].max()
    y0, y1 = pts[:, 1].min(), pts[:, 1].max()
    bw, bh = max(x1 - x0, 1.0), max(y1 - y0, 1.0)
    pick = rng.choice(len(pts), N, replace=len(pts) < N)
    xy = pts[pick]
    fit = min((W * frac) / bw, (H * 0.55) / bh)
    local = np.column_stack([
        (xy[:, 0] - (x0 + x1) / 2) * fit,
        (xy[:, 1] - (y0 + y1) / 2) * fit,
        rng.normal(0, 1.5, N),
    ])
    col = lerp_colors(np.array(c1, float), np.array(c2, float), N)
    return local, col


def rotate_y(p, a):
    c, s = math.cos(a), math.sin(a)
    x = p[:, 0] * c + p[:, 2] * s
    z = -p[:, 0] * s + p[:, 2] * c
    return np.column_stack([x, p[:, 1], z])


# ----------------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------------
def main():
    global W, H, S
    pygame.init()
    try:
        dw, dh = pygame.display.get_desktop_sizes()[0]
    except Exception:
        dw, dh = 1366, 768
    wa = get_work_area() or (0, 0, dw, dh - 48)
    px = CAM_W + 40
    W = max(400, wa[2] - px - 16)
    H = max(400, (wa[3] - wa[1]) - 44)
    S = min(W, H) / 620.0
    os.environ["SDL_VIDEO_WINDOW_POS"] = f"{px},{wa[1] + 36}"
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("Particles - Dual Hand + Swipe + Zoom")
    label_font = pygame.font.SysFont("consolas", 18)
    clock = pygame.time.Clock()

    shapes = {
        "scatter": build_scatter(),
        "name": build_name_text(NAME_TEXT, NAME_FRAC, NAME_COLORS[0], NAME_COLORS[1]),
        "heart": build_heart(),
        "earth": build_earth(),
    }

    threading.Thread(target=camera_loop, daemon=True).start()

    cv2.namedWindow("Hand Sensor Monitor", cv2.WINDOW_AUTOSIZE)
    cv2.moveWindow("Hand Sensor Monitor", 20, 60)

    model_idx = 0
    current_model = MODELS[model_idx]
    last_handled_swipe_time = 0.0

    pos = rng.uniform(-300, 300, (N, 3))
    vel = np.zeros((N, 3))
    cur_col = shapes[current_model][1].copy()
    angle = 0.0
    zoom_cur = 1.0
    off = np.zeros(2)
    scatter_local = shapes["scatter"][0].copy()

    writer, rec_start, rec_written = None, 0.0, 0
    while shared_data["running"]:
        toggle_rec = False
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                shared_data["running"] = False
            if e.type == pygame.KEYDOWN and e.key in (pygame.K_ESCAPE, pygame.K_q):
                shared_data["running"] = False
            if e.type == pygame.KEYDOWN and e.key == pygame.K_r:
                toggle_rec = True
            # shortcut keyboard opsional untuk uji ganti model
            if e.type == pygame.KEYDOWN and e.key == pygame.K_LEFT:
                model_idx = (model_idx - 1) % len(MODELS)
            if e.type == pygame.KEYDOWN and e.key == pygame.K_RIGHT:
                model_idx = (model_idx + 1) % len(MODELS)

        frame = shared_data["frame"]
        if frame is not None:
            cv2.imshow("Hand Sensor Monitor", frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            shared_data["running"] = False
        if key == ord("r"):
            toggle_rec = True

        # proses event swipe dari kamera
        s_time = shared_data["swipe_time"]
        s_dir = shared_data["swipe_dir"]
        if s_time > last_handled_swipe_time and s_dir != 0:
            last_handled_swipe_time = s_time
            model_idx = (model_idx + s_dir) % len(MODELS)

        hands_count = shared_data["hands_count"]
        active_mode = MODELS[model_idx] if hands_count > 0 else "scatter"
        current_model = active_mode
        is_scatter = (active_mode == "scatter")

        local, tcol = shapes[active_mode]
        if is_scatter:
            scatter_local += rng.normal(0, 0.8, scatter_local.shape)
            local = scatter_local

        # interpolasi zoom halus dari jarak dua tangan
        zoom_cur += (shared_data["zoom_target"] - zoom_cur) * 0.12

        # posisi bentuk mengikuti tangan
        hx, hy = shared_data["hand_pos"]
        want = np.array([(hx - 0.5) * W * 0.85, (hy - 0.5) * H * 0.85])
        if is_scatter:
            want[:] = 0
        if active_mode == "name":
            lim = max(0.0, (1 - NAME_FRAC) / 2 * W - 20)
            want[0] = np.clip(want[0], -lim, lim)
            want[1] = np.clip(want[1], -0.2 * H, 0.2 * H)
        off += (want - off) * 0.08

        is_heart = (active_mode == "heart")
        angle += 0.02 if is_heart else 0.012
        if active_mode == "name":
            a = 0.0
        elif is_heart and not HEART_SPIN:
            a = 0.55 * math.sin(time.time() * 1.5)
        else:
            a = angle

        if active_mode == "earth":
            local = earth_local(time.time())

        target = rotate_y(local, a)
        if not is_scatter and active_mode != "name":
            target *= S
        target *= zoom_cur
        if is_heart:
            target *= 1.0 + 0.06 * math.sin(time.time() * 6)

        target[:, 0] += off[0]
        target[:, 1] += off[1]

        # fisika partikel
        if active_mode == "name":
            pull, damp, noise = 0.16, 0.76, 0.05
        elif active_mode == "earth":
            pull, damp, noise = 0.22, 0.68, 0.03
        elif is_heart:
            pull, damp, noise = 0.20, 0.70, 0.02
        else:
            pull, damp, noise = 0.015, 0.86, 0.45

        vel += (target - pos) * pull
        vel *= damp
        vel += rng.normal(0, noise, vel.shape)
        pos += vel
        cur_col += (tcol - cur_col) * 0.07

        # proyeksi 3D -> 2D
        f = 650.0 * S
        scale = f / np.clip(f + pos[:, 2], 100 * S, None)
        sx = (W / 2 + pos[:, 0] * scale).astype(int)
        sy = (H / 2 + pos[:, 1] * scale).astype(int)
        bright = np.clip(scale, 0.45, 1.35)[:, None]
        if active_mode == "earth":
            bright = np.clip(0.98 - 0.48 * pos[:, 2] / (160 * S * max(zoom_cur, 0.5)), 0.35, 1.25)[:, None]
        colors = np.clip(cur_col * bright, 0, 255).astype(np.uint8)

        buf = np.zeros((W, H, 3), dtype=np.uint8)
        ps = 3 if (S >= 1.3 and active_mode in ("name", "scatter")) else 2
        ok = (sx >= 0) & (sx < W - ps) & (sy >= 0) & (sy < H - ps)
        zz = pos[:, 2][ok]
        order = np.argsort(-zz)
        sx, sy, colors = sx[ok][order], sy[ok][order], colors[ok][order]

        if is_heart:
            gc = (colors * 0.30).astype(np.uint8)
            for dx in range(-2, 4):
                for dy in range(-2, 4):
                    buf[np.clip(sx + dx, 0, W - 1), np.clip(sy + dy, 0, H - 1)] = gc

        for dx in range(ps):
            for dy in range(ps):
                buf[sx + dx, sy + dy] = colors

        screen.fill((0, 0, 0))
        screen.blit(pygame.surfarray.make_surface(buf), (0, 0))
        hud_text = f"Model: {MODEL_LABELS.get(current_model, current_model)} | Hands: {hands_count} | Zoom: {zoom_cur:.2f}x"
        screen.blit(label_font.render(hud_text, True, (0, 255, 0)), (10, 8))

        # rekam video (tekan R)
        if toggle_rec:
            if writer is None:
                cam_w = int(CAM_W * H / CAM_H) if RECORD_WITH_CAMERA else 0
                out_w, out_h = (cam_w + W) // 2 * 2, H // 2 * 2
                writer, rec_path = make_writer(out_w, out_h)
                rec_start, rec_written = time.time(), 0
                print("[REC] Mulai merekam ->", rec_path)
            else:
                writer.release()
                writer = None
                print("[REC] Selesai. Video tersimpan di:", rec_path)
        if writer is not None:
            expected = int((time.time() - rec_start) * RECORD_FPS) + 1
            frame_img = compose_frame(
                cv2.cvtColor(np.ascontiguousarray(buf.transpose(1, 0, 2)), cv2.COLOR_RGB2BGR),
                shared_data["frame"], out_w, out_h,
            )
            for _ in range(min(3, max(0, expected - rec_written))):
                writer.write(frame_img)
                rec_written += 1
            secs = int(time.time() - rec_start)
            pygame.draw.circle(screen, (255, 40, 40), (W - 110, 18), 7)
            screen.blit(label_font.render(f"REC {secs // 60:02d}:{secs % 60:02d}", True, (255, 80, 80)), (W - 95, 8))

        pygame.display.flip()

        if RENDER_IN_OPENCV:
            img = cv2.cvtColor(np.ascontiguousarray(buf.transpose(1, 0, 2)), cv2.COLOR_RGB2BGR)
            cv2.imshow("Particles", img)
        clock.tick(60)

    if writer is not None:
        writer.release()
    pygame.quit()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()