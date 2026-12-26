import cv2
import numpy as np
import pygame

VIDEO = "video_20261226_184822.mp4"   # अपना वीडियो फ़ाइल नाम यहाँ रखें
COLS = 110
FONT_SIZE = 11
BG = (5, 7, 12)            # dark navy background
INK = (180, 220, 255)      # warm skin-tone characters
INTRO = 1.8                # seconds for the 'draw-in' effect
RAMP = " .:-=+*#%@"        # dark -> bright
HIDE_BLACKOUTS = True      # hold last frame during black flash
HOLD_LAST_FRAME = True


def find_box(path: str):
    cap = cv2.VideoCapture(path)
    x0 = y0 = None
    x1 = y1 = 0
    frame_w = frame_h = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_h, frame_w = frame.shape[:2]
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        ys, xs = np.where(g > 12)
        if len(xs) > 0 and len(ys) > 0:
            nx0, nx1 = int(xs.min()), int(xs.max()) + 1
            ny0, ny1 = int(ys.min()), int(ys.max()) + 1
            x0 = nx0 if x0 is None else min(x0, nx0)
            y0 = ny0 if y0 is None else min(y0, ny0)
            x1 = max(x1, nx1)
            y1 = max(y1, ny1)

    cap.release()

    if x0 is None or x1 <= x0 or y1 <= y0:
        return 0, frame_h, 0, frame_w
    return y0, y1, x0, x1


def load_frames(path: str):
    y0, y1, x0, x1 = find_box(path)
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0

    crop_w = max(1, x1 - x0)
    crop_h = max(1, y1 - y0)
    rows = max(10, int(COLS * (crop_h / crop_w) * 0.55))

    raw = []
    bright = []

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        crop = frame[y0:y1, x0:x1]
        g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        bright.append(float(g.mean()))
        small = cv2.resize(g, (COLS, rows), interpolation=cv2.INTER_AREA)
        raw.append(small.astype(np.float32))

    cap.release()
    if not raw:
        raise RuntimeError("वीडियो से कोई फ़्रेम नहीं पढ़ा जा सका।")

    dark = [r for r, m in zip(raw, bright) if m < 6.4]
    if dark:
        stack_ref = np.stack(dark, axis=0)
        lo, hi = np.percentile(stack_ref, 1), np.percentile(stack_ref, 98)
    else:
        stack_all = np.stack(raw, axis=0)
        lo, hi = np.percentile(stack_all, 1), np.percentile(stack_all, 98)

    denom = max(1e-6, hi - lo)
    frames = []
    last = None

    for r, m in zip(raw, bright):
        is_dark = m < 6.4
        if is_dark and HIDE_BLACKOUTS and last is not None:
            frames.append(last)
            continue

        norm = np.clip((r - lo) / denom, 0.0, 1.0)
        idx = np.clip((norm * (len(RAMP) - 1)).astype(np.int32), 0, len(RAMP) - 1)
        grid = idx.tolist()
        frames.append(grid)
        if not is_dark:
            last = grid

    return frames, fps, rows


def main():
    frames, fps, rows = load_frames(VIDEO)

    pygame.init()
    font = pygame.font.SysFont("consolas,dejavusansmono", FONT_SIZE)
    char_w, char_h = font.size("#")

    screen = pygame.display.set_mode((COLS * char_w, rows * char_h))
    pygame.display.set_caption("ASCII Eyes")

    glyphs = [font.render(ch, True, INK) for ch in RAMP]

    rng = np.random.default_rng(7)
    appear = rng.uniform(0.0, INTRO, size=(rows, COLS)).tolist()

    clock = pygame.time.Clock()
    start_ticks = pygame.time.get_ticks()
    running = True

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

        elapsed = (pygame.time.get_ticks() - start_ticks) / 1000.0
        frame_idx = int(elapsed * fps)

        if frame_idx >= len(frames):
            frame_idx = len(frames) - 1 if HOLD_LAST_FRAME else 0

        grid = frames[frame_idx]
        screen.fill(BG)

        for r in range(rows):
            row_vals = grid[r]
            row_app = appear[r]
            y = r * char_h
            for c in range(COLS):
                if elapsed >= row_app[c]:
                    screen.blit(glyphs[row_vals[c]], (c * char_w, y))

        pygame.display.flip()
        clock.tick(fps)

    pygame.quit()


if __name__ == "__main__":
    main()
