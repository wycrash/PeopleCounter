"""Object detection and classification on an RTSP stream.

yolo11n is the nano YOLO11 model: it draws boxes and labels the class
(person, car ). Inference runs on CPU at 320px so it stays usable
on an Intel Mac.
"""

import argparse
import os
import shutil
import subprocess
import threading
import time
from urllib.parse import urlsplit

# Before importing OpenCV: TCP transport and minimal RTSP buffering.
os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
    "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay",
)

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

FONT_CANDIDATES = (
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/Library/Fonts/Arial Unicode.ttf",
)

DEFAULT_RTSP = ""
DEFAULT_PUBLISH = "" 
DEFAULT_MODEL = "yolo11n.pt"

# False — do not open a local window; frames go to RTSP only.
SHOW_WINDOW = True
# "horizontal" — line across the frame, "vertical" — line from top to bottom.
LINE_ORIENTATION = "vertical"
# Fraction of the frame, from 0 to 1.
# Horizontal line: 0 is the top, 1 is the bottom. 0.67 is the lower-third boundary.
# Vertical line: 0 is the left edge, 1 is the right edge.
LINE_POSITION = 0.6
# Horizontal line: True means down is "in" and up is "out".
# Vertical line: True means right is "in" and left is "out".
ENTER_DOWNWARD = True


class LatestFrame:
    """Reads the stream in the background and keeps only the latest frame.

    CPU inference is slower than the camera FPS. Reading frames in the
    same loop lets OpenCV build a buffer and the picture falls behind.
    """

    def __init__(self, url: str) -> None:
        self.url = url
        self.cap = open_capture(url)
        self.lock = threading.Lock()
        self.frame = None
        self.stopped = False
        self.connected = self.cap.isOpened()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self) -> None:
        fails = 0
        while not self.stopped:
            ok, frame = self.cap.read()
            if not ok or frame is None:
                fails += 1
                self.connected = False
                if fails >= 50:
                    print("Stream dropped, reconnecting...")
                    self.cap.release()
                    time.sleep(1)
                    self.cap = open_capture(self.url)
                    fails = 0
                continue
            fails = 0
            self.connected = True
            with self.lock:
                self.frame = frame

    def read(self):
        with self.lock:
            if self.frame is None:
                return None
            return self.frame.copy()

    def release(self) -> None:
        self.stopped = True
        self.thread.join(timeout=2)
        self.cap.release()


def open_capture(url: str) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


class AnnotatedPublisher:
    """Sends annotated frames to RTSP through ffmpeg.

    Tries VideoToolbox first (hardware H.264 on Mac). If that encoder
    does not start, falls back once to libx264 ultrafast.
    """

    def __init__(self, url: str, fps: int) -> None:
        self.url = url
        self.fps = max(1, fps)
        self.proc: subprocess.Popen | None = None
        self.size: tuple[int, int] | None = None
        self.encoder = "h264_videotoolbox"
        self.sent = 0
        self.started_once = False
        self.last_start = 0.0
        self._latest: np.ndarray | None = None
        self._lock = threading.Lock()
        self._proc_lock = threading.Lock()
        self._wake = threading.Event()
        self._stopped = False
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def write(self, frame: np.ndarray) -> None:
        with self._lock:
            self._latest = frame
        self._wake.set()

    def _loop(self) -> None:
        while not self._stopped:
            if not self._wake.wait(0.5):
                continue
            self._wake.clear()
            with self._lock:
                frame = self._latest
                self._latest = None
            if frame is None or self._stopped:
                continue
            self._send(frame)

    def _send(self, frame: np.ndarray) -> None:
        frame = _even_frame(frame)
        height, width = frame.shape[:2]
        if self.size != (width, height):
            self._stop()
            self.size = (width, height)
        if self.proc is None or self.proc.poll() is not None:
            failed_immediately = (
                self.started_once
                and self.sent == 0
                and self.encoder == "h264_videotoolbox"
            )
            if not failed_immediately and time.time() - self.last_start < 2:
                return
            if failed_immediately:
                print("VideoToolbox did not start, encoding with libx264.")
                self.encoder = "libx264"
            self._start(width, height)
        proc = self.proc
        if proc is None or proc.poll() is not None or proc.stdin is None:
            return
        try:
            proc.stdin.write(frame.tobytes())
            self.sent += 1
        except (BrokenPipeError, OSError, ValueError):
            self._stop()

    def close(self) -> None:
        self._stopped = True
        self._wake.set()
        with self._proc_lock:
            proc = self.proc
            self.proc = None
        if proc is not None:
            proc.kill()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                pass
        self._thread.join(timeout=2)

    def _start(self, width: int, height: int) -> None:
        self._stop()
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            print("ffmpeg not found, RTSP publish skipped.")
            self.last_start = time.time()
            return
        command = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "warning",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(self.fps),
            "-i",
            "pipe:0",
            "-an",
            *self._encoder_args(),
            "-f",
            "rtsp",
            "-rtsp_transport",
            "tcp",
            "-timeout",
            "5000000",
            "-muxdelay",
            "0",
            "-muxpreload",
            "0",
            self.url,
        ]
        self.last_start = time.time()
        self.started_once = True
        self.sent = 0
        proc = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        with self._proc_lock:
            if self._stopped:
                proc.kill()
                proc.wait(timeout=2)
                return
            self.proc = proc
        threading.Thread(target=_drain_ffmpeg, args=(proc,), daemon=True).start()
        print(
            f"Publishing {width}x{height} @ {self.fps} fps -> "
            f"{_public_url(self.url)} ({self.encoder})"
        )

    def _encoder_args(self) -> list[str]:
        if self.encoder == "h264_videotoolbox":
            return [
                "-c:v",
                "h264_videotoolbox",
                "-profile:v",
                "baseline",
                "-b:v",
                "2M",
                "-allow_sw",
                "1",
                "-realtime",
                "1",
                "-prio_speed",
                "1",
                "-pix_fmt",
                "yuv420p",
                "-g",
                str(self.fps * 2),
            ]
        return [
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-tune",
            "zerolatency",
            "-pix_fmt",
            "yuv420p",
            "-g",
            str(self.fps),
            "-bf",
            "0",
            "-x264-params",
            "repeat-headers=1:scenecut=0",
        ]

    def _stop(self) -> None:
        with self._proc_lock:
            proc = self.proc
            self.proc = None
        if proc is None:
            return
        if proc.stdin is not None:
            try:
                proc.stdin.close()
            except OSError:
                pass
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=2)


def _even_frame(frame: np.ndarray) -> np.ndarray:
    height, width = frame.shape[:2]
    even_h, even_w = height - (height % 2), width - (width % 2)
    if (even_h, even_w) != (height, width):
        frame = frame[:even_h, :even_w]
    return np.ascontiguousarray(frame)


def _public_url(url: str) -> str:
    parts = urlsplit(url)
    host = parts.hostname or ""
    if parts.port:
        host = f"{host}:{parts.port}"
    return f"{parts.scheme}://{host}{parts.path}"


def _drain_ffmpeg(proc: subprocess.Popen) -> None:
    if proc.stderr is None:
        return
    for raw in proc.stderr:
        line = raw.decode("utf-8", "replace").rstrip()
        if line:
            print("ffmpeg:", line)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Object classification on RTSP (YOLO11 nano, CPU)"
    )
    parser.add_argument("--source", default=DEFAULT_RTSP, help="RTSP URL")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="YOLO weights file")
    parser.add_argument(
        "--imgsz",
        type=int,
        default=320,
        help="Input size. Smaller is faster on CPU",
    )
    parser.add_argument("--conf", type=float, default=0.35, help="Confidence threshold")
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--publish",
        default=DEFAULT_PUBLISH,
        help="Where to send the annotated RTSP stream. Empty string disables publish",
    )
    parser.add_argument(
        "--publish-fps",
        type=int,
        default=12,
        help="Frame rate of the published stream",
    )
    return parser.parse_args()


def load_font(size: int = 22) -> ImageFont.ImageFont:
    for path in FONT_CANDIDATES:
        if os.path.isfile(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def draw_text(
    frame_bgr: np.ndarray,
    text: str,
    font: ImageFont.ImageFont,
    x: int = 8,
    y: int = 8,
    color: tuple[int, int, int] = (0, 255, 0),
) -> None:
    """Draws text with a system font. cv2.putText only supports Latin characters."""
    probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    left, top, right, bottom = probe.textbbox((0, 0), text, font=font)
    pad = 6
    width = right - left + pad * 2
    height = bottom - top + pad * 2
    overlay = Image.new("RGB", (width, height), (0, 0, 0))
    ImageDraw.Draw(overlay).text(
        (pad - left, pad - top),
        text,
        font=font,
        fill=color,
    )
    patch = cv2.cvtColor(np.asarray(overlay), cv2.COLOR_RGB2BGR)
    frame_h, frame_w = frame_bgr.shape[:2]
    x = max(0, min(x, frame_w - 1))
    y = max(0, min(y, frame_h - 1))
    h = min(patch.shape[0], frame_h - y)
    w = min(patch.shape[1], frame_w - x)
    if h <= 0 or w <= 0:
        return
    frame_bgr[y : y + h, x : x + w] = patch[:h, :w]


class PersonLineCounter:
    """Counts people whose box center crosses the line.

    The side is stored only outside a band around the line, so a box
    jittering on the line itself does not increment the counter.
    """

    def __init__(self, enter_positive: bool = True) -> None:
        self.enter_positive = enter_positive
        self.side: dict[int, int] = {}
        self.seen_at: dict[int, int] = {}
        self.frame_index = 0
        self.arrived = 0
        self.left = 0

    def update(
        self,
        people: list[tuple[int, float]],
        line_y: float,
        margin: float,
    ) -> None:
        self.frame_index += 1
        for track_id, center_y in people:
            if center_y < line_y - margin:
                side = -1
            elif center_y > line_y + margin:
                side = 1
            else:
                self.seen_at[track_id] = self.frame_index
                continue
            previous = self.side.get(track_id)
            self.side[track_id] = side
            self.seen_at[track_id] = self.frame_index
            if previous is None or previous == side:
                continue
            moved_positive = previous < 0 and side > 0
            if moved_positive == self.enter_positive:
                self.arrived += 1
            else:
                self.left += 1
        stale = [
            track_id
            for track_id, seen in self.seen_at.items()
            if self.frame_index - seen > 90
        ]
        for track_id in stale:
            self.seen_at.pop(track_id, None)
            self.side.pop(track_id, None)


def person_centers(result, orientation: str) -> list[tuple[int, float]]:
    boxes = result.boxes
    if boxes is None or boxes.id is None or len(boxes) == 0:
        return []
    vertical = orientation == "vertical"
    people = []
    for track_id, cls_id, xyxy in zip(
        boxes.id.int().tolist(),
        boxes.cls.int().tolist(),
        boxes.xyxy.tolist(),
    ):
        if result.names[int(cls_id)] != "person":
            continue
        if vertical:
            coordinate = (xyxy[0] + xyxy[2]) / 2
        else:
            coordinate = (xyxy[1] + xyxy[3]) / 2
        people.append((int(track_id), coordinate))
    return people


def line_geometry(frame_bgr: np.ndarray) -> tuple[int, int]:
    height, width = frame_bgr.shape[:2]
    position = min(1.0, max(0.0, LINE_POSITION))
    if LINE_ORIENTATION == "vertical":
        coordinate = int(round(width * position))
        coordinate = min(max(coordinate, 1), width - 2)
        margin = max(8, int(width * 0.02))
    else:
        coordinate = int(round(height * position))
        coordinate = min(max(coordinate, 1), height - 2)
        margin = max(8, int(height * 0.02))
    return coordinate, margin


def draw_count_line(frame_bgr: np.ndarray, coordinate: int) -> None:
    height, width = frame_bgr.shape[:2]
    if LINE_ORIENTATION == "vertical":
        cv2.line(frame_bgr, (coordinate, 0), (coordinate, height), (0, 200, 255), 2)
    else:
        cv2.line(frame_bgr, (0, coordinate), (width, coordinate), (0, 200, 255), 2)


def line_caption() -> str:
    if LINE_ORIENTATION == "vertical":
        if ENTER_DOWNWARD:
            return "in >    out <"
        return "in <    out >"
    if ENTER_DOWNWARD:
        return "in v    out ˆ" 
    return "in ˆ    out v"


def line_caption_origin(frame_bgr: np.ndarray, coordinate: int) -> tuple[int, int]:
    height, width = frame_bgr.shape[:2]
    if LINE_ORIENTATION == "vertical":
        x = 8 if coordinate > width * 0.55 else coordinate + 8
        return x, 48
    return 8, max(0, coordinate - 40)


def format_detections(result) -> str:
    if result.boxes is None or len(result.boxes) == 0:
        return ""
    parts = []
    for box in result.boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        parts.append(f"{result.names[cls_id]} {conf:.2f}")
    return ", ".join(parts)


def main() -> None:
    args = parse_args()
    if LINE_ORIENTATION not in ("horizontal", "vertical"):
        raise SystemExit('LINE_ORIENTATION: use "horizontal" or "vertical".')
    if not 0.0 <= LINE_POSITION <= 1.0:
        raise SystemExit("LINE_POSITION: use a number from 0 to 1.")
    print(f"Model: {args.model} | device={args.device} | imgsz={args.imgsz}")
    print(f"Line: {LINE_ORIENTATION}, position {LINE_POSITION:.2f}")
    print("The first run downloads the weights (~5 MB) if they are not present.")
    model = YOLO(args.model)

    reader = LatestFrame(args.source)
    deadline = time.time() + 15
    while reader.read() is None and time.time() < deadline:
        time.sleep(0.2)
    if reader.read() is None:
        reader.release()
        raise SystemExit(
            "Could not open RTSP within 15 seconds. "
            "Check that the camera is on the network and the login is correct."
        )

    if SHOW_WINDOW:
        print("Stream open. Window cam open. Press q to quit.")
    else:
        print("Stream open. Local window is off (SHOW_WINDOW = False). Quit with Ctrl+C.")
    publisher = AnnotatedPublisher(args.publish, args.publish_fps) if args.publish else None
    font = load_font()
    counter = PersonLineCounter(ENTER_DOWNWARD)
    last_printed = ""
    last_counts = ""
    window = "cam"
    try:
        while True:
            frame = reader.read()
            if frame is None:
                time.sleep(0.05)
                continue

            started = time.perf_counter()
            result = model.track(
                frame,
                persist=True,
                device=args.device,
                imgsz=args.imgsz,
                conf=args.conf,
                verbose=False,
            )[0]
            elapsed_ms = (time.perf_counter() - started) * 1000

            annotated = result.plot()
            line_at, margin = line_geometry(annotated)
            counter.update(person_centers(result, LINE_ORIENTATION), line_at, margin)
            draw_count_line(annotated, line_at)

            detected = format_detections(result)
            counts = f"in {counter.arrived}   out {counter.left}"
            status = detected if detected else "no objects"
            draw_text(annotated, f"{counts}   |   {status}   |   {elapsed_ms:.0f} ms", font)
            caption_x, caption_y = line_caption_origin(annotated, line_at)
            draw_text(
                annotated,
                line_caption(),
                font,
                x=caption_x,
                y=caption_y,
                color=(255, 210, 0),
            )
            if publisher is not None:
                publisher.write(annotated)
            if SHOW_WINDOW:
                cv2.imshow(window, annotated)

            if detected != last_printed:
                print(detected or "no objects")
                last_printed = detected
            if counts != last_counts:
                print(counts)
                last_counts = counts

            if SHOW_WINDOW and cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        if publisher is not None:
            publisher.close()
        reader.release()
        if SHOW_WINDOW:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
