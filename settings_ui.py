from __future__ import annotations

import json
import queue
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
PROCESSOR = SCRIPT_DIR / "piano_key_visualizer.py"


class FramePreview:
    def __init__(self, label: ttk.Label) -> None:
        self.label = label
        self.image: tk.PhotoImage | None = None
        self.frame = None
        self.label.bind("<Configure>", self._on_resize)

    def show(self, frame) -> None:
        self.frame = frame
        self._render()

    def _on_resize(self, _event) -> None:
        if self.frame is not None:
            self._render()

    def _render(self) -> None:
        if self.frame is None:
            return
        frame = self.frame
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        max_w = max(640, self.label.winfo_width() - 8)
        max_h = max(360, self.label.winfo_height() - 8)
        scale = min(max_w / max(1, w), max_h / max(1, h), 1.0)
        if scale < 1.0:
            rgb = cv2.resize(rgb, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
            h, w = rgb.shape[:2]
        header = f"P6 {w} {h} 255\n".encode("ascii")
        self.image = tk.PhotoImage(data=header + rgb.tobytes(), format="PPM")
        self.label.configure(image=self.image)


class SettingsApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Piano Key Visualizer Settings")
        self.root.geometry("1080x820")
        self.root.minsize(960, 720)

        self.video_path = tk.StringVar()
        self.audio_path = tk.StringVar()
        self.output_path = tk.StringVar(value=str(SCRIPT_DIR / "output" / "annotated_piano.mp4"))
        self.events_path = tk.StringVar(value=str(SCRIPT_DIR / "output" / "key_events.csv"))
        self.debug_video_path = tk.StringVar(value=str(SCRIPT_DIR / "output" / "debug" / "pipeline_debug.mp4"))
        self.calibration_path = tk.StringVar(value=str(SCRIPT_DIR / "calibration.json"))
        self.use_calibration = tk.BooleanVar(value=True)
        self.use_audio_filter = tk.BooleanVar(value=False)
        self.debug_current_frame = tk.BooleanVar(value=True)
        self.save_debug_video = tk.BooleanVar(value=False)
        self.preview_mode = tk.StringVar(value="Full frame")

        self.left_note = tk.StringVar(value="C3")
        self.white_keys = tk.IntVar(value=52)
        self.baseline_start_frame = tk.IntVar(value=0)
        self.baseline_frames = tk.IntVar(value=25)
        self.baseline_stride = tk.IntVar(value=1)
        self.debug_frame = tk.IntVar(value=0)

        self.change_mode = tk.StringVar(value="darken")
        self.black_change_mode = tk.StringVar(value="brighten")
        self.hand_mask_source = tk.StringVar(value="anchored")
        self.diff_threshold = tk.DoubleVar(value=22.0)
        self.black_diff_threshold = tk.DoubleVar(value=18.0)
        self.pressed_ratio_threshold = tk.DoubleVar(value=0.11)
        self.black_pressed_ratio_threshold = tk.DoubleVar(value=0.07)
        self.min_score = tk.DoubleVar(value=0.35)
        self.black_min_score = tk.DoubleVar(value=0.28)
        self.detect_y_start = tk.DoubleVar(value=0.32)
        self.detect_y_end = tk.DoubleVar(value=0.95)
        self.white_contact_gate = tk.BooleanVar(value=True)
        self.white_contact_band = tk.IntVar(value=28)
        self.key_x_margin = tk.DoubleVar(value=0.18)
        self.black_key_x_margin = tk.DoubleVar(value=0.08)
        self.peak_margin = tk.DoubleVar(value=0.06)
        self.black_peak_margin = tk.DoubleVar(value=0.02)
        self.plateau_max_keys = tk.IntVar(value=4)
        self.white_plateau_max_keys = tk.IntVar(value=2)
        self.black_plateau_max_keys = tk.IntVar(value=4)
        self.hand_min_area = tk.IntVar(value=550)
        self.hand_dilate_iterations = tk.IntVar(value=2)
        self.hand_key_overlap_threshold = tk.DoubleVar(value=0.015)
        self.hand_black_anchor_iterations = tk.IntVar(value=5)
        self.audio_filter_mode = tk.StringVar(value="combo")
        self.audio_offset = tk.DoubleVar(value=0.0)
        self.audio_chroma_threshold = tk.DoubleVar(value=0.18)
        self.audio_onset_gate = tk.BooleanVar(value=False)
        self.audio_onset_tolerance = tk.DoubleVar(value=0.08)
        self.audio_max_notes = tk.IntVar(value=8)
        self.audio_max_candidates = tk.IntVar(value=10)
        self.audio_max_combo_size = tk.IntVar(value=5)
        self.audio_weight = tk.DoubleVar(value=0.72)
        self.audio_sample_rate = tk.IntVar(value=22050)
        self.audio_hop_length = tk.IntVar(value=512)

        self.cap: cv2.VideoCapture | None = None
        self.total_frames = 0
        self.fps = 30.0
        self.current_frame = tk.IntVar(value=0)
        self.running = False
        self.updating_slider = False
        self.log_queue: queue.Queue[str] = queue.Queue()

        self._build_ui()
        self.load_calibration_defaults()
        self.root.after(100, self._poll_log)

    def _build_ui(self) -> None:
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(1, weight=1)

        files = ttk.LabelFrame(self.root, text="Files", padding=10)
        files.grid(row=0, column=0, sticky="ew", padx=12, pady=(12, 6))
        files.columnconfigure(1, weight=1)
        self._path_row(files, 0, "Video", self.video_path, self.choose_video)
        self._path_row(files, 1, "Audio optional", self.audio_path, lambda: self.choose_open(self.audio_path, "Audio", "*.wav *.mp3 *.m4a *.aac *.flac *.ogg *.mp4"))
        self._path_row(files, 2, "Output", self.output_path, lambda: self.choose_save(self.output_path, "MP4", "*.mp4"))
        self._path_row(files, 3, "Events CSV", self.events_path, lambda: self.choose_save(self.events_path, "CSV", "*.csv"))
        self._path_row(files, 4, "Debug video", self.debug_video_path, lambda: self.choose_save(self.debug_video_path, "MP4", "*.mp4"))
        self._path_row(files, 5, "Calibration", self.calibration_path, self.choose_calibration)

        main = ttk.Frame(self.root, padding=(12, 6))
        main.grid(row=1, column=0, sticky="nsew")
        main.columnconfigure(0, weight=3)
        main.columnconfigure(1, weight=2)
        main.rowconfigure(0, weight=1)

        preview_box = ttk.LabelFrame(main, text="Frame Picker", padding=10)
        preview_box.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        preview_box.columnconfigure(0, weight=1)
        preview_box.rowconfigure(0, weight=1)
        self.preview_label = ttk.Label(preview_box, anchor="center")
        self.preview_label.grid(row=0, column=0, sticky="nsew")
        self.preview = FramePreview(self.preview_label)

        self.slider = ttk.Scale(preview_box, from_=0, to=0, orient="horizontal", command=self.on_slider)
        self.slider.grid(row=1, column=0, sticky="ew", pady=(10, 4))

        controls = ttk.Frame(preview_box)
        controls.grid(row=2, column=0, sticky="ew")
        for col in range(8):
            controls.columnconfigure(col, weight=1)
        ttk.Button(controls, text="<< 10", command=lambda: self.move_frame(-10)).grid(row=0, column=0, sticky="ew", padx=2)
        ttk.Button(controls, text="< 1", command=lambda: self.move_frame(-1)).grid(row=0, column=1, sticky="ew", padx=2)
        ttk.Button(controls, text="1 >", command=lambda: self.move_frame(1)).grid(row=0, column=2, sticky="ew", padx=2)
        ttk.Button(controls, text="10 >>", command=lambda: self.move_frame(10)).grid(row=0, column=3, sticky="ew", padx=2)
        ttk.Button(controls, text="Baseline + Corners", command=self.set_baseline_from_current).grid(row=0, column=4, sticky="ew", padx=2)
        ttk.Button(controls, text="Set Debug", command=self.set_debug_from_current).grid(row=0, column=5, sticky="ew", padx=2)
        self.frame_label = ttk.Label(controls, text="Frame 0 / 0")
        self.frame_label.grid(row=0, column=6, columnspan=2, sticky="e", padx=6)

        view_row = ttk.Frame(preview_box)
        view_row.grid(row=3, column=0, sticky="ew", pady=(8, 0))
        view_row.columnconfigure(1, weight=1)
        ttk.Label(view_row, text="Preview").grid(row=0, column=0, sticky="w", padx=(0, 6))
        ttk.Combobox(
            view_row,
            textvariable=self.preview_mode,
            values=["Warped keyboard", "Full frame"],
            state="readonly",
        ).grid(row=0, column=1, sticky="ew")
        self.preview_mode.trace_add("write", lambda *_args: self.show_frame(self.current_frame.get()))

        settings_panel = ttk.Frame(main)
        settings_panel.grid(row=0, column=1, sticky="nsew")
        settings_panel.columnconfigure(0, weight=1)
        settings_panel.rowconfigure(0, weight=1)

        settings_box = ttk.LabelFrame(settings_panel, text="Settings", padding=0)
        settings_box.grid(row=0, column=0, sticky="nsew")
        settings_box.columnconfigure(0, weight=1)
        settings_box.rowconfigure(0, weight=1)

        settings_canvas = tk.Canvas(settings_box, highlightthickness=0)
        settings_scrollbar = ttk.Scrollbar(settings_box, orient="vertical", command=settings_canvas.yview)
        settings_canvas.configure(yscrollcommand=settings_scrollbar.set)
        settings_canvas.grid(row=0, column=0, sticky="nsew")
        settings_scrollbar.grid(row=0, column=1, sticky="ns")

        settings = ttk.Frame(settings_canvas, padding=10)
        settings_window = settings_canvas.create_window((0, 0), window=settings, anchor="nw")
        settings_canvas.bind(
            "<Configure>",
            lambda event: settings_canvas.itemconfigure(settings_window, width=event.width),
        )
        settings.bind(
            "<Configure>",
            lambda _event: settings_canvas.configure(scrollregion=settings_canvas.bbox("all")),
        )
        settings_canvas.bind(
            "<Enter>",
            lambda _event: settings_canvas.bind_all(
                "<MouseWheel>",
                lambda event: settings_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units"),
            ),
        )
        settings_canvas.bind("<Leave>", lambda _event: settings_canvas.unbind_all("<MouseWheel>"))
        settings.columnconfigure(1, weight=1)

        ttk.Label(settings, text="Preset").grid(row=0, column=0, sticky="w", pady=3)
        preset_row = ttk.Frame(settings)
        preset_row.grid(row=0, column=1, sticky="ew", pady=3)
        ttk.Button(preset_row, text="Dark", command=self.apply_dark_preset).grid(row=0, column=0, sticky="ew", padx=(0, 4))
        ttk.Button(preset_row, text="Bright", command=self.apply_bright_preset).grid(row=0, column=1, sticky="ew")

        row = 1
        row = self._section(settings, row, "Basic")
        ttk.Checkbutton(settings, text="Use calibration", variable=self.use_calibration).grid(row=row, column=1, sticky="w", pady=3)
        row += 1
        ttk.Checkbutton(settings, text="Save debug for selected frame", variable=self.debug_current_frame).grid(row=row, column=1, sticky="w", pady=3)
        row += 1
        row = self._entry(settings, row, "Left note", self.left_note)
        row = self._entry(settings, row, "White keys", self.white_keys)

        row = self._section(settings, row, "Baseline / Debug")
        row = self._entry(settings, row, "Baseline start", self.baseline_start_frame)
        row = self._entry(settings, row, "Baseline frames", self.baseline_frames)
        row = self._entry(settings, row, "Baseline stride", self.baseline_stride)
        row = self._entry(settings, row, "Debug frame", self.debug_frame)
        ttk.Checkbutton(settings, text="Save full debug video", variable=self.save_debug_video).grid(row=row, column=1, sticky="w", pady=3)
        row += 1

        row = self._section(settings, row, "Detection Modes")
        row = self._combo(settings, row, "Change mode", self.change_mode, ["darken", "abs"])
        row = self._combo(settings, row, "Black mode", self.black_change_mode, ["brighten", "darken", "abs"])
        row = self._combo(settings, row, "Hand source", self.hand_mask_source, ["anchored", "anchored_filtered", "white", "black", "both", "skin", "anchored_skin"])

        row = self._section(settings, row, "White Key Scoring")
        row = self._entry(settings, row, "Diff threshold", self.diff_threshold)
        row = self._entry(settings, row, "Pressed ratio", self.pressed_ratio_threshold)
        row = self._entry(settings, row, "Min score", self.min_score)
        row = self._entry(settings, row, "Detect y start", self.detect_y_start)
        row = self._entry(settings, row, "Detect y end", self.detect_y_end)
        ttk.Checkbutton(settings, text="White contact gate", variable=self.white_contact_gate).grid(row=row, column=1, sticky="w", pady=3)
        row += 1
        row = self._entry(settings, row, "White contact band", self.white_contact_band)
        row = self._entry(settings, row, "Key x margin", self.key_x_margin)
        row = self._entry(settings, row, "Peak margin", self.peak_margin)
        row = self._entry(settings, row, "Plateau max keys", self.plateau_max_keys)
        row = self._entry(settings, row, "White plateau max", self.white_plateau_max_keys)

        row = self._section(settings, row, "Black Key Scoring")
        row = self._entry(settings, row, "Black threshold", self.black_diff_threshold)
        row = self._entry(settings, row, "Black ratio", self.black_pressed_ratio_threshold)
        row = self._entry(settings, row, "Black min score", self.black_min_score)
        row = self._entry(settings, row, "Black key x margin", self.black_key_x_margin)
        row = self._entry(settings, row, "Black peak margin", self.black_peak_margin)
        row = self._entry(settings, row, "Black plateau max", self.black_plateau_max_keys)

        row = self._section(settings, row, "Hand Mask")
        row = self._entry(settings, row, "Hand min area", self.hand_min_area)
        row = self._entry(settings, row, "Hand dilate", self.hand_dilate_iterations)
        row = self._entry(settings, row, "Hand overlap", self.hand_key_overlap_threshold)
        row = self._entry(settings, row, "Hand black anchor", self.hand_black_anchor_iterations)

        row = self._section(settings, row, "Audio Filter")
        ttk.Checkbutton(settings, text="Use audio filter", variable=self.use_audio_filter).grid(row=row, column=1, sticky="w", pady=3)
        row += 1
        row = self._combo(settings, row, "Audio mode", self.audio_filter_mode, ["combo", "individual", "soft"])
        row = self._entry(settings, row, "Audio offset", self.audio_offset)
        row = self._entry(settings, row, "Chroma threshold", self.audio_chroma_threshold)
        ttk.Checkbutton(settings, text="Onset gate", variable=self.audio_onset_gate).grid(row=row, column=1, sticky="w", pady=3)
        row += 1
        row = self._entry(settings, row, "Onset tolerance", self.audio_onset_tolerance)
        row = self._entry(settings, row, "Audio max notes", self.audio_max_notes)
        row = self._entry(settings, row, "Audio max candidates", self.audio_max_candidates)
        row = self._entry(settings, row, "Audio max combo size", self.audio_max_combo_size)
        row = self._entry(settings, row, "Audio weight", self.audio_weight)
        row = self._entry(settings, row, "Audio sample rate", self.audio_sample_rate)
        row = self._entry(settings, row, "Audio hop length", self.audio_hop_length)

        run_row = ttk.Frame(settings_panel)
        run_row.grid(row=1, column=0, sticky="ew", pady=(8, 0))
        run_row.columnconfigure(0, weight=1)
        run_row.columnconfigure(1, weight=1)
        ttk.Button(run_row, text="Build Command", command=self.show_command).grid(row=0, column=0, sticky="ew", padx=(0, 4))
        ttk.Button(run_row, text="Run", command=self.run_processor).grid(row=0, column=1, sticky="ew")

        log_box = ttk.LabelFrame(self.root, text="Log", padding=10)
        log_box.grid(row=2, column=0, sticky="nsew", padx=12, pady=(6, 12))
        log_box.columnconfigure(0, weight=1)
        self.log = tk.Text(log_box, height=8, wrap="word")
        self.log.grid(row=0, column=0, sticky="nsew")

    def _path_row(self, parent, row: int, label: str, variable: tk.StringVar, command) -> None:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=2)
        ttk.Entry(parent, textvariable=variable).grid(row=row, column=1, sticky="ew", padx=6, pady=2)
        ttk.Button(parent, text="Browse", command=command).grid(row=row, column=2, sticky="ew", pady=2)

    def _entry(self, parent, row: int, label: str, variable) -> int:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=3)
        ttk.Entry(parent, textvariable=variable).grid(row=row, column=1, sticky="ew", pady=3)
        return row + 1

    def _section(self, parent, row: int, label: str) -> int:
        if row > 1:
            ttk.Separator(parent, orient="horizontal").grid(row=row, column=0, columnspan=2, sticky="ew", pady=(10, 6))
            row += 1
        ttk.Label(parent, text=label).grid(row=row, column=0, columnspan=2, sticky="w", pady=(0, 4))
        return row + 1

    def _combo(self, parent, row: int, label: str, variable: tk.StringVar, values: list[str]) -> int:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=3)
        ttk.Combobox(parent, textvariable=variable, values=values, state="readonly").grid(row=row, column=1, sticky="ew", pady=3)
        return row + 1

    def choose_video(self) -> None:
        path = filedialog.askopenfilename(filetypes=[("Video", "*.mp4 *.mov *.mkv *.avi"), ("All files", "*.*")])
        if not path:
            return
        self.video_path.set(path)
        if not self.output_path.get():
            self.output_path.set(str(SCRIPT_DIR / "output" / "annotated_piano.mp4"))
        self.open_video(path)

    def choose_open(self, variable: tk.StringVar, label: str, pattern: str) -> None:
        path = filedialog.askopenfilename(filetypes=[(label, pattern), ("All files", "*.*")])
        if path:
            variable.set(path)

    def choose_calibration(self) -> None:
        path = filedialog.askopenfilename(filetypes=[("JSON", "*.json"), ("All files", "*.*")])
        if path:
            self.calibration_path.set(path)
            self.load_calibration_defaults()
            self.show_frame(self.current_frame.get())

    def load_calibration_defaults(self) -> None:
        try:
            data = json.loads(Path(self.calibration_path.get()).read_text(encoding="utf-8"))
        except Exception:
            return
        if "left_note" in data:
            self.left_note.set(str(data["left_note"]))
        if "white_key_count" in data:
            self.white_keys.set(int(data["white_key_count"]))

    def choose_save(self, variable: tk.StringVar, label: str, pattern: str) -> None:
        path = filedialog.asksaveasfilename(filetypes=[(label, pattern), ("All files", "*.*")])
        if path:
            variable.set(path)

    def open_video(self, path: str) -> None:
        if self.cap is not None:
            self.cap.release()
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            messagebox.showerror("Video", "Could not open video.")
            return
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 30.0)
        self.slider.configure(to=max(0, self.total_frames - 1))
        self.show_frame(0)

    def show_frame(self, frame_index: int) -> None:
        if self.cap is None:
            return
        frame_index = max(0, min(frame_index, max(0, self.total_frames - 1)))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = self.cap.read()
        if not ok:
            return
        preview_frame = self._preview_frame(frame)
        self.current_frame.set(frame_index)
        self.updating_slider = True
        self.slider.set(frame_index)
        self.updating_slider = False
        self.preview.show(preview_frame)
        seconds = frame_index / self.fps if self.fps else 0.0
        self.frame_label.configure(text=f"Frame {frame_index} / {max(0, self.total_frames - 1)} | {seconds:.2f}s")

    def _preview_frame(self, frame):
        if self.preview_mode.get() != "Warped keyboard":
            return frame
        try:
            calibration = json.loads(Path(self.calibration_path.get()).read_text(encoding="utf-8"))
            corners = np.array(calibration["corners"], dtype=np.float32)
            target = np.array(
                [
                    [0, 0],
                    [1560 - 1, 0],
                    [1560 - 1, 260 - 1],
                    [0, 260 - 1],
                ],
                dtype=np.float32,
            )
            matrix = cv2.getPerspectiveTransform(corners, target)
            return cv2.warpPerspective(frame, matrix, (1560, 260))
        except Exception:
            return frame

    def on_slider(self, value: str) -> None:
        if self.updating_slider:
            return
        self.show_frame(int(float(value)))

    def move_frame(self, delta: int) -> None:
        self.show_frame(self.current_frame.get() + delta)

    def set_baseline_from_current(self) -> None:
        frame_index = self.current_frame.get()
        self.baseline_start_frame.set(frame_index)
        frame = self.read_frame(frame_index)
        if frame is None:
            messagebox.showerror("Calibration", "Could not read the selected baseline frame.")
            return
        messagebox.showinfo(
            "Calibration",
            "현재 baseline 프레임에서 건반 네 꼭짓점을 찍습니다.\n\n"
            "순서: top-left, top-right, bottom-right, bottom-left\n"
            "R: 다시 찍기, Enter: 저장, ESC: 취소",
        )
        try:
            corners = self.select_corners_interactively(frame)
        except RuntimeError as exc:
            self.append_log(f"Corner selection cancelled: {exc}\n")
            return
        self.save_calibration(corners)
        self.use_calibration.set(True)
        self.preview_mode.set("Warped keyboard")
        self.show_frame(frame_index)
        self.append_log(f"Baseline start set to frame {frame_index}; calibration corners saved.\n")

    def set_debug_from_current(self) -> None:
        self.debug_frame.set(self.current_frame.get())

    def read_frame(self, frame_index: int):
        if self.cap is None:
            return None
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = self.cap.read()
        return frame if ok else None

    def select_corners_interactively(self, frame) -> np.ndarray:
        display = frame.copy()
        points: list[tuple[int, int]] = []
        labels = ["top-left", "top-right", "bottom-right", "bottom-left"]

        def on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
            if event != cv2.EVENT_LBUTTONDOWN or len(points) >= 4:
                return
            points.append((x, y))

        cv2.namedWindow("baseline calibration", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("baseline calibration", 1280, 720)
        cv2.setMouseCallback("baseline calibration", on_mouse)
        while True:
            canvas = display.copy()
            for index, point in enumerate(points):
                cv2.circle(canvas, point, 7, (0, 220, 255), -1)
                cv2.putText(canvas, str(index + 1), (point[0] + 8, point[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 255), 2)
            if len(points) < 4:
                text = f"Click keyboard {labels[len(points)]}. R reset, ESC cancel."
            else:
                text = "Press Enter to save, R reset, ESC cancel."
                cv2.polylines(canvas, [np.array(points, dtype=np.int32)], True, (0, 220, 255), 2)
            cv2.putText(canvas, text, (24, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 220, 255), 2)
            cv2.imshow("baseline calibration", canvas)
            key = cv2.waitKey(20) & 0xFF
            if key in (13, 10) and len(points) == 4:
                break
            if key in (27, ord("q")):
                cv2.destroyWindow("baseline calibration")
                raise RuntimeError("cancelled")
            if key in (ord("r"), ord("R")):
                points.clear()
        cv2.destroyWindow("baseline calibration")
        return self.order_corners(np.array(points, dtype=np.float32))

    def order_corners(self, points: np.ndarray) -> np.ndarray:
        by_y = points[np.argsort(points[:, 1])]
        top = by_y[:2]
        bottom = by_y[2:]
        top = top[np.argsort(top[:, 0])]
        bottom = bottom[np.argsort(bottom[:, 0])]
        return np.array([top[0], top[1], bottom[1], bottom[0]], dtype=np.float32)

    def save_calibration(self, corners: np.ndarray) -> None:
        path = Path(self.calibration_path.get())
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "corners": corners.astype(float).round(2).tolist(),
            "left_note": self.left_note.get(),
            "white_key_count": int(self.white_keys.get()),
        }
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    def apply_dark_preset(self) -> None:
        self.change_mode.set("darken")
        self.black_change_mode.set("brighten")
        self.hand_mask_source.set("anchored_filtered")
        self.diff_threshold.set(22.0)
        self.black_diff_threshold.set(18.0)
        self.pressed_ratio_threshold.set(0.11)
        self.black_pressed_ratio_threshold.set(0.07)
        self.min_score.set(0.35)
        self.black_min_score.set(0.28)
        self.detect_y_start.set(0.32)
        self.detect_y_end.set(0.95)
        self.white_contact_gate.set(True)
        self.white_contact_band.set(28)
        self.key_x_margin.set(0.18)
        self.black_key_x_margin.set(0.08)
        self.peak_margin.set(0.06)
        self.black_peak_margin.set(0.02)
        self.plateau_max_keys.set(4)
        self.white_plateau_max_keys.set(2)
        self.black_plateau_max_keys.set(4)
        self.hand_dilate_iterations.set(2)
        self.hand_key_overlap_threshold.set(0.015)
        self.hand_black_anchor_iterations.set(5)
        self.audio_filter_mode.set("combo")
        self.audio_offset.set(0.0)
        self.audio_chroma_threshold.set(0.18)
        self.audio_onset_gate.set(False)
        self.audio_onset_tolerance.set(0.08)
        self.audio_max_notes.set(8)
        self.audio_max_candidates.set(10)
        self.audio_max_combo_size.set(5)
        self.audio_weight.set(0.72)
        self.audio_sample_rate.set(22050)
        self.audio_hop_length.set(512)

    def apply_bright_preset(self) -> None:
        self.change_mode.set("darken")
        self.black_change_mode.set("brighten")
        self.hand_mask_source.set("anchored")
        self.diff_threshold.set(30.0)
        self.black_diff_threshold.set(26.0)
        self.pressed_ratio_threshold.set(0.11)
        self.black_pressed_ratio_threshold.set(0.10)
        self.min_score.set(0.40)
        self.black_min_score.set(0.38)
        self.detect_y_start.set(0.32)
        self.detect_y_end.set(0.95)
        self.white_contact_gate.set(True)
        self.white_contact_band.set(36)
        self.key_x_margin.set(0.18)
        self.black_key_x_margin.set(0.08)
        self.peak_margin.set(0.08)
        self.black_peak_margin.set(0.04)
        self.plateau_max_keys.set(4)
        self.white_plateau_max_keys.set(2)
        self.black_plateau_max_keys.set(3)
        self.hand_dilate_iterations.set(0)
        self.hand_key_overlap_threshold.set(0.02)
        self.hand_black_anchor_iterations.set(2)
        self.audio_filter_mode.set("combo")
        self.audio_offset.set(0.0)
        self.audio_chroma_threshold.set(0.18)
        self.audio_onset_gate.set(False)
        self.audio_onset_tolerance.set(0.08)
        self.audio_max_notes.set(8)
        self.audio_max_candidates.set(10)
        self.audio_max_combo_size.set(5)
        self.audio_weight.set(0.72)
        self.audio_sample_rate.set(22050)
        self.audio_hop_length.set(512)

    def build_command(self) -> list[str]:
        if not self.video_path.get():
            raise ValueError("Select a video first.")
        cmd = [
            sys.executable,
            str(PROCESSOR),
            "--video",
            self.video_path.get(),
            "--output",
            self.output_path.get(),
            "--events",
            self.events_path.get(),
            "--calibration",
            self.calibration_path.get(),
            "--baseline-start-frame",
            str(self.baseline_start_frame.get()),
            "--baseline-frames",
            str(self.baseline_frames.get()),
            "--baseline-stride",
            str(self.baseline_stride.get()),
            "--change-mode",
            self.change_mode.get(),
            "--black-change-mode",
            self.black_change_mode.get(),
            "--hand-mask-source",
            self.hand_mask_source.get(),
            "--diff-threshold",
            str(self.diff_threshold.get()),
            "--black-diff-threshold",
            str(self.black_diff_threshold.get()),
            "--pressed-ratio-threshold",
            str(self.pressed_ratio_threshold.get()),
            "--black-pressed-ratio-threshold",
            str(self.black_pressed_ratio_threshold.get()),
            "--min-score",
            str(self.min_score.get()),
            "--black-min-score",
            str(self.black_min_score.get()),
            "--detect-y-start",
            str(self.detect_y_start.get()),
            "--detect-y-end",
            str(self.detect_y_end.get()),
            "--white-contact-band",
            str(self.white_contact_band.get()),
            "--key-x-margin",
            str(self.key_x_margin.get()),
            "--black-key-x-margin",
            str(self.black_key_x_margin.get()),
            "--peak-margin",
            str(self.peak_margin.get()),
            "--black-peak-margin",
            str(self.black_peak_margin.get()),
            "--plateau-max-keys",
            str(self.plateau_max_keys.get()),
            "--white-plateau-max-keys",
            str(self.white_plateau_max_keys.get()),
            "--black-plateau-max-keys",
            str(self.black_plateau_max_keys.get()),
            "--hand-min-area",
            str(self.hand_min_area.get()),
            "--hand-dilate-iterations",
            str(self.hand_dilate_iterations.get()),
            "--hand-key-overlap-threshold",
            str(self.hand_key_overlap_threshold.get()),
            "--hand-black-anchor-iterations",
            str(self.hand_black_anchor_iterations.get()),
        ]
        if not self.white_contact_gate.get():
            cmd.append("--no-white-contact-gate")
        if self.use_calibration.get():
            cmd.append("--use-calibration")
        else:
            cmd.extend(["--left-note", self.left_note.get(), "--white-keys", str(self.white_keys.get())])
        if self.use_audio_filter.get():
            cmd.append("--use-audio-filter")
            if self.audio_path.get():
                cmd.extend(["--audio", self.audio_path.get()])
            cmd.extend(
                [
                    "--audio-filter-mode",
                    self.audio_filter_mode.get(),
                    "--audio-offset",
                    str(self.audio_offset.get()),
                    "--audio-chroma-threshold",
                    str(self.audio_chroma_threshold.get()),
                    "--audio-onset-tolerance",
                    str(self.audio_onset_tolerance.get()),
                    "--audio-max-notes",
                    str(self.audio_max_notes.get()),
                    "--audio-max-candidates",
                    str(self.audio_max_candidates.get()),
                    "--audio-max-combo-size",
                    str(self.audio_max_combo_size.get()),
                    "--audio-weight",
                    str(self.audio_weight.get()),
                    "--audio-sample-rate",
                    str(self.audio_sample_rate.get()),
                    "--audio-hop-length",
                    str(self.audio_hop_length.get()),
                ]
            )
            if self.audio_onset_gate.get():
                cmd.append("--audio-onset-gate")
        if self.debug_current_frame.get():
            cmd.extend(["--debug-frame", str(self.debug_frame.get())])
        if self.save_debug_video.get():
            cmd.extend(["--debug-video", self.debug_video_path.get()])
        return cmd

    def show_command(self) -> None:
        try:
            cmd = self.build_command()
        except ValueError as exc:
            messagebox.showwarning("Settings", str(exc))
            return
        self.append_log(" ".join(f'"{part}"' if " " in part else part for part in cmd) + "\n")

    def run_processor(self) -> None:
        if self.running:
            return
        try:
            cmd = self.build_command()
        except ValueError as exc:
            messagebox.showwarning("Settings", str(exc))
            return
        self.running = True
        self.append_log("Starting processor...\n")
        thread = threading.Thread(target=self._run_worker, args=(cmd,), daemon=True)
        thread.start()

    def _run_worker(self, cmd: list[str]) -> None:
        try:
            process = subprocess.Popen(
                cmd,
                cwd=str(SCRIPT_DIR),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            assert process.stdout is not None
            for line in process.stdout:
                self.log_queue.put(line)
            code = process.wait()
            self.log_queue.put(f"\nFinished with exit code {code}\n")
        except Exception as exc:
            self.log_queue.put(f"\nError: {exc}\n")
        finally:
            self.running = False

    def _poll_log(self) -> None:
        try:
            while True:
                self.append_log(self.log_queue.get_nowait())
        except queue.Empty:
            pass
        self.root.after(100, self._poll_log)

    def append_log(self, text: str) -> None:
        self.log.insert("end", text)
        self.log.see("end")


def main() -> None:
    root = tk.Tk()
    ttk.Style().theme_use("clam")
    SettingsApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
