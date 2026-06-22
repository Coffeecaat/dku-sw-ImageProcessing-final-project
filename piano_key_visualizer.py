from __future__ import annotations

import argparse
import itertools
import json
import math
import subprocess
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


NOTE_ORDER = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
WHITE_ORDER = ["C", "D", "E", "F", "G", "A", "B"]
BLACK_AFTER_WHITE = {"C": "C#", "D": "D#", "F": "F#", "G": "G#", "A": "A#"}


# 건반 하나의 정보를 나타냄. 음 이름, MIDI 번호, 흰/검 건반 색 여부, 사각형 영역, polygon 좌표
@dataclass(frozen=True)
class KeyRegion:
    note: str
    midi: int
    is_black: bool
    rect: tuple[int, int, int, int]
    polygon: np.ndarray


# 영상 정보 처리에 대한 모든 튜닝값을 담고있음. CLI 혹은 UI에서 설정한 값은 해당 객체에 저장됨
@dataclass
class DetectionConfig:
    diff_threshold: float = 22.0                    # 흰 건반용 차영상 이진화 기준
    pressed_ratio_threshold: float = 0.11           # 흰 건반 ROI(관심 영역) 안에서 변화가 충분한지 보는 최소 점수
    smooth_alpha: float = 0.45                      # 새 raw score를 현재 표시 점수에 얼마나 빠르게 반영할지를 나타냄
    release_decay: float = 0.86                     # 이번 프레임에서 건반이 눌림 후보가 아니면 이전 점수를 해당 비율만큼 줄임
    min_score_to_show: float = 0.35                 # 흰 건반 최종 표시 기준. smoothing을 거친 점수가 해당 값 이상일 때만 영상에 색칠됨
    black_min_score_to_show: float = 0.28           # 검은 건반 최종 표시 기준. smoothing을 거친 점수가 해당 값 이상일 때만 영상에 색칠됨
    detect_y_start: float = 0.32                    # 흰 건반 세로 방향 ROI 시작점
    detect_y_end: float = 0.95                      # 흰 건반 세로 방향 ROI 끝점
    use_white_contact_gate: bool = True             # True면 흰 건반 점수 계산에 손 마스크의 하단 윤곽선 주변만 사용
    white_contact_band: int = 28                    # 손 마스크의 아래쪽 경계에서 위로 몇 픽셀까지를 하단 band로 볼지 지정
    change_mode: str = "darken"                     # 흰 건반용 차영상을 만드는 방식 지정
    key_x_margin: float = 0.18                      # 흰 건반 좌우 가장자리를 버리는 비율
    use_peak_refine: bool = True                    # 이웃 건반과 비교해서 local peak만 남기는 정제를 쓸지 지정
    peak_margin: float = 0.06                       # 흰 건반 후보가 이웃 건반보다 최소 얼마나 높아야 살아남는지 지정
    black_change_mode: str = "brighten"             # 검은 건반용 차영상을 만드는 방식 지정
    black_diff_threshold: float = 18.0              # 검은 건반용 차영상 이진화 기준
    black_pressed_ratio_threshold: float = 0.07     # 검은 건반의 raw_score가 해당 값 이상일 때 눌림 후보 지정
    black_key_x_margin: float = 0.08                # 검은 건반 좌우 가장자리를 버리는 비율
    black_peak_margin: float = 0.02                 # 검은 건반 후보가 이웃 건반보다 최소 얼마나 높아야 살아남는지 지정
    plateau_max_keys: int = 4                       # 흰/검 전용 plateau 제한값이 없을 때 사용하는 공통 기본값
    white_plateau_max_keys: int = 2                 # 흰 건반 후보 제한 값
    black_plateau_max_keys: int = 4                 # 검은 건반 후보 제한 값
    use_hand_gate: bool = True                      # 손이 올라와 있는 건반만 눌림 후보로 검사할지 지정
    hand_min_area: int = 550                        # 연결요소의 면적이 해당 값 이상일 때만 손 객체로 남김
    hand_dilate_iterations: int = 2                 # 손 마스크 팽창 횟수
    hand_key_overlap_threshold: float = 0.015       # 건반 ROI 안에서 손 마스크가 차지하는 비율 기준
    hand_mask_source: str = "anchored"              # 손 마스크 생성 방식 지정
    hand_black_anchor_iterations: int = 5           # 흰 건반 기반 손 영역을 얼마나 확장해 주변 검은 건반 변화를 받아들일지 지정

# 한 프레임의 처리 결과. 이를 바탕으로 단계 별 디버깅 이미지 생성
@dataclass
class DetectionResult:
    pressed: list[KeyRegion]
    gray: np.ndarray
    diff: np.ndarray
    threshold_mask: np.ndarray
    morphology_mask: np.ndarray
    cleaned_diff: np.ndarray
    black_cleaned_diff: np.ndarray
    hand_mask: np.ndarray
    scores: dict[int, float]
    raw_scores: dict[int, float]

# 보조 오디오 필터에서 사용되는 오디오 분석 결과
@dataclass
class AudioFeatures:
    sample_rate: int
    samples: np.ndarray
    global_rms: float
    chroma: np.ndarray | None = None
    chroma_times: np.ndarray | None = None
    onset_times: np.ndarray | None = None


def parse_note(note: str) -> tuple[str, int]:
    note = note.strip().upper()
    if len(note) < 2:
        raise ValueError(f"Invalid note: {note}")
    if len(note) >= 3 and note[1] == "#":
        name = note[:2]
        octave_text = note[2:]
    else:
        name = note[0]
        octave_text = note[1:]
    if name not in NOTE_ORDER:
        raise ValueError(f"Invalid note name: {note}")
    return name, int(octave_text)


def note_to_midi(note: str) -> int:
    name, octave = parse_note(note)
    return (octave + 1) * 12 + NOTE_ORDER.index(name)


def midi_to_note(midi: int) -> str:
    return f"{NOTE_ORDER[midi % 12]}{midi // 12 - 1}"


def read_wav_mono(path: Path) -> AudioFeatures:
    with wave.open(str(path), "rb") as wav:
        channels = wav.getnchannels()
        sample_rate = wav.getframerate()
        sample_width = wav.getsampwidth()
        frame_count = wav.getnframes()
        raw = wav.readframes(frame_count)

    if sample_width == 1:
        samples = np.frombuffer(raw, dtype=np.uint8).astype(np.float32)
        samples = (samples - 128.0) / 128.0
    elif sample_width == 2:
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sample_width == 4:
        samples = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sample_width}")

    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    global_rms = float(np.sqrt(np.mean(samples * samples))) if samples.size else 0.0
    return AudioFeatures(sample_rate=sample_rate, samples=samples, global_rms=max(global_rms, 1e-6))


def load_audio_features(path: Path, sample_rate: int = 22050, hop_length: int = 512) -> AudioFeatures:
    try:
        import librosa
    except ImportError as exc:
        raise RuntimeError("Audio filtering requires librosa. Install it with: pip install librosa soundfile scipy") from exc

    def load_with_librosa(source: Path) -> tuple[np.ndarray, int]:
        y, sr = librosa.load(str(source), sr=sample_rate, mono=True)
        return y.astype(np.float32), int(sr)

    try:
        samples, sr = load_with_librosa(path)
    except Exception:
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "audio.wav"
            command = [
                "ffmpeg",
                "-y",
                "-i",
                str(path),
                "-vn",
                "-ac",
                "1",
                "-ar",
                str(sample_rate),
                str(wav_path),
            ]
            try:
                subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except (FileNotFoundError, subprocess.CalledProcessError) as exc:
                raise RuntimeError(
                    "Could not load audio directly and ffmpeg extraction failed. "
                    "Install ffmpeg or provide a WAV file with --audio."
                ) from exc
            samples, sr = load_with_librosa(wav_path)

    global_rms = float(np.sqrt(np.mean(samples * samples))) if samples.size else 0.0
    audio = AudioFeatures(sample_rate=sr, samples=samples, global_rms=max(global_rms, 1e-6))
    if samples.size:
        try:
            chroma = librosa.feature.chroma_cqt(y=samples, sr=sr, hop_length=hop_length)
        except Exception:
            chroma = librosa.feature.chroma_stft(y=samples, sr=sr, hop_length=hop_length)
        audio.chroma = chroma.astype(np.float32)
        audio.chroma_times = librosa.frames_to_time(np.arange(chroma.shape[1]), sr=sr, hop_length=hop_length)
        onset_env = librosa.onset.onset_strength(y=samples, sr=sr, hop_length=hop_length)
        audio.onset_times = librosa.onset.onset_detect(
            onset_envelope=onset_env,
            sr=sr,
            hop_length=hop_length,
            units="time",
            backtrack=False,
        ).astype(np.float32)
    return audio


def audio_slice(audio: AudioFeatures, center_time: float, window_seconds: float) -> np.ndarray:
    half = int(audio.sample_rate * window_seconds / 2.0)
    center = int(audio.sample_rate * center_time)
    start = max(0, center - half)
    end = min(audio.samples.size, center + half)
    if end <= start:
        return np.zeros(0, dtype=np.float32)
    return audio.samples[start:end]


def audio_rms(audio: AudioFeatures, center_time: float, window_seconds: float = 0.035) -> float:
    chunk = audio_slice(audio, center_time, window_seconds)
    if chunk.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(chunk * chunk))) / audio.global_rms


def audio_onset_strength(audio: AudioFeatures, time_seconds: float) -> float:
    current = audio_rms(audio, time_seconds, 0.035)
    previous = audio_rms(audio, max(0.0, time_seconds - 0.055), 0.035)
    return max(0.0, current - previous)


def audio_chroma(audio: AudioFeatures, time_seconds: float, window_seconds: float) -> np.ndarray:
    if audio.chroma is not None and audio.chroma_times is not None and audio.chroma_times.size:
        index = int(np.argmin(np.abs(audio.chroma_times - time_seconds)))
        chroma = np.asarray(audio.chroma[:, index], dtype=np.float32)
        peak = float(np.max(chroma))
        return chroma / peak if peak > 0 else chroma

    chunk = audio_slice(audio, time_seconds, window_seconds)
    if chunk.size < 64:
        return np.zeros(12, dtype=np.float32)
    chunk = chunk - np.mean(chunk)
    window = np.hanning(chunk.size).astype(np.float32)
    spectrum = np.abs(np.fft.rfft(chunk * window))
    freqs = np.fft.rfftfreq(chunk.size, 1.0 / audio.sample_rate)
    chroma = np.zeros(12, dtype=np.float32)
    valid = (freqs >= 27.5) & (freqs <= 5000.0)
    for freq, mag in zip(freqs[valid], spectrum[valid]):
        if mag <= 0:
            continue
        midi = int(round(69 + 12 * math.log2(float(freq) / 440.0)))
        chroma[midi % 12] += float(mag)
    total = float(np.max(chroma))
    if total > 0:
        chroma /= total
    return chroma


def is_near_audio_onset(audio: AudioFeatures, time_seconds: float, tolerance: float) -> bool:
    if audio.onset_times is not None and audio.onset_times.size:
        return bool(np.any(np.abs(audio.onset_times - time_seconds) <= tolerance))
    return audio_onset_strength(audio, time_seconds) > 0.25

# 영상 후보를 오디오 chroma와 비교
def refine_pressed_with_audio(
    pressed: list[KeyRegion],
    scores: dict[int, float],
    audio: AudioFeatures,
    video_time: float,
    audio_offset: float,
    chroma_threshold: float,
    onset_tolerance: float,
    onset_gate: bool,
    max_notes: int,
    filter_mode: str,
    max_candidates: int,
    max_combo_size: int,
    audio_weight: float,
) -> list[KeyRegion]:
    if not pressed:
        return pressed
    audio_time = max(0.0, video_time + audio_offset)
    if onset_gate and not is_near_audio_onset(audio, audio_time, onset_tolerance):
        return []

    chroma = audio_chroma(audio, audio_time, 0.18)
    if not np.any(chroma > 0):
        return pressed

    # 후보 조합을 직접 비교. 강한 필터링
    if filter_mode == "combo":
        return optimize_pressed_combination(
            pressed=pressed,
            scores=scores,
            chroma=chroma,
            chroma_threshold=chroma_threshold,
            max_candidates=max_candidates,
            max_combo_size=max_combo_size,
            max_notes=max_notes,
            audio_weight=audio_weight,
        )
    
    # 영상 후보 삭제보단 오디오 chroma로 재정렬해 미검출 위험을 줄임
    if filter_mode == "soft":
        return softly_refine_pressed_with_audio(
            pressed=pressed,
            scores=scores,
            chroma=chroma,
            chroma_threshold=chroma_threshold,
            max_candidates=max_candidates,
            max_notes=max_notes,
            audio_weight=audio_weight,
        )

    ranked: list[tuple[float, KeyRegion]] = []
    for key in pressed:
        chroma_score = float(chroma[key.midi % 12])
        visual_score = float(scores.get(key.midi, 0.0))
        if chroma_score < chroma_threshold:
            continue
        combined_score = visual_score * (0.35 + 0.65 * chroma_score)
        ranked.append((combined_score, key))

    if not ranked:
        return []
    ranked.sort(key=lambda item: item[0], reverse=True)
    return [key for _score, key in ranked[:max_notes]]


def softly_refine_pressed_with_audio(
    pressed: list[KeyRegion],
    scores: dict[int, float],
    chroma: np.ndarray,
    chroma_threshold: float,
    max_candidates: int,
    max_notes: int,
    audio_weight: float,
) -> list[KeyRegion]:
    visually_ranked = sorted(pressed, key=lambda key: scores.get(key.midi, 0.0), reverse=True)[:max_candidates]
    if not visually_ranked:
        return []

    threshold = max(float(chroma_threshold), 1e-6)
    audio_weight = float(np.clip(audio_weight, 0.0, 1.0))
    ranked: list[tuple[float, KeyRegion]] = []
    for rank, key in enumerate(visually_ranked):
        visual_score = float(scores.get(key.midi, 0.0))
        chroma_score = float(chroma[key.midi % 12])
        audio_support = float(np.clip(chroma_score / threshold, 0.0, 1.0))
        weak_audio_penalty = max(0.0, threshold * 0.45 - chroma_score) / max(threshold * 0.45, 1e-6)
        audio_factor = (1.0 - audio_weight) + audio_weight * (0.45 + 0.55 * audio_support)
        rank_tiebreaker = 0.0005 * (len(visually_ranked) - rank)
        soft_score = visual_score * audio_factor + 0.08 * audio_support - 0.06 * audio_weight * weak_audio_penalty + rank_tiebreaker
        ranked.append((soft_score, key))

    ranked.sort(key=lambda item: item[0], reverse=True)
    return [key for _score, key in ranked[:max_notes]]


def optimize_pressed_combination(
    pressed: list[KeyRegion],
    scores: dict[int, float],
    chroma: np.ndarray,
    chroma_threshold: float,
    max_candidates: int,
    max_combo_size: int,
    max_notes: int,
    audio_weight: float,
) -> list[KeyRegion]:
    visually_ranked = sorted(pressed, key=lambda key: scores.get(key.midi, 0.0), reverse=True)
    candidates = [
        key
        for key in visually_ranked
        if chroma[key.midi % 12] >= chroma_threshold * 0.45
    ][:max_candidates]
    if not candidates:
        return []

    chroma_norm = float(np.linalg.norm(chroma))
    if chroma_norm <= 0:
        return candidates[:max_notes]

    max_size = max(1, min(max_combo_size, max_notes, len(candidates)))
    audio_weight = float(np.clip(audio_weight, 0.0, 1.0))
    best_score = -1.0
    best_combo: tuple[KeyRegion, ...] = tuple(candidates[:1])

    for size in range(1, max_size + 1):
        for combo in itertools.combinations(candidates, size):
            expected = np.zeros(12, dtype=np.float32)
            visual_values = []
            for key in combo:
                visual = float(scores.get(key.midi, 0.0))
                visual_values.append(visual)
                expected[key.midi % 12] = max(expected[key.midi % 12], max(visual, 0.2))
            expected_norm = float(np.linalg.norm(expected))
            if expected_norm <= 0:
                continue
            audio_similarity = float(np.dot(expected, chroma) / (expected_norm * chroma_norm))
            visual_score = float(np.mean(visual_values)) if visual_values else 0.0
            selected_chroma = float(np.mean([chroma[key.midi % 12] for key in combo]))
            size_bonus = 0.012 * min(size - 1, 4)
            combo_score = audio_weight * audio_similarity + (1.0 - audio_weight) * visual_score + 0.12 * selected_chroma + size_bonus
            if combo_score > best_score:
                best_score = combo_score
                best_combo = combo

    return list(best_combo)


def next_white_midi(midi: int) -> int:
    midi += 1
    while NOTE_ORDER[midi % 12] not in WHITE_ORDER:
        midi += 1
    return midi


def visible_white_midis(left_note: str, count: int) -> list[int]:
    midi = note_to_midi(left_note)
    if NOTE_ORDER[midi % 12] not in WHITE_ORDER:
        raise ValueError("--left-note must be a white key such as C3, E4, or A2")
    result = [midi]
    for _ in range(count - 1):
        midi = next_white_midi(midi)
        result.append(midi)
    return result

# 정면화된 건반 이미지 위에 흰 건반 52개와 검은 건반 영역을 가상으로 나눔
def build_key_regions(width: int, height: int, left_note: str, white_key_count: int) -> list[KeyRegion]:
    white_midis = visible_white_midis(left_note, white_key_count)
    white_w = width / white_key_count
    black_w = white_w * 0.58
    black_h = height * 0.61
    regions: list[KeyRegion] = []

    # 흰 건반 영역 생성
    for i, midi in enumerate(white_midis):
        x1 = int(round(i * white_w))
        x2 = int(round((i + 1) * white_w))
        rect = (x1, 0, x2 - x1, height)
        poly = np.array([[x1, 0], [x2, 0], [x2, height], [x1, height]], dtype=np.float32)
        regions.append(KeyRegion(midi_to_note(midi), midi, False, rect, poly))

    # 검은 건반 영역 생성
    for i, midi in enumerate(white_midis[:-1]):
        white_name = NOTE_ORDER[midi % 12]
        if white_name not in BLACK_AFTER_WHITE:
            continue
        black_midi = midi + 1
        center = (i + 1) * white_w
        x1 = int(round(center - black_w / 2))
        x2 = int(round(center + black_w / 2))
        y2 = int(round(black_h))
        rect = (max(0, x1), 0, min(width, x2) - max(0, x1), y2)
        poly = np.array([[x1, 0], [x2, 0], [x2, y2], [x1, y2]], dtype=np.float32)
        regions.append(KeyRegion(midi_to_note(black_midi), black_midi, True, rect, poly))

    # MIDI 순서대로 정렬하여 반환
    return sorted(regions, key=lambda key: (key.midi, not key.is_black))


def parse_corners(values: Iterable[str]) -> np.ndarray:
    points = []
    for value in values:
        xy = value.split(",")
        if len(xy) != 2:
            raise ValueError("Corners must use x,y format")
        points.append([float(xy[0]), float(xy[1])])
    if len(points) != 4:
        raise ValueError("Provide four corners in TL TR BR BL order")
    return order_corners(np.array(points, dtype=np.float32))


def order_corners(points: np.ndarray) -> np.ndarray:
    """Return points in TL, TR, BR, BL order even if the user clicked bottom points backward."""
    if points.shape != (4, 2):
        raise ValueError("Expected four 2D points")
    by_y = points[np.argsort(points[:, 1])]
    top = by_y[:2]
    bottom = by_y[2:]
    top = top[np.argsort(top[:, 0])]
    bottom = bottom[np.argsort(bottom[:, 0])]
    return np.array([top[0], top[1], bottom[1], bottom[0]], dtype=np.float32)

# calibration.json에서 건반의 4개의 꼭짓점 불러오기
def load_calibration(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    data["corners"] = order_corners(np.array(data["corners"], dtype=np.float32))
    return data


def resolve_input_video(path: Path) -> Path:
    candidates = [path]
    if not path.is_absolute():
        script_dir = Path(__file__).resolve().parent
        candidates.append(script_dir / path)
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    checked = "\n".join(f"  - {candidate.resolve()}" for candidate in candidates)
    raise FileNotFoundError(
        "Input video file does not exist. Checked:\n"
        f"{checked}\n"
        "Use an absolute path or run the command from this project folder."
    )


def save_calibration(path: Path, corners: np.ndarray, left_note: str, white_key_count: int) -> None:
    data = {
        "corners": corners.astype(float).round(2).tolist(),
        "left_note": left_note,
        "white_key_count": white_key_count,
    }
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

# calibration 보정값 없을 시 사용자가 직접 꼭짓점 설정(화면 상에 클릭 순서가 틀려도 정렬)
def select_corners_interactively(frame: np.ndarray) -> np.ndarray:
    import cv2

    display = frame.copy()
    points: list[tuple[int, int]] = []
    labels = ["top-left", "top-right", "bottom-right", "bottom-left"]

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event != cv2.EVENT_LBUTTONDOWN or len(points) >= 4:
            return
        points.append((x, y))

    cv2.namedWindow("calibration", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("calibration", on_mouse)
    while True:
        canvas = display.copy()
        for index, point in enumerate(points):
            cv2.circle(canvas, point, 7, (0, 220, 255), -1)
            cv2.putText(canvas, str(index + 1), (point[0] + 8, point[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 255), 2)
        if len(points) < 4:
            text = f"Click keyboard {labels[len(points)]}. Press R to reset, ESC to cancel."
        else:
            text = "Press Enter to confirm, R to reset."
            cv2.polylines(canvas, [np.array(points, dtype=np.int32)], True, (0, 220, 255), 2)
        cv2.putText(canvas, text, (24, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 220, 255), 2)
        cv2.imshow("calibration", canvas)
        key = cv2.waitKey(20) & 0xFF
        if key in (13, 10) and len(points) == 4:
            break
        if key in (27, ord("q")):
            raise RuntimeError("Calibration cancelled")
        if key in (ord("r"), ord("R")):
            points.clear()
    cv2.destroyWindow("calibration")
    return order_corners(np.array(points, dtype=np.float32))

# 원본 영상 속 기울어진 건반을 1560 x 260 크기의 정면 건반 이미지로 바꾸는 행렬 생성
def make_perspective(corners: np.ndarray, output_width: int, output_height: int) -> tuple[np.ndarray, np.ndarray]:
    import cv2

    dst = np.array(
        [[0, 0], [output_width - 1, 0], [output_width - 1, output_height - 1], [0, output_height - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(corners, dst)
    inverse = cv2.getPerspectiveTransform(dst, corners)
    return matrix, inverse


def key_pressed_ratio_threshold(key: KeyRegion, config: DetectionConfig) -> float:
    return config.black_pressed_ratio_threshold if key.is_black else config.pressed_ratio_threshold


def key_min_score_to_show(key: KeyRegion, config: DetectionConfig) -> float:
    return config.black_min_score_to_show if key.is_black else config.min_score_to_show

# 건반 하나의 ROI 안에서 얼마나 강한 변화가 있는지 점수화
def compute_key_score(diff_gray: np.ndarray, key: KeyRegion, threshold: float, config: DetectionConfig) -> float:
    import cv2

    x, y, w, h = key.rect
    if w <= 0 or h <= 0:
        return 0.0
    x_margin_ratio = config.black_key_x_margin if key.is_black else config.key_x_margin
    x_margin = int(w * x_margin_ratio)
    x1 = x + x_margin
    x2 = x + w - x_margin
    if x2 <= x1:
        x1 = x
        x2 = x + w
    if key.is_black:
        y1 = y + int(h * 0.22)
        y2 = y + int(h * 0.98)
    else:
        y1 = y + int(h * config.detect_y_start)
        y2 = y + int(h * config.detect_y_end)
    roi = diff_gray[y1:y2, x1:x2]
    if roi.size == 0:
        return 0.0
    hot_ratio = float(np.mean(roi > threshold))
    mean_diff = float(np.mean(roi)) / 80.0
    if key.is_black:
        hot = (roi > threshold).astype(np.float32)
        patch_h = max(3, min(roi.shape[0], int(round(roi.shape[0] * 0.24))))
        patch_w = max(3, min(roi.shape[1], int(round(roi.shape[1] * 0.55))))
        local_hot = float(cv2.blur(hot, (patch_w, patch_h)).max()) if hot.size else 0.0
        strong_diff = float(np.percentile(roi, 92)) / 95.0
        return min(1.0, hot_ratio * 1.2 + local_hot * 1.15 + mean_diff * 0.28 + strong_diff * 0.18)
    return min(1.0, hot_ratio * 2.4 + mean_diff * 0.55)


def build_skin_mask(frame: np.ndarray) -> np.ndarray:
    import cv2

    ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
    lower = np.array([0, 120, 70], dtype=np.uint8)
    upper = np.array([255, 190, 145], dtype=np.uint8)
    skin = cv2.inRange(ycrcb, lower, upper)
    kernel = np.ones((5, 5), np.uint8)
    skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, kernel, iterations=1)
    skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, kernel, iterations=2)
    return skin

# 이진화 결과에서 손으로 보이는 큰 연결요소만 남김
def build_hand_mask(
    white_mask: np.ndarray,
    black_mask: np.ndarray,
    config: DetectionConfig,
    skin_mask: np.ndarray | None = None,
) -> np.ndarray:
    import cv2

    def large_components(mask: np.ndarray, min_area: int) -> np.ndarray:
        num_labels, labels, stats, _centroids = cv2.connectedComponentsWithStats(mask, 8)
        result = np.zeros_like(mask)
        for label in range(1, num_labels):
            area = int(stats[label, cv2.CC_STAT_AREA])
            if area >= min_area:
                result[labels == label] = 255
        return result

    def hand_shaped_components(mask: np.ndarray, min_area: int) -> np.ndarray:
        num_labels, labels, stats, _centroids = cv2.connectedComponentsWithStats(mask, 8)
        result = np.zeros_like(mask)
        for label in range(1, num_labels):
            area = int(stats[label, cv2.CC_STAT_AREA])
            x = int(stats[label, cv2.CC_STAT_LEFT])
            y = int(stats[label, cv2.CC_STAT_TOP])
            w = int(stats[label, cv2.CC_STAT_WIDTH])
            h = int(stats[label, cv2.CC_STAT_HEIGHT])
            if area < min_area or w <= 0 or h <= 0:
                continue
            density = area / float(w * h)
            aspect = w / float(h)
            
            # 규칙적인 건반 경계선 잡음을 손 객체로 착각하지 않도록 제거
            
            # 너무 작은 객체 제거
            if h < 18 or w < 12:
                continue
            
            # 지나치게 가로로 길고 내부가 듬성듬성한 객체 제거
            if aspect > 7.0 and density < 0.45:
                continue
            
            # bounding box 대비 실제 픽셀이 너무 적은 객체 제거
            if density < 0.16:
                continue
            
            result[labels == label] = 255
        return result

    def anchored_black_components(black: np.ndarray, anchor: np.ndarray, min_overlap: float = 0.08) -> np.ndarray:
        num_labels, labels, stats, _centroids = cv2.connectedComponentsWithStats(black, 8)
        result = np.zeros_like(black)
        for label in range(1, num_labels):
            area = int(stats[label, cv2.CC_STAT_AREA])
            x = int(stats[label, cv2.CC_STAT_LEFT])
            w = int(stats[label, cv2.CC_STAT_WIDTH])
            h = int(stats[label, cv2.CC_STAT_HEIGHT])
            if area < max(20, config.hand_min_area // 12) or w <= 0 or h <= 0:
                continue
            density = area / float(w * h)
            aspect = w / float(h)
            if h < 10 or density < 0.12:
                continue
            if aspect > 6.0 and density < 0.40:
                continue
            component = labels == label
            overlap = float(np.mean(anchor[component] > 0)) if area else 0.0
            if overlap >= min_overlap:
                result[component] = 255
        return result

    kernel = np.ones((5, 7), np.uint8)
    white_clean = cv2.morphologyEx(white_mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    black_clean = cv2.morphologyEx(black_mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    skin_clean = cv2.morphologyEx(skin_mask, cv2.MORPH_CLOSE, kernel, iterations=1) if skin_mask is not None else None

    if config.hand_mask_source == "black":
        combined = black_clean
    elif config.hand_mask_source == "both":
        combined = cv2.bitwise_or(white_clean, black_clean)
    elif config.hand_mask_source == "skin" and skin_clean is not None:
        combined = skin_clean
    elif config.hand_mask_source == "anchored_skin" and skin_clean is not None:
        white_hand = large_components(white_clean, config.hand_min_area)
        anchor_kernel = np.ones((7, 17), np.uint8)
        anchor = cv2.dilate(white_hand, anchor_kernel, iterations=config.hand_black_anchor_iterations)
        anchored_black = cv2.bitwise_and(black_clean, black_clean, mask=anchor)
        combined = cv2.bitwise_or(cv2.bitwise_or(white_hand, anchored_black), skin_clean)
    elif config.hand_mask_source == "anchored":
        white_hand = large_components(white_clean, config.hand_min_area)
        anchor_kernel = np.ones((7, 17), np.uint8)
        anchor = cv2.dilate(white_hand, anchor_kernel, iterations=config.hand_black_anchor_iterations)
        anchored_black = cv2.bitwise_and(black_clean, black_clean, mask=anchor)
        combined = cv2.bitwise_or(white_hand, anchored_black)
    elif config.hand_mask_source == "anchored_filtered":
        # 흰 건반 변화에서 손 모양의 큰 영역을 먼저 잡고,
        # 그 주변에 붙은 검은 건반 변화만 합쳐 멀리 떨어진 검은 건반 잡음을 줄임
        white_hand = hand_shaped_components(white_clean, config.hand_min_area)
        anchor_kernel = np.ones((7, 13), np.uint8)
        anchor = cv2.dilate(white_hand, anchor_kernel, iterations=config.hand_black_anchor_iterations)
        anchored_black = anchored_black_components(black_clean, anchor)
        combined = cv2.bitwise_or(white_hand, anchored_black)
    else:
        combined = white_clean

    if config.hand_mask_source == "anchored_filtered":
        hand_mask = hand_shaped_components(combined, config.hand_min_area)
    else:
        hand_mask = large_components(combined, config.hand_min_area)
    if config.hand_dilate_iterations > 0:
        dilate_kernel = np.ones((5, 9), np.uint8)
        hand_mask = cv2.dilate(hand_mask, dilate_kernel, iterations=config.hand_dilate_iterations)
    return hand_mask

# 각 건반 ROI가 손 마스크와 충분히 겹치는지 검사
def key_overlaps_hand(hand_mask: np.ndarray, key: KeyRegion, config: DetectionConfig) -> bool:
    if not config.use_hand_gate:
        return True
    x, y, w, h = key.rect
    if w <= 0 or h <= 0:
        return False
    if key.is_black:
        y1 = y + int(h * 0.18)
        y2 = y + int(h * 1.00)
    else:
        y1 = y + int(h * config.detect_y_start)
        y2 = y + int(h * config.detect_y_end)
    roi = hand_mask[y1:y2, x : x + w]
    if roi.size == 0:
        return False
    return float(np.mean(roi > 0)) >= config.hand_key_overlap_threshold

# 손 마스크의 아래쪽 경계 근처만 따로 생성
# 흰 건반은 손바닥 그림자가 넓게 퍼지므로 손 전체가 아닌 손 마스크의 하단 윤곽선 주변 band만 점수 계산에 사용함
def build_lower_contact_mask(hand_mask: np.ndarray, band_px: int) -> np.ndarray:
    import cv2

    band_px = max(1, int(band_px))
    contact = np.zeros_like(hand_mask)
    height, width = hand_mask.shape[:2]
    for x in range(width):
        ys = np.flatnonzero(hand_mask[:, x] > 0)
        if ys.size == 0:
            continue
        y2 = min(height, int(ys[-1]) + 2)
        y1 = max(0, y2 - band_px)
        contact[y1:y2, x] = 255
    kernel = np.ones((3, 5), np.uint8)
    contact = cv2.morphologyEx(contact, cv2.MORPH_OPEN, kernel, iterations=1)
    contact = cv2.dilate(contact, kernel, iterations=1)
    return contact

# 바로 옆 건반보다 충분히 높은 local peak만 우선 남김
def refine_raw_scores_by_local_peaks(raw_scores: dict[int, float], keys: list[KeyRegion], config: DetectionConfig) -> dict[int, float]:
    if not config.use_peak_refine:
        return raw_scores

    refined = {midi: 0.0 for midi in raw_scores}

    def refine_group(ordered: list[KeyRegion]) -> None:
        for index, key in enumerate(ordered):
            score = raw_scores.get(key.midi, 0.0)
            if score < key_pressed_ratio_threshold(key, config):
                continue
            margin = config.black_peak_margin if key.is_black else config.peak_margin
            neighbors = []
            if index > 0:
                neighbors.append(raw_scores.get(ordered[index - 1].midi, 0.0))
            if index + 1 < len(ordered):
                neighbors.append(raw_scores.get(ordered[index + 1].midi, 0.0))
            if not neighbors or score >= max(neighbors) + margin:
                refined[key.midi] = score

        # 손 그림자가 넓고 평평하게 퍼진 구간 -> 전부 화음으로 처리하지 않도록 강한 후보 몇 개만 남김
        run: list[KeyRegion] = []
        sentinel = KeyRegion("", -1, False, (0, 0, 0, 0), np.empty((0, 2), dtype=np.float32))
        for key in ordered + [sentinel]:
            if key.midi >= 0 and raw_scores.get(key.midi, 0.0) >= key_pressed_ratio_threshold(key, config):
                run.append(key)
                continue
            if run and not any(refined.get(candidate.midi, 0.0) > 0.0 for candidate in run):
                plateau_limit = config.black_plateau_max_keys if run[0].is_black else config.white_plateau_max_keys
                keep_count = max(1, min(plateau_limit, len(run)))
                strongest_keys = sorted(run, key=lambda candidate: raw_scores.get(candidate.midi, 0.0), reverse=True)[:keep_count]
                for candidate in strongest_keys:
                    refined[candidate.midi] = raw_scores.get(candidate.midi, 0.0)
            run = []

    refine_group(sorted((key for key in keys if not key.is_black), key=lambda key: key.midi))
    refine_group(sorted((key for key in keys if key.is_black), key=lambda key: key.midi))
    return refined

# 프레임 별 핵심 분석
def analyze_frame(
    warped_frame: np.ndarray,
    baseline_gray: np.ndarray,
    keys: list[KeyRegion],
    state: dict[int, float],
    config: DetectionConfig,
) -> DetectionResult:
    import cv2

    # 현 프레임을 grayscale로 바꿈
    gray = cv2.cvtColor(warped_frame, cv2.COLOR_BGR2GRAY)

    # grayscale로 바뀐 프레임에 Gaussian blur 적용
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    if config.change_mode == "abs":
        diff = cv2.absdiff(gray, baseline_gray)
    else:
        diff = cv2.subtract(baseline_gray, gray)
    _, threshold_mask = cv2.threshold(diff, config.diff_threshold, 255, cv2.THRESH_BINARY)
    kernel = np.ones((3, 3), np.uint8)
    morphology_mask = cv2.morphologyEx(threshold_mask, cv2.MORPH_OPEN, kernel, iterations=1)
    morphology_mask = cv2.morphologyEx(morphology_mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    cleaned_diff = cv2.bitwise_and(diff, diff, mask=morphology_mask)

    # 검은 건반은 손가락/반사로 밝아지는 경우가 있어 흰 건반과 별도 차영상 방향을 사용
    if config.black_change_mode == "abs":
        black_diff = cv2.absdiff(gray, baseline_gray)
    elif config.black_change_mode == "darken":
        black_diff = cv2.subtract(baseline_gray, gray)
    else:
        black_diff = cv2.subtract(gray, baseline_gray)
    _, black_threshold_mask = cv2.threshold(black_diff, config.black_diff_threshold, 255, cv2.THRESH_BINARY)
    black_morphology_mask = cv2.morphologyEx(black_threshold_mask, cv2.MORPH_OPEN, kernel, iterations=1)
    black_morphology_mask = cv2.morphologyEx(black_morphology_mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    black_cleaned_diff = cv2.bitwise_and(black_diff, black_diff, mask=black_morphology_mask)
    skin_mask = build_skin_mask(warped_frame) if config.hand_mask_source in {"skin", "anchored_skin"} else None
    hand_mask = build_hand_mask(morphology_mask, black_morphology_mask, config, skin_mask)
    white_scoring_diff = cleaned_diff

    # 흰 건반 scoring은 손 전체 그림자를 줄이기 위해 하단 윤곽선 band로 제한
    if config.use_white_contact_gate and config.use_hand_gate:
        contact_mask = build_lower_contact_mask(hand_mask, config.white_contact_band)
        white_scoring_diff = cv2.bitwise_and(cleaned_diff, cleaned_diff, mask=contact_mask)

    pressed: list[KeyRegion] = []
    scores: dict[int, float] = {}
    raw_scores: dict[int, float] = {}
    hand_allowed: dict[int, bool] = {}
    for key in keys:
        allowed = key_overlaps_hand(hand_mask, key, config)
        hand_allowed[key.midi] = allowed
        if not allowed:
            raw_scores[key.midi] = 0.0
            continue
        if key.is_black:
            raw_score = compute_key_score(black_cleaned_diff, key, config.black_diff_threshold, config)
        else:
            raw_score = compute_key_score(white_scoring_diff, key, config.diff_threshold, config)
        raw_scores[key.midi] = raw_score

    refined_raw_scores = refine_raw_scores_by_local_peaks(raw_scores, keys, config)
    for key in keys:
        raw_score = refined_raw_scores.get(key.midi, 0.0)
        previous = state.get(key.midi, 0.0)
        if config.use_hand_gate and not hand_allowed.get(key.midi, True):
            score = 0.0
        elif raw_score >= key_pressed_ratio_threshold(key, config):
            score = previous * (1.0 - config.smooth_alpha) + raw_score * config.smooth_alpha
        else:
            score = previous * config.release_decay
        state[key.midi] = score
        scores[key.midi] = score
        if score >= key_min_score_to_show(key, config):
            pressed.append(key)
    return DetectionResult(
        pressed=pressed,
        gray=gray,
        diff=diff,
        threshold_mask=threshold_mask,
        morphology_mask=morphology_mask,
        cleaned_diff=white_scoring_diff,
        black_cleaned_diff=black_cleaned_diff,
        hand_mask=hand_mask,
        scores=scores,
        raw_scores=raw_scores,
    )


def detect_pressed_keys(
    warped_frame: np.ndarray,
    baseline_gray: np.ndarray,
    keys: list[KeyRegion],
    state: dict[int, float],
    config: DetectionConfig,
) -> list[KeyRegion]:
    return analyze_frame(warped_frame, baseline_gray, keys, state, config).pressed

# 최종적으로 눌린 것으로 판단되는 건반만 색칠한 가상 피아노 건반
def draw_virtual_keyboard(width: int, height: int, keys: list[KeyRegion], pressed_midis: set[int]) -> np.ndarray:
    import cv2

    panel = np.full((height, width, 3), 245, dtype=np.uint8)
    white_keys = [key for key in keys if not key.is_black]
    black_keys = [key for key in keys if key.is_black]
    layout_width = max(key.rect[0] + key.rect[2] for key in keys)
    layout_height = max(key.rect[1] + key.rect[3] for key in keys)
    sx = width / layout_width
    sy = height / layout_height

    def scale_rect(rect: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        x, y, w, h = rect
        return (
            int(round(x * sx)),
            int(round(y * sy)),
            int(round(w * sx)),
            int(round(h * sy)),
        )

    for key in white_keys:
        x, y, w, h = scale_rect(key.rect)
        color = (70, 190, 255) if key.midi in pressed_midis else (250, 250, 250)
        cv2.rectangle(panel, (x, y), (x + w, y + h), color, -1)
        cv2.rectangle(panel, (x, y), (x + w, y + h), (40, 40, 40), 1)
        cv2.putText(panel, key.note, (x + 5, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (30, 30, 30), 1)

    for key in black_keys:
        x, y, w, h = scale_rect(key.rect)
        color = (30, 120, 255) if key.midi in pressed_midis else (20, 20, 20)
        cv2.rectangle(panel, (x, y), (x + w, y + h), color, -1)
        cv2.rectangle(panel, (x, y), (x + w, y + h), (0, 0, 0), 1)
        if key.midi in pressed_midis:
            cv2.putText(panel, key.note, (x + 2, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
    return panel

# 원본 영상 위에 주황색 눌림 표시가 정확한 위치에 올라가도록 함
def draw_pressed_on_original(frame: np.ndarray, keys: list[KeyRegion], inverse_matrix: np.ndarray, pressed_midis: set[int]) -> np.ndarray:
    import cv2

    overlay = frame.copy()
    for key in keys:
        if key.midi not in pressed_midis:
            continue
        x, y, w, h = key.rect
        if key.is_black:
            y1 = y + int(h * 0.18)
            y2 = y + int(h * 0.98)
        else:
            y1 = y + int(h * 0.42)
            y2 = y + int(h * 0.96)
        local_poly = np.array([[x, y1], [x + w, y1], [x + w, y2], [x, y2]], dtype=np.float32)
        points = cv2.perspectiveTransform(local_poly.reshape(1, -1, 2), inverse_matrix).reshape(-1, 2).astype(np.int32)
        color = (50, 190, 255) if not key.is_black else (40, 110, 255)
        cv2.fillPoly(overlay, [points], color)
        center = tuple(np.mean(points, axis=0).astype(int))
        cv2.putText(overlay, key.note, center, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)
    return cv2.addWeighted(overlay, 0.42, frame, 0.58, 0)


def draw_key_score_map(width: int, height: int, keys: list[KeyRegion], scores: dict[int, float], raw_scores: dict[int, float]) -> np.ndarray:
    import cv2

    canvas = np.full((height, width, 3), 245, dtype=np.uint8)
    layout_width = max(key.rect[0] + key.rect[2] for key in keys)
    layout_height = max(key.rect[1] + key.rect[3] for key in keys)
    sx = width / layout_width
    sy = height / layout_height

    for key in sorted(keys, key=lambda k: k.is_black):
        x, y, w, h = key.rect
        sx1 = int(round(x * sx))
        sy1 = int(round(y * sy))
        sx2 = int(round((x + w) * sx))
        sy2 = int(round((y + h) * sy))
        score = scores.get(key.midi, 0.0)
        raw = raw_scores.get(key.midi, 0.0)
        intensity = int(np.clip(score, 0.0, 1.0) * 255)
        if key.is_black:
            base = (25, 25, 25)
            color = (30, 70 + intensity // 2, 80 + intensity)
            text_color = (255, 255, 255)
        else:
            base = (250, 250, 250)
            color = (40, 220 - intensity // 3, 255)
            text_color = (25, 25, 25)
        fill = color if score > 0.02 else base
        cv2.rectangle(canvas, (sx1, sy1), (sx2, sy2), fill, -1)
        cv2.rectangle(canvas, (sx1, sy1), (sx2, sy2), (30, 30, 30), 1)
        if score > 0.02 or not key.is_black:
            cv2.putText(canvas, f"{key.note}", (sx1 + 3, sy2 - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.38, text_color, 1)
            cv2.putText(canvas, f"{raw:.2f}/{score:.2f}", (sx1 + 3, sy2 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.28, text_color, 1)
    return canvas


def to_bgr(gray: np.ndarray) -> np.ndarray:
    import cv2

    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def label_image(image: np.ndarray, label: str) -> np.ndarray:
    import cv2

    result = image.copy()
    cv2.rectangle(result, (0, 0), (min(result.shape[1], 520), 34), (0, 0, 0), -1)
    cv2.putText(result, label, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (0, 220, 255), 2)
    return result


def resize_to_width(image: np.ndarray, width: int) -> np.ndarray:
    import cv2

    scale = width / image.shape[1]
    height = max(1, int(round(image.shape[0] * scale)))
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)


def make_debug_grid(
    original: np.ndarray,
    warped: np.ndarray,
    baseline: np.ndarray,
    result: DetectionResult,
    score_map: np.ndarray,
    annotated: np.ndarray,
) -> np.ndarray:
    import cv2

    tiles = [
        label_image(resize_to_width(original, 480), "1 original frame"),
        label_image(resize_to_width(warped, 480), "2 perspective-warped keyboard"),
        label_image(resize_to_width(to_bgr(result.gray), 480), "3 grayscale + Gaussian blur"),
        label_image(resize_to_width(to_bgr(baseline), 480), "4 median baseline"),
        label_image(resize_to_width(to_bgr(result.diff), 480), "5 absdiff(current, baseline)"),
        label_image(resize_to_width(to_bgr(result.threshold_mask), 480), "6 binary threshold mask"),
        label_image(resize_to_width(to_bgr(result.morphology_mask), 480), "7 morphology open + close"),
        label_image(resize_to_width(to_bgr(result.cleaned_diff), 480), "8 white-key scoring diff"),
        label_image(resize_to_width(to_bgr(result.black_cleaned_diff), 480), "9 black-key cleaned diff"),
        label_image(resize_to_width(to_bgr(result.hand_mask), 480), "10 hand object mask"),
        label_image(resize_to_width(score_map, 480), "11 key raw/smoothed score"),
        label_image(resize_to_width(annotated, 480), "12 final overlay"),
    ]
    row_heights = []
    rows = []
    for index in range(0, len(tiles), 2):
        left = tiles[index]
        right = tiles[index + 1]
        target_h = max(left.shape[0], right.shape[0])
        left = cv2.copyMakeBorder(left, 0, target_h - left.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        right = cv2.copyMakeBorder(right, 0, target_h - right.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        rows.append(np.hstack([left, right]))
        row_heights.append(target_h)
    return np.vstack(rows)

# 지정한 프레임의 중간 결과 저장
def save_debug_outputs(
    debug_dir: Path,
    frame_index: int,
    original: np.ndarray,
    warped: np.ndarray,
    baseline: np.ndarray,
    result: DetectionResult,
    score_map: np.ndarray,
    annotated: np.ndarray,
    keys: list[KeyRegion],
) -> None:
    import cv2

    debug_dir.mkdir(parents=True, exist_ok=True)
    prefix = debug_dir / f"frame_{frame_index:06d}"
    images = {
        "01_original": original,
        "02_warped": warped,
        "03_gray_blur": to_bgr(result.gray),
        "04_baseline": to_bgr(baseline),
        "05_absdiff": to_bgr(result.diff),
        "06_threshold_mask": to_bgr(result.threshold_mask),
        "07_morphology_mask": to_bgr(result.morphology_mask),
        "08_white_key_scoring_diff": to_bgr(result.cleaned_diff),
        "09_black_key_cleaned_diff": to_bgr(result.black_cleaned_diff),
        "10_hand_object_mask": to_bgr(result.hand_mask),
        "11_key_scores": score_map,
        "12_final_overlay": annotated,
    }
    for name, image in images.items():
        cv2.imwrite(str(prefix.with_name(f"{prefix.name}_{name}.png")), image)
    grid = make_debug_grid(original, warped, baseline, result, score_map, annotated)
    cv2.imwrite(str(prefix.with_name(f"{prefix.name}_00_pipeline_grid.png")), grid)

    rows = ["note,midi,is_black,raw_score,smoothed_score,pressed"]
    pressed_midis = {key.midi for key in result.pressed}
    for key in sorted(keys, key=lambda k: k.midi):
        rows.append(
            f"{key.note},{key.midi},{int(key.is_black)},"
            f"{result.raw_scores.get(key.midi, 0.0):.6f},"
            f"{result.scores.get(key.midi, 0.0):.6f},"
            f"{int(key.midi in pressed_midis)}"
        )
    prefix.with_name(f"{prefix.name}_scores.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")

# 지정된 시작 프레임부터 여러 장을 읽어서 원근 변환하고 grayscale + Gaussian blur를 적용한 뒤 median을 냄
# 해당 결과가 손이 없거나 기준이 되는 건반 상태
def build_baseline(
    cap: object,
    perspective: np.ndarray,
    size: tuple[int, int],
    frame_count: int,
    start_frame: int = 0,
    stride: int = 1,
) -> np.ndarray:
    import cv2

    frames = []
    width, height = size
    start_frame = max(0, start_frame)
    stride = max(1, stride)
    for _ in range(frame_count):
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        ok, frame = cap.read()
        if not ok:
            break
        warped = cv2.warpPerspective(frame, perspective, (width, height))
        gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
        frames.append(cv2.GaussianBlur(gray, (5, 5), 0))
        start_frame += stride
    if not frames:
        raise RuntimeError("Could not read frames for baseline")
    return np.median(np.stack(frames, axis=0), axis=0).astype(np.uint8)


# 메인 영상 처리 함수
def process_video(args: argparse.Namespace) -> None:
    import cv2

    # 입력 영상 열기
    video_path = resolve_input_video(args.video)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(
            "OpenCV found the file but could not open it as a video.\n"
            f"Path: {video_path}\n"
            "Common causes: unsupported codec, damaged download, or a path/filename that OpenCV cannot handle.\n"
            "Try renaming the file to ASCII such as youtubes/sample.mp4, or re-encoding it to H.264 MP4."
        )

    # 첫 프레임 읽기. calibration을 새로 찍을 때 사용
    ok, first_frame = cap.read()
    if not ok:
        raise RuntimeError("Could not read first frame")

    # calibration 불러오기 or 새로 만들기
    if args.use_calibration and args.calibration and args.calibration.exists():
        data = load_calibration(args.calibration)
        corners = data["corners"]
        left_note = args.left_note or data.get("left_note", "C3")
        white_key_count = args.white_keys or int(data.get("white_key_count", 52))
    else:
        left_note = args.left_note or "C3"
        white_key_count = args.white_keys or 52
        
        # 건반 모서리 값 사용 
        if args.corners:
            corners = parse_corners(args.corners)
        
        # 전달받은 건반 모서리 값이 없으면 OpenCV 창에서 네 모서리 지정
        else:
            corners = select_corners_interactively(first_frame)
        if args.save_calibration and args.calibration:
            save_calibration(args.calibration, corners, left_note, white_key_count)

    # matrix: 원본 영상 속 건반을 정면화된 건반 이미지로 바꾸는 행렬
    # inverse: 정면화된 건반 좌표를 원본으로 되돌리는 행렬
    matrix, inverse = make_perspective(corners, args.keyboard_width, args.keyboard_height)

    # 건반 영역 생성(실제 음 이름과 각 건반의 화면 좌표)
    keys = build_key_regions(args.keyboard_width, args.keyboard_height, left_note, white_key_count)

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    # 기준 건반 이미지. 손이 없는 상태의 프레임들을 읽어 median으로 만듦. 손/눌림 변화 비교를 위함
    baseline = build_baseline(
        cap,
        matrix,
        (args.keyboard_width, args.keyboard_height),
        args.baseline_frames,
        args.baseline_start_frame,
        args.baseline_stride,
    )
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    # 오디오 필터 준비
    audio_features = None

    # use-audio-filter가 켜져있다면 오디오 분석
    if args.use_audio_filter:
        # 오디오 파일이 따로 있다면 사용, 없을 시엔 입력 영상에서 오디오 읽어옴
        audio_path = resolve_input_video(args.audio) if args.audio else video_path
        audio_features = load_audio_features(audio_path, sample_rate=args.audio_sample_rate, hop_length=args.audio_hop_length)

    # 출력 영상 준비
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    panel_h = args.panel_height

    # 입력 영상의 FPS와 크기를 가져옴
    writer = cv2.VideoWriter(
        str(args.output),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        # 원본 영상 위에 가상 키보드 패널을 붙이기 때문에 높이가 frame_h + panel_h
        (frame_w, frame_h + panel_h),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not open output writer: {args.output}")

    # 디버깅 영상 생성 시, 최종 영상 외에 각 단계 별 디버깅 영상 생성
    debug_writer = None
    if args.debug_video:
        debug_writer = cv2.VideoWriter(
            str(args.debug_video),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (960, 1260),
        )
        if not debug_writer.isOpened():
            raise RuntimeError(f"Could not open debug video writer: {args.debug_video}")

    state: dict[int, float] = {}
    key_by_midi = {key.midi: key for key in keys}

    # 명령어/UI에서 전달받은 설정값을 해당 객체로 모음
    config = DetectionConfig(
        diff_threshold=args.diff_threshold,
        pressed_ratio_threshold=args.pressed_ratio_threshold,
        min_score_to_show=args.min_score,
        black_min_score_to_show=args.black_min_score,
        detect_y_start=args.detect_y_start,
        detect_y_end=args.detect_y_end,
        use_white_contact_gate=not args.no_white_contact_gate,
        white_contact_band=args.white_contact_band,
        change_mode=args.change_mode,
        key_x_margin=args.key_x_margin,
        use_peak_refine=not args.no_peak_refine,
        peak_margin=args.peak_margin,
        black_change_mode=args.black_change_mode,
        black_diff_threshold=args.black_diff_threshold,
        black_pressed_ratio_threshold=args.black_pressed_ratio_threshold,
        black_key_x_margin=args.black_key_x_margin,
        black_peak_margin=args.black_peak_margin,
        plateau_max_keys=args.plateau_max_keys,
        white_plateau_max_keys=args.white_plateau_max_keys if args.white_plateau_max_keys is not None else args.plateau_max_keys,
        black_plateau_max_keys=args.black_plateau_max_keys if args.black_plateau_max_keys is not None else args.plateau_max_keys,
        use_hand_gate=not args.no_hand_gate,
        hand_min_area=args.hand_min_area,
        hand_dilate_iterations=args.hand_dilate_iterations,
        hand_key_overlap_threshold=args.hand_key_overlap_threshold,
        hand_mask_source=args.hand_mask_source,
        hand_black_anchor_iterations=args.hand_black_anchor_iterations,
    )
    events: list[tuple[float, str]] = []
    previous_pressed: set[int] = set()
    frame_index = 0
    debug_frames = set(args.debug_frame or [])

    # 각 프레임 반복 처리
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        # 읽은 프레임 원근 변환
        warped = cv2.warpPerspective(frame, matrix, (args.keyboard_width, args.keyboard_height))
        
        # 영상처리 분석
        result = analyze_frame(warped, baseline, keys, state, config)
        pressed = result.pressed

        # 오디오 분석 결과 존재 시 영상 후보를 한번 더 보정
        if audio_features is not None:

            # pressed가 최종 후보로 바뀜
            pressed = refine_pressed_with_audio(
                pressed=pressed,
                scores=result.scores,
                audio=audio_features,
                video_time=frame_index / fps,
                audio_offset=args.audio_offset,
                chroma_threshold=args.audio_chroma_threshold,
                onset_tolerance=args.audio_onset_tolerance,
                onset_gate=args.audio_onset_gate,
                max_notes=args.audio_max_notes,
                filter_mode=args.audio_filter_mode,
                max_candidates=args.audio_max_candidates,
                max_combo_size=args.audio_max_combo_size,
                audio_weight=args.audio_weight,
            )
            result.pressed = pressed
            pressed_after_audio = {key.midi for key in pressed}
            for midi in list(result.scores):
                key = key_by_midi.get(midi)
                min_score = key_min_score_to_show(key, config) if key is not None else config.min_score_to_show
                
                # 오디오 필터에서 탈락한 후보는 디버그 점수 지도와 최종 overlay가
                # 서로 다르게 보이지 않도록 표시용 smoothed score도 0으로 낮춤
                if result.scores[midi] >= min_score and midi not in pressed_after_audio:
                    result.scores[midi] = 0.0

        # 새로 눌린 음 이벤트 기록
        pressed_midis = {key.midi for key in pressed}
        new_notes = sorted(pressed_midis - previous_pressed)

        # 현재 프레임에서 이전 프레임에는 없던 새로 생긴 음 찾음
        if new_notes:
            # 나중에 key_events.csv에 저장
            events.append((frame_index / fps, " ".join(midi_to_note(midi) for midi in new_notes)))
        
        # 현재 프레임의 눌림 상태를 다음 프레임 비교용 기준으로 저장
        previous_pressed = pressed_midis


        # 결과 화면 만들기

        # 원본 영상 위에 눌린 건반을 색칠
        annotated = draw_pressed_on_original(frame, keys, inverse, pressed_midis)
        
        # 상단 가상 피아노 패널 생성
        panel = draw_virtual_keyboard(frame_w, panel_h, keys, pressed_midis)
        
        # 건반별 점수 지도 생성
        score_map = draw_key_score_map(args.keyboard_width, args.keyboard_height, keys, result.scores, result.raw_scores)
        
        notes_text = ", ".join(midi_to_note(midi) for midi in sorted(pressed_midis)) or "None"
        
        # 가상 피아노 패널에 현재 눌린 음 이름을 씀
        cv2.putText(panel, f"Pressed: {notes_text}", (18, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (20, 20, 20), 2)
        
        # 오디오 필터 여부와 어떤 모드인지 추가 텍스트 표시
        if audio_features is not None:
            cv2.putText(panel, f"Audio filter: {args.audio_filter_mode}" + (" + onset" if args.audio_onset_gate else ""), (18, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (20, 20, 20), 1)
        
        # 가상 피아노 패널과 주석 영상을 세로로 합침
        combined = np.vstack([panel, annotated])
        writer.write(combined)

        # 지정된 디버깅 프레임의 디버깅 이미지 저장
        if frame_index in debug_frames:
            save_debug_outputs(args.debug_dir, frame_index, frame, warped, baseline, result, score_map, annotated, keys)
        if debug_writer:
            debug_grid = make_debug_grid(frame, warped, baseline, result, score_map, annotated)
            debug_grid = cv2.resize(debug_grid, (960, 1260), interpolation=cv2.INTER_AREA)
            debug_writer.write(debug_grid)
        
        # preview 옵션이 켜져있을 시, OpenCV 실시간 미리보기 창 출력 및 프레임 카운터 갱신
        if args.preview:
            cv2.imshow("piano key visualizer", combined)
            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                break
        frame_index += 1

    # 영상 처리 이후 자원 정리
    cap.release()
    writer.release()
    if debug_writer:
        debug_writer.release()
    if args.preview:
        cv2.destroyAllWindows()

    # 이벤트 CSV 저장
    if args.events:
        lines = ["time_seconds,notes"]
        lines.extend(f"{time:.3f},{notes}" for time, notes in events)
        args.events.write_text("\n".join(lines) + "\n", encoding="utf-8")


# 터미널에서 받을 수 있는 명령어 옵션들을 정의하는 함수. args 객체로 변환할 준비까지 함
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Detect pressed piano keys from a fixed-camera video and visualize them.")
    parser.add_argument("--video", type=Path, required=True, help="Input piano performance video")
    parser.add_argument("--output", type=Path, default=Path("output/annotated_piano.mp4"), help="Annotated output video")
    parser.add_argument("--events", type=Path, default=Path("output/key_events.csv"), help="CSV file for newly pressed note events")
    parser.add_argument("--calibration", type=Path, default=Path("calibration.json"), help="Calibration JSON path")
    parser.add_argument("--use-calibration", action="store_true", help="Reuse calibration JSON instead of clicking corners")
    parser.add_argument("--save-calibration", action="store_true", help="Save clicked corners to calibration JSON")
    parser.add_argument("--corners", nargs=4, help="Keyboard corners in TL TR BR BL order, each as x,y")
    parser.add_argument("--left-note", help="Name of the leftmost visible white key, e.g. C3")
    parser.add_argument("--white-keys", type=int, help="Number of visible white keys")
    parser.add_argument("--keyboard-width", type=int, default=1560, help="Warped keyboard width")
    parser.add_argument("--keyboard-height", type=int, default=260, help="Warped keyboard height")
    parser.add_argument("--panel-height", type=int, default=170, help="Virtual keyboard panel height")
    parser.add_argument("--baseline-frames", type=int, default=25, help="Frames used for median background")
    parser.add_argument("--baseline-start-frame", type=int, default=0, help="First video frame used for median background")
    parser.add_argument("--baseline-stride", type=int, default=1, help="Frame interval between median background samples")
    parser.add_argument("--diff-threshold", type=float, default=22.0, help="Pixel difference threshold")
    parser.add_argument("--change-mode", choices=["darken", "abs"], default="darken", help="darken ignores bright lighting changes; abs uses absolute frame difference")
    parser.add_argument("--pressed-ratio-threshold", type=float, default=0.11, help="Minimum key ROI change score")
    parser.add_argument("--black-change-mode", choices=["brighten", "darken", "abs"], default="brighten", help="Change image used for black-key scoring")
    parser.add_argument("--black-diff-threshold", type=float, default=18.0, help="Pixel difference threshold for black-key scoring")
    parser.add_argument("--black-pressed-ratio-threshold", type=float, default=0.07, help="Minimum black-key ROI change score")
    parser.add_argument("--min-score", type=float, default=0.35, help="Smoothed score required to show a key as pressed")
    parser.add_argument("--black-min-score", type=float, default=0.28, help="Smoothed score required to show a black key as pressed")
    parser.add_argument("--detect-y-start", type=float, default=0.32, help="White-key detection band start ratio; increase to ignore top light effects")
    parser.add_argument("--detect-y-end", type=float, default=0.95, help="White-key detection band end ratio")
    parser.add_argument("--no-white-contact-gate", action="store_true", help="Disable lower hand-edge gating for white-key scoring")
    parser.add_argument("--white-contact-band", type=int, default=28, help="Pixel band above the lower hand edge used for white-key scoring")
    parser.add_argument("--key-x-margin", type=float, default=0.18, help="Ignore this ratio from each key's left/right edge when scoring")
    parser.add_argument("--black-key-x-margin", type=float, default=0.08, help="Ignore this ratio from each black key's left/right edge when scoring")
    parser.add_argument("--peak-margin", type=float, default=0.06, help="Required score advantage over neighbor keys for local-peak refinement")
    parser.add_argument("--black-peak-margin", type=float, default=0.02, help="Required score advantage over neighboring black keys")
    parser.add_argument("--plateau-max-keys", type=int, default=4, help="Maximum keys kept from a flat hand-shadow plateau before audio filtering")
    parser.add_argument("--white-plateau-max-keys", type=int, help="Maximum white keys kept from a flat hand-shadow plateau")
    parser.add_argument("--black-plateau-max-keys", type=int, help="Maximum black keys kept from a flat hand-shadow plateau")
    parser.add_argument("--no-peak-refine", action="store_true", help="Disable local peak refinement and use per-key area scores directly")
    parser.add_argument("--no-hand-gate", action="store_true", help="Disable connected hand-object gating")
    parser.add_argument("--hand-min-area", type=int, default=550, help="Minimum connected-component area kept as a hand object")
    parser.add_argument("--hand-dilate-iterations", type=int, default=2, help="Dilation iterations applied to the hand object mask")
    parser.add_argument("--hand-key-overlap-threshold", type=float, default=0.015, help="Minimum overlap ratio between hand mask and key ROI")
    parser.add_argument("--hand-mask-source", choices=["anchored", "anchored_filtered", "white", "black", "both", "skin", "anchored_skin"], default="anchored", help="Mask source used to build hand objects; anchored_filtered removes line-like key artifacts")
    parser.add_argument("--hand-black-anchor-iterations", type=int, default=5, help="How far the white-key hand mask can reach to accept black-key mask components")
    parser.add_argument("--use-audio-filter", action="store_true", help="Use audio chroma/onset to refine visual key candidates")
    parser.add_argument("--audio", type=Path, help="Optional audio file. If omitted, audio is loaded from --video")
    parser.add_argument("--audio-offset", type=float, default=0.0, help="Seconds added to video time when reading audio; use to fix sync drift")
    parser.add_argument("--audio-chroma-threshold", type=float, default=0.18, help="Minimum normalized chroma score required for a candidate pitch class")
    parser.add_argument(
        "--audio-filter-mode",
        choices=["combo", "individual", "soft"],
        default="combo",
        help="combo tests candidate note combinations; individual filters each note independently; soft re-ranks visual candidates without hard removal",
    )
    parser.add_argument("--audio-onset-gate", action="store_true", help="Keep candidates only near detected audio onset times")
    parser.add_argument("--audio-onset-tolerance", type=float, default=0.08, help="Seconds around each onset accepted by --audio-onset-gate")
    parser.add_argument("--audio-max-notes", type=int, default=8, help="Maximum visual candidates retained after audio filtering")
    parser.add_argument("--audio-max-candidates", type=int, default=10, help="Maximum visual candidates considered by combo optimization")
    parser.add_argument("--audio-max-combo-size", type=int, default=5, help="Maximum notes in each tested candidate combination")
    parser.add_argument("--audio-weight", type=float, default=0.72, help="Weight of audio similarity in combo optimization")
    parser.add_argument("--audio-sample-rate", type=int, default=22050, help="Sample rate used for audio analysis")
    parser.add_argument("--audio-hop-length", type=int, default=512, help="Hop length used for audio chroma/onset analysis")
    parser.add_argument("--debug-frame", type=int, action="append", help="Save pipeline images for this frame index; can be used multiple times")
    parser.add_argument("--debug-dir", type=Path, default=Path("output/debug"), help="Directory for debug pipeline images")
    parser.add_argument("--debug-video", type=Path, help="Optional video showing pipeline stages for every frame")
    parser.add_argument("--preview", action="store_true", help="Show live preview while processing")
    return parser

# 실행 진입점
def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.events:
        args.events.parent.mkdir(parents=True, exist_ok=True)
    if args.debug_video:
        args.debug_video.parent.mkdir(parents=True, exist_ok=True)
    process_video(args)


if __name__ == "__main__":
    main()
