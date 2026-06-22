# Piano Key Visualizer

고정 카메라로 촬영된 피아노 연주 영상에서 눌린 건반 후보를 검출하고, 원본 영상과 상단 가상 피아노 위에 표시하는 영상처리 프로젝트입니다.

초기 목표는 피아노 연주 영상에서 악보를 추출하는 것이었지만, 최종 구현 범위는 고전 영상처리 기법을 중심으로 한 **눌린 건반 후보 검출 및 시각화**로 조정했습니다.

## 주요 기능

- 피아노 건반 네 꼭짓점 기반 원근 보정
- 기준 배경 프레임을 이용한 median baseline 생성
- 흰 건반과 검은 건반의 변화 방향을 분리한 차영상 계산
- threshold, morphology, connected components 기반 손 객체 마스크 생성
- 손 하단 접촉부 중심의 흰 건반 점수 계산
- 검은 건반 전용 점수 계산 및 후보 정제
- local peak, plateau 제한, temporal smoothing 기반 후보 안정화
- 선택적 오디오 chroma 기반 soft re-ranking
- 최종 overlay 영상, 상단 가상 건반, 이벤트 CSV, 단계별 디버그 이미지/영상 생성
- Tkinter 기반 파라미터 조정 UI 제공


## 처리 파이프라인

1. 입력 영상을 OpenCV로 읽고 calibration 정보를 불러옴
2. 건반 네 꼭짓점을 기준으로 perspective transform을 적용
3. 화면에 보이는 흰 건반 개수와 왼쪽 기준 음을 바탕으로 건반별 ROI를 생성
4. 손이 없는 여러 기준 프레임을 이용해 median baseline을 만듦
5. 현재 프레임을 grayscale로 변환하고 Gaussian blur를 적용
6. 현재 프레임과 baseline의 차영상을 계산
   - 흰 건반: `white_diff = baseline_gray - current_gray`
   - 검은 건반: `black_diff = current_gray - baseline_gray`
7. threshold로 변화가 큰 영역만 이진 마스크로 남김
8. morphology open/close로 작은 잡음을 제거하고 끊긴 영역을 연결
9. connected components로 손 객체 마스크를 생성
10. 손 마스크와 겹치는 건반만 점수 계산 대상으로 사용
11. 건반별 raw score, local peak, plateau 제한, smoothing을 적용
12. 선택적으로 오디오 chroma 정보를 이용해 후보 점수를 보정
13. 최종 눌림 후보를 원본 영상과 가상 피아노 위에 표시

## 사용한 주요 기법

| 구분 | 사용 기법 |
|---|---|
| 좌표 보정 | Perspective transform, inverse perspective transform |
| 전처리 | Grayscale 변환, Gaussian blur |
| 배경 모델 | Median baseline |
| 변화 검출 | Directional frame differencing, threshold |
| 마스크 정제 | Morphology open/close |
| 손 객체 추출 | Connected components |
| 후보 정제 | ROI scoring, local peak, plateau filtering, temporal smoothing |
| 오디오 보조 | librosa chroma feature 기반 soft re-ranking |

## 프로젝트 구조

```text
.
├─ piano_key_visualizer.py      # 메인 영상처리 파이프라인
├─ settings_ui.py               # Tkinter 기반 설정 UI
├─ run_settings_ui.bat          # UI 실행용 배치 파일
├─ requirements.txt             # 필요 라이브러리 목록
├─ calibration.json             # 최종 실험 영상 기준 건반 보정값
├─ RUN_README.md                # 간단 실행 방법
├─ UI_README.md                 # UI 설명
├─ tests/
│  └─ test_key_layout.py
└─ output/                      # 실행 결과 저장 위치, GitHub 업로드 제외 권장
```

## 설치

Python 3.10 이상을 권장.

```powershell
python -m pip install -r requirements.txt
```

필요 라이브러리:

```text
numpy
opencv-python
librosa
soundfile
scipy
```

## UI로 실행하기

```powershell
python settings_ui.py
```

또는 Windows에서 배치 파일을 실행.

```powershell
run_settings_ui.bat
```

UI 사용 흐름:

1. `Video`에 분석할 피아노 연주 영상을 선택
2. `Calibration`에 `calibration.json`을 선택
3. `Use calibration`을 체크
4. 필요한 경우 `Frame Picker`에서 프레임을 이동
5. `Set Debug`로 디버그 프레임을 지정
6. `Save debug for selected frame`을 체크하면 해당 프레임의 단계별 이미지를 저장
7. 전체 디버그 영상을 만들려면 `Save full debug video`를 체크
8. `Run`을 눌러 실행

영상이 바뀌었거나 보정값을 다시 만들고 싶다면 `Baseline + Corners`를 누른 뒤 건반 네 꼭짓점을 클릭. 이때 현재 프레임 번호가 baseline 시작 프레임으로 설정되고, 클릭한 꼭짓점과 `Left note`, `White keys` 값이 `calibration.json`에 저장

## 명령어로 실행하기

아래는 최종 실험에 사용한 설정 예시. 각자 환경에 맞게 영상 경로만 수정하면 됨

```powershell
python piano_key_visualizer.py --video .\youtubes\FlowerDance_Bright.mp4 --output .\output\annotated_piano.mp4 --events .\output\key_events.csv --calibration .\calibration.json --baseline-start-frame 1439 --baseline-frames 11 --baseline-stride 1 --change-mode darken --black-change-mode brighten --hand-mask-source anchored_filtered --diff-threshold 26.0 --black-diff-threshold 22.0 --pressed-ratio-threshold 0.008 --black-pressed-ratio-threshold 0.06 --min-score 0.28 --black-min-score 0.3 --detect-y-start 0.32 --detect-y-end 0.95 --white-contact-band 44 --key-x-margin 0.24 --black-key-x-margin 0.1 --peak-margin 0.05 --black-peak-margin 0.04 --plateau-max-keys 4 --white-plateau-max-keys 1 --black-plateau-max-keys 5 --hand-min-area 300 --hand-dilate-iterations 0 --hand-key-overlap-threshold 0.015 --hand-black-anchor-iterations 3 --use-calibration --use-audio-filter --audio-filter-mode soft --audio-offset 0.0 --audio-chroma-threshold 0.18 --audio-onset-tolerance 0.08 --audio-max-notes 12 --audio-max-candidates 14 --audio-max-combo-size 5 --audio-weight 0.3 --audio-sample-rate 22050 --audio-hop-length 512 --debug-frame 300 --debug-video .\output\debug\pipeline_debug.mp4
```

디버그 영상이 필요 없다면 `--debug-video .\output\debug\pipeline_debug.mp4` 옵션을 제거

디버그 이미지가 필요 없다면 `--debug-frame 300` 옵션을 제거

## 최종 파라미터

| 구분 | 파라미터 | 값 |
|---|---|---:|
| 기준 배경 | `baseline-start-frame` | `1439` |
| 기준 배경 | `baseline-frames` | `11` |
| 기준 배경 | `baseline-stride` | `1` |
| 차영상 | `change-mode` | `darken` |
| 차영상 | `black-change-mode` | `brighten` |
| 손 마스크 | `hand-mask-source` | `anchored_filtered` |
| 흰 건반 | `diff-threshold` | `26.0` |
| 검은 건반 | `black-diff-threshold` | `22.0` |
| 흰 건반 | `pressed-ratio-threshold` | `0.008` |
| 검은 건반 | `black-pressed-ratio-threshold` | `0.06` |
| 최종 표시 | `min-score` | `0.28` |
| 최종 표시 | `black-min-score` | `0.3` |
| 검출 영역 | `detect-y-start` | `0.32` |
| 검출 영역 | `detect-y-end` | `0.95` |
| 흰 건반 접촉부 | `white-contact-band` | `44` |
| ROI | `key-x-margin` | `0.24` |
| ROI | `black-key-x-margin` | `0.1` |
| 후보 정제 | `peak-margin` | `0.05` |
| 후보 정제 | `black-peak-margin` | `0.04` |
| 후보 정제 | `white-plateau-max-keys` | `1` |
| 후보 정제 | `black-plateau-max-keys` | `5` |
| 손 마스크 | `hand-min-area` | `300` |
| 손 마스크 | `hand-dilate-iterations` | `0` |
| 손 마스크 | `hand-key-overlap-threshold` | `0.015` |
| 손 마스크 | `hand-black-anchor-iterations` | `3` |
| 오디오 | `audio-filter-mode` | `soft` |
| 오디오 | `audio-chroma-threshold` | `0.18` |
| 오디오 | `audio-weight` | `0.3` |
| 오디오 | `audio-sample-rate` | `22050` |
| 오디오 | `audio-hop-length` | `512` |

## 출력 파일

| 파일 | 설명 |
|---|---|
| `output/annotated_piano.mp4` | 최종 눌림 후보가 표시된 영상 |
| `output/key_events.csv` | 새롭게 눌린 건반 이벤트 |
| `output/debug/frame_000300_00_pipeline_grid.png` | 특정 프레임의 전체 파이프라인 디버그 이미지 |
| `output/debug/pipeline_debug.mp4` | 전체 영상의 디버그 파이프라인 영상 |

`output/`, `youtubes/`, 시연 영상, 보고서 PDF 등은 파일 크기와 저작권 문제 때문에 GitHub 저장소에는 포함하지 않는 것을 권장.

## 참고 자료

- 영상정보처리 수업 강의자료
- OpenCV 공식 문서
- librosa 공식 문서: https://librosa.org/doc/latest/
- Brian McFee et al., "librosa: Audio and music signal analysis in Python", Proceedings of the 14th Python in Science Conference, 2015.

## 한계

- 입력 영상의 시점, 밝기, 조명 분포에 따라 결과 품질이 달라짐
- 손가락이 실제로 건반을 누른 상태와 건반 위에 떠 있는 상태를 항상 구분할 수는 없음
- 손바닥이 넓게 걸친 경우 인접 흰 건반의 그림자가 후보로 남을 수 있음
