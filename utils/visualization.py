# utils/visualization.py
# 역할: Disparity Map을 시각화하고 파일로 저장하는 유틸리티.
#       float32 Disparity 값을 컬러맵으로 변환하거나, 원본·예측·GT를 나란히 배치한다.

from pathlib import Path
import cv2
import numpy as np


def colorize(disp: np.ndarray, max_disp: float = None) -> np.ndarray:
    """Disparity Map을 MAGMA 컬러맵 BGR 이미지로 변환한다.

    Input:
        disp     (np.ndarray): Disparity Map. shape=(H,W), dtype=float32.
                               0.0 은 유효하지 않은 픽셀.
        max_disp (float|None): 정규화 기준 최대값. None 이면 disp 내 최댓값을 자동 사용.
                               여러 이미지를 동일 스케일로 비교할 때는 명시적으로 지정한다.

    Output:
        colored (np.ndarray): 컬러맵 적용 이미지. shape=(H,W,3), dtype=uint8, BGR.
                              밝을수록(노랑) Disparity 큰 값, 어두울수록(보라) 작은 값.
    """
    if max_disp is None:
        max_disp = disp.max() if disp.max() > 0 else 1.0

    # 0~1 범위로 정규화 후 0~255 uint8로 변환
    normalized = np.clip(disp / max_disp, 0.0, 1.0)
    uint8 = (normalized * 255).astype(np.uint8)

    return cv2.applyColorMap(uint8, cv2.COLORMAP_MAGMA)


def save_disparity(disp: np.ndarray, path: str | Path, max_disp: float = None) -> None:
    """Disparity Map을 컬러 PNG로 디스크에 저장한다.

    Input:
        disp     (np.ndarray): Disparity Map. shape=(H,W), dtype=float32.
        path     (str|Path)  : 저장할 파일 경로. 예) "results/dp_baseline/000000_10.png"
                               부모 디렉토리가 없으면 자동 생성한다.
        max_disp (float|None): colorize()에 전달할 정규화 기준값.

    Output:
        없음 (side effect: 파일 저장).
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), colorize(disp, max_disp))


def side_by_side(
    left: np.ndarray,
    disp_pred: np.ndarray,
    disp_gt: np.ndarray = None,
    max_disp: float = None,
) -> np.ndarray:
    """원본 이미지, 예측 Disparity, GT Disparity를 가로로 이어붙인 비교 이미지를 만든다.

    Input:
        left      (np.ndarray)     : 왼쪽(기준) 원본 이미지. shape=(H,W,3), dtype=uint8.
        disp_pred (np.ndarray)     : 모델이 예측한 Disparity. shape=(H,W), dtype=float32.
        disp_gt   (np.ndarray|None): GT Disparity. None 이면 포함하지 않는다.
                                     shape=(H,W), dtype=float32.
        max_disp  (float|None)     : 예측·GT 모두에 적용할 공통 정규화 기준값.
                                     None 이면 예측값의 최대값을 사용.

    Output:
        panel (np.ndarray): 가로 결합 이미지.
                            disp_gt 없을 때 shape = (H, W*2, 3).
                            disp_gt 있을 때 shape = (H, W*3, 3).
                            dtype=uint8, BGR.

    패널 순서: [왼쪽 원본] | [예측 Disparity] | [GT Disparity (선택)]
    """
    col_pred = colorize(disp_pred, max_disp)
    panels = [left, col_pred]
    if disp_gt is not None:
        panels.append(colorize(disp_gt, max_disp))
    return np.concatenate(panels, axis=1)
