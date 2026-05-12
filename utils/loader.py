# utils/loader.py
# 역할: KITTI 2015 데이터셋에서 스테레오 이미지 쌍과 GT Disparity를 로드하는 유틸리티.
#       파일 경로 계산, 16-bit PNG 디코딩, 유효 픽셀 마스킹을 담당한다.
#
# KITTI Disparity 인코딩 규칙:
#   - 16-bit PNG(uint16)로 저장. 실제 Disparity = pixel_value / 256.0
#   - pixel_value == 0 인 픽셀은 유효하지 않음(측정 불가 영역).

from pathlib import Path
import cv2
import numpy as np

# 데이터셋 루트: 이 파일 위치(utils/)에서 두 단계 위로 올라가 고정 경로를 설정한다.
DATA_ROOT = Path(__file__).parent.parent / "data_scene_flow" / "training"


def load_stereo_pair(sample_id: str):
    """KITTI 스테레오 쌍(왼쪽·오른쪽 이미지)을 로드한다.

    Input:
        sample_id (str): KITTI 샘플 ID. 형식: "{6자리 번호}_{프레임}"
                         예) "000000_10"

    Output:
        left  (np.ndarray): 왼쪽 이미지 (image_2). shape=(H,W,3), dtype=uint8, BGR.
        right (np.ndarray): 오른쪽 이미지 (image_3). shape=(H,W,3), dtype=uint8, BGR.

    Raises:
        FileNotFoundError: 해당 ID의 이미지 파일이 존재하지 않을 때.
    """
    left  = cv2.imread(str(DATA_ROOT / "image_2" / f"{sample_id}.png"))
    right = cv2.imread(str(DATA_ROOT / "image_3" / f"{sample_id}.png"))
    if left is None or right is None:
        raise FileNotFoundError(f"Stereo pair not found for sample '{sample_id}'")
    return left, right


def load_gt_disparity(sample_id: str, occluded: bool = True) -> np.ndarray:
    """KITTI GT Disparity Map을 로드하고 실수 값으로 디코딩한다.

    Input:
        sample_id (str)  : KITTI 샘플 ID. 예) "000000_10"
        occluded  (bool) : True  → disp_occ_0 사용 (가려진 영역 포함, 학습 목표).
                           False → disp_noc_0 사용 (비가려진 영역만, 엄격한 평가용).

    Output:
        disp (np.ndarray): GT Disparity Map. shape=(H,W), dtype=float32.
                           disp[v, u] = 실제 Disparity 값(픽셀 단위).
                           0.0 = 유효하지 않은 픽셀 (원본 uint16 값이 0인 위치).

    Raises:
        FileNotFoundError: 해당 GT 파일이 존재하지 않을 때.
    """
    folder = "disp_occ_0" if occluded else "disp_noc_0"
    path = DATA_ROOT / folder / f"{sample_id}.png"

    # IMREAD_UNCHANGED: 16-bit PNG를 uint16 그대로 읽기 (기본 imread는 8-bit로 잘림)
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError(f"GT disparity not found: {path}")

    # KITTI 인코딩 해제: uint16 값 / 256.0 = 실제 Disparity(픽셀)
    disp = raw.astype(np.float32) / 256.0

    # 원본 값이 0인 픽셀은 측정 불가 → 명시적으로 0.0으로 유지
    disp[raw == 0] = 0.0

    return disp
