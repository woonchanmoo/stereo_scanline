# models/dp_baseline.py
# 역할: Dynamic Programming(동적 프로그래밍) 기반 스캔라인 스테레오 매칭의 기본 구현.
#       각 수평 스캔라인(행)을 독립적으로 처리하며,
#       왼쪽 이미지의 각 픽셀이 오른쪽 이미지의 어느 픽셀에 대응하는지를
#       비용 최소화 경로 탐색으로 결정한다.
#
# DP 점화식 (행 단위, i=왼쪽 픽셀 인덱스, j=오른쪽 픽셀 인덱스):
#   C[i, j] = min(
#       C[i,   j-1] + P_occ,          # 왼쪽 픽셀 i 가 오른쪽에서 가려짐 (Left Occlusion)
#       C[i-1, j-1] + dist(i-1, j-1), # 픽셀 i ↔ j 가 매칭됨 (Match)
#       C[i-1, j  ] + P_occ,          # 오른쪽 픽셀 j 가 왼쪽에서 가려짐 (Right Occlusion)
#   )

import numpy as np
from .base_model import StereoModel


class DPBaseline(StereoModel):
    """스캔라인 DP 스테레오 매칭 기본 모델."""

    def __init__(self, max_disp: int = 192, p_occ: float = 0.1, window: int = 1):
        """
        Input:
            max_disp (int)  : 탐색할 최대 Disparity 값(픽셀). 기본값 192.
                              KITTI 도로 장면 기준 적정 범위.
            p_occ (float)   : 가려짐(Occlusion) 패널티. 매칭 대신 가려짐을 선택할 때
                              추가되는 비용. 값이 클수록 가려짐 판정이 줄어든다.
            window (int)    : 비용 계산 시 사용할 반(半) 윈도우 크기.
                              현재 구현은 1(단일 픽셀). 윈도우 SAD로 확장 시 활용.
        """
        self.max_disp = max_disp
        self.p_occ = p_occ
        self.window = window  # 현재는 단일 픽셀 비용만 사용; SAD 확장 시 수정

    @property
    def name(self) -> str:
        return "dp_baseline"

    def compute(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        """전체 이미지에 대해 행(row)별로 DP 스캔라인 매칭을 수행한다.

        Input:
            left  (np.ndarray): 왼쪽 이미지. shape=(H,W) or (H,W,3), dtype=uint8.
            right (np.ndarray): 오른쪽 이미지. shape=(H,W) or (H,W,3), dtype=uint8.

        Output:
            disp (np.ndarray): Disparity Map. shape=(H,W), dtype=float32.
                               disp[r, c] = 행 r, 열 c 픽셀의 Disparity 값(픽셀 단위).
        """
        # 컬러 이미지인 경우 그레이스케일로 변환 (비용 계산에 사용)
        gray_l = self._to_gray(left)
        gray_r = self._to_gray(right)
        H, W = gray_l.shape

        # 결과 Disparity Map 초기화 (0 = 유효하지 않음)
        disp = np.zeros((H, W), dtype=np.float32)

        # 각 스캔라인(행)을 독립적으로 처리
        for row in range(H):
            disp[row] = self._dp_scanline(gray_l[row], gray_r[row], W)

        return disp

    def _dp_scanline(self, row_l: np.ndarray, row_r: np.ndarray, W: int) -> np.ndarray:
        """한 행(scanline)에 대해 DP로 최적 매칭 경로를 구하고 Disparity를 반환한다.

        Input:
            row_l (np.ndarray): 왼쪽 이미지의 한 행. shape=(W,), dtype=float32.
            row_r (np.ndarray): 오른쪽 이미지의 한 행. shape=(W,), dtype=float32.
            W     (int)       : 이미지 가로 픽셀 수.

        Output:
            disp_row (np.ndarray): 해당 행의 Disparity 배열. shape=(W,), dtype=float32.
                                   매칭된 픽셀: disp_row[i] = i - j (왼쪽 - 오른쪽 인덱스).
                                   가려진 픽셀: disp_row[i] = 0.

        알고리즘:
            C[i, j] = 왼쪽 픽셀 1..i 와 오른쪽 픽셀 1..j 를 최적으로 정렬하는 누적 비용.
            b[i, j] = C[i, j] 를 달성한 이전 상태 (MATCH=1, LO=0, RO=2).
            초기값: C[0, 0] = 0, 나머지 = INF (미도달).
            최종 역추적: (W, W) → (0, 0) 방향으로 b 배열을 따라감.
        """
        INF = 1e9  # 도달 불가 셀의 초기 비용

        # ── 비용·역추적 테이블 초기화 ──────────────────────────────
        # 인덱스를 1-based로 사용하므로 크기를 (W+1) × (W+1) 로 잡는다.
        C = np.full((W + 1, W + 1), INF)   # 누적 비용 행렬
        b = np.zeros((W + 1, W + 1), dtype=np.int8)  # 역추적 방향 행렬
        C[0, 0] = 0.0  # 시작점: 아무 픽셀도 처리하지 않은 상태

        # 이동 방향 상수 (b 배열에 저장되는 값)
        MATCH = 1  # C[i-1, j-1] → C[i, j]: 왼쪽 i ↔ 오른쪽 j 매칭
        LO    = 0  # C[i,   j-1] → C[i, j]: 오른쪽 j 건너뜀 (Left Occlusion)
        RO    = 2  # C[i-1, j  ] → C[i, j]: 왼쪽 i 건너뜀 (Right Occlusion)

        # ── DP 테이블 채우기 (순방향) ───────────────────────────────
        for i in range(1, W + 1):       # i: 왼쪽 이미지 픽셀 인덱스 (1-based)
            for j in range(1, W + 1):   # j: 오른쪽 이미지 픽셀 인덱스 (1-based)

                # 세 가지 전이 비용 계산
                cost_lo = C[i, j - 1] + self.p_occ                              # Left Occlusion
                cost_m  = C[i - 1, j - 1] + self._dist(row_l, row_r, i-1, j-1) # Match
                cost_ro = C[i - 1, j] + self.p_occ                              # Right Occlusion

                # 최솟값 선택 후 테이블에 기록
                best = min(cost_lo, cost_m, cost_ro)
                C[i, j] = best

                # 동점이면 MATCH → LO → RO 순으로 우선순위를 준다
                if best == cost_m:
                    b[i, j] = MATCH
                elif best == cost_lo:
                    b[i, j] = LO
                else:
                    b[i, j] = RO

        # ── 역추적 (backtracking) ───────────────────────────────────
        # (W, W) 에서 출발해 (0, 0) 방향으로 이동하며 각 픽셀의 Disparity를 복원한다.
        disp_row = np.zeros(W, dtype=np.float32)
        i, j = W, W
        while i > 0 and j > 0:
            if b[i, j] == MATCH:
                # 왼쪽 픽셀 (i-1) 과 오른쪽 픽셀 (j-1) 이 매칭됨
                # Disparity = 왼쪽 열 인덱스 - 오른쪽 열 인덱스
                disp_row[i - 1] = float(i - j)
                i -= 1
                j -= 1
            elif b[i, j] == LO:
                # 오른쪽 픽셀 j 가 가려짐 → 왼쪽 인덱스는 그대로, 오른쪽만 후퇴
                j -= 1
            else:  # RO
                # 왼쪽 픽셀 i 가 가려짐 → Disparity=0 (기본값 유지), 왼쪽만 후퇴
                i -= 1

        return disp_row

    def _dist(self, row_l: np.ndarray, row_r: np.ndarray, il: int, ir: int) -> float:
        """두 픽셀 간의 매칭 비용(유사도 반대)을 계산한다.

        현재 구현: 단순 밝기 절대 차이 (|L[il] - R[ir]|).
        성능 개선 시 이 메서드만 교체하면 된다.
        예) SAD 윈도우, Census Transform, Sobel 기반 비용 등.

        Input:
            row_l (np.ndarray): 왼쪽 행 픽셀 배열. dtype=float32.
            row_r (np.ndarray): 오른쪽 행 픽셀 배열. dtype=float32.
            il    (int)       : 왼쪽 픽셀의 열 인덱스 (0-based).
            ir    (int)       : 오른쪽 픽셀의 열 인덱스 (0-based).

        Output:
            float: 비용 값. 클수록 두 픽셀이 유사하지 않다는 의미.
        """
        return abs(float(row_l[il]) - float(row_r[ir]))

    @staticmethod
    def _to_gray(img: np.ndarray) -> np.ndarray:
        """BGR 컬러 이미지를 그레이스케일 float32로 변환한다.

        Input:
            img (np.ndarray): 입력 이미지.
                              shape=(H,W) 이면 이미 그레이스케일로 간주.
                              shape=(H,W,3) 이면 BGR 컬러 이미지로 간주.

        Output:
            gray (np.ndarray): 그레이스케일 이미지. shape=(H,W), dtype=float32.
                               픽셀 범위 0.0 ~ 255.0.

        변환 공식 (ITU-R BT.601 Luma):
            Y = 0.299·R + 0.587·G + 0.114·B
            (OpenCV BGR 순서이므로 ch0=B, ch1=G, ch2=R)
        """
        if img.ndim == 2:
            return img.astype(np.float32)
        # OpenCV는 BGR 순서: ch0=Blue, ch1=Green, ch2=Red
        return (0.299 * img[:, :, 2] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 0]).astype(np.float32)
