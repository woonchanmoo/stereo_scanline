# evaluate.py
# 역할: main.py 로 생성한 예측 Disparity Map을 KITTI GT와 비교해 성능 지표를 계산한다.
#       단일 파일 또는 디렉토리 전체를 평가할 수 있으며, 지표 평균도 출력한다.
#
# 주요 지표:
#   Bad-N Error : |예측 - GT| >= N 픽셀인 유효 픽셀의 비율(%). KITTI 공식 지표.
#   EPE         : End-Point Error. 유효 픽셀에 대한 평균 절대 오차(픽셀 단위).
#
# 사용 예:
#   python evaluate.py --pred results/dp_baseline/ --thresh 3
#   python evaluate.py --pred results/dp_baseline/000000_10.png

import argparse
from pathlib import Path

import cv2
import numpy as np


def load_pred(path: str) -> np.ndarray:
    """저장된 예측 Disparity PNG를 float32 배열로 로드한다.

    Input:
        path (str): 예측 Disparity 파일 경로.
                    16-bit PNG (uint16) 이면 KITTI GT와 동일한 방식으로 디코딩.
                    8-bit PNG 이면 그대로 float32 변환 (colormap 결과 등).

    Output:
        disp (np.ndarray): Disparity Map. shape=(H,W), dtype=float32.

    Raises:
        FileNotFoundError: 파일을 찾을 수 없을 때.

    주의:
        정확한 평가를 위해 예측값은 16-bit PNG(pixel = disp * 256)로 저장하는 것을 권장.
        컬러맵이 적용된 8-bit PNG는 역변환이 불가능하므로 오차가 발생한다.
    """
    raw = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError(path)
    if raw.dtype == np.uint16:
        # KITTI 인코딩: 실제 값 = uint16 / 256.0
        return raw.astype(np.float32) / 256.0
    return raw.astype(np.float32)


def load_gt(sample_id: str, occluded: bool = True) -> np.ndarray:
    """GT Disparity를 로드한다 (utils.loader 위임).

    Input:
        sample_id (str)  : KITTI 샘플 ID. 예) "000000_10"
        occluded  (bool) : True → disp_occ_0 (기본), False → disp_noc_0.

    Output:
        gt (np.ndarray): GT Disparity Map. shape=(H,W), dtype=float32.
                         0.0 은 유효하지 않은 픽셀.
    """
    from utils.loader import load_gt_disparity
    return load_gt_disparity(sample_id, occluded)


def bad_pixel_error(pred: np.ndarray, gt: np.ndarray, thresh: float = 3.0) -> float:
    """Bad-Pixel Error를 계산한다.

    유효 픽셀(gt > 0) 중에서 예측 오차가 thresh 픽셀 이상인 비율.
    KITTI 공식 벤치마크의 주요 지표 (thresh=3 이면 Bad-3 Error).

    Input:
        pred   (np.ndarray): 예측 Disparity. shape=(H,W), dtype=float32.
        gt     (np.ndarray): GT Disparity.   shape=(H,W), dtype=float32. 0=무효.
        thresh (float)     : 오류로 판정할 최솟값(픽셀). 기본값 3.0.

    Output:
        float: Bad-Pixel Error (%). 0~100 사이 값.
               유효 픽셀이 없으면 float('nan') 반환.
    """
    mask = gt > 0  # GT 값이 0인 픽셀은 평가에서 제외
    if mask.sum() == 0:
        return float("nan")
    err = np.abs(pred[mask] - gt[mask])
    return float((err >= thresh).mean()) * 100.0


def epe(pred: np.ndarray, gt: np.ndarray) -> float:
    """End-Point Error(평균 절대 오차)를 계산한다.

    유효 픽셀(gt > 0) 전체에 대한 |pred - gt| 의 평균.

    Input:
        pred (np.ndarray): 예측 Disparity. shape=(H,W), dtype=float32.
        gt   (np.ndarray): GT Disparity.   shape=(H,W), dtype=float32. 0=무효.

    Output:
        float: EPE 값(픽셀 단위). 낮을수록 좋음.
               유효 픽셀이 없으면 float('nan') 반환.
    """
    mask = gt > 0
    if mask.sum() == 0:
        return float("nan")
    return float(np.abs(pred[mask] - gt[mask]).mean())


def evaluate_sample(pred_path: str, sample_id: str, thresh: float = 3.0) -> dict:
    """단일 샘플의 예측 결과를 GT와 비교해 지표 딕셔너리를 반환한다.

    Input:
        pred_path (str)  : 예측 Disparity 파일 경로.
        sample_id (str)  : KITTI 샘플 ID (GT 로드에 사용). 예) "000000_10"
        thresh    (float): Bad-Pixel 판정 임계값(픽셀).

    Output:
        dict: {
            "sample"   : sample_id,
            "bad_px_%" : Bad-Pixel Error (%),
            "epe"      : End-Point Error (픽셀),
        }
    """
    pred = load_pred(pred_path)
    gt = load_gt(sample_id)
    return {
        "sample":    sample_id,
        "bad_px_%":  bad_pixel_error(pred, gt, thresh),
        "epe":       epe(pred, gt),
    }


def parse_args():
    """커맨드라인 인수를 파싱한다.

    Output:
        argparse.Namespace 객체. 속성:
            pred   (str)  : 평가할 예측 PNG 파일 경로 또는 디렉토리 경로.
            model  (str)  : 모델 이름 (현재는 출력 레이블로만 사용).
            thresh (float): Bad-Pixel 판정 임계값. 기본값 3.0.
            split  (str)  : "occ" (가려진 포함) 또는 "noc" (비가려진만). 기본값 "occ".
    """
    p = argparse.ArgumentParser(description="Evaluate predicted disparity against KITTI GT.")
    p.add_argument("--pred",   required=True,
                   help="Path to predicted disparity PNG, or directory containing *_10.png files")
    p.add_argument("--model",  default="dp_baseline",
                   help="Model name label for display (default: dp_baseline)")
    p.add_argument("--thresh", type=float, default=3.0,
                   help="Bad-pixel threshold in pixels (default: 3.0)")
    p.add_argument("--split",  default="occ", choices=["occ", "noc"],
                   help="GT split: 'occ' = disp_occ_0 (default), 'noc' = disp_noc_0")
    return p.parse_args()


def main():
    """진입점: 인수 파싱 → 파일 목록 구성 → 샘플별 평가 → 평균 출력."""
    args = parse_args()
    pred_path = Path(args.pred)

    # 디렉토리이면 *_10.png 파일을 모두 수집, 단일 파일이면 그것만 처리
    if pred_path.is_dir():
        files = sorted(pred_path.glob("*_10.png"))
    else:
        files = [pred_path]

    results = []
    for f in files:
        sample_id = f.stem  # 파일명에서 확장자 제거: "000000_10"
        r = evaluate_sample(str(f), sample_id, args.thresh)
        results.append(r)
        print(f"  {r['sample']}  bad-{args.thresh:.0f}: {r['bad_px_%']:.2f}%  EPE: {r['epe']:.3f}")

    # 여러 샘플 평가 시 전체 평균 출력
    if len(results) > 1:
        avg_bad = np.mean([r["bad_px_%"] for r in results])
        avg_epe = np.mean([r["epe"]      for r in results])
        print(f"\n{'─' * 45}")
        print(f"  Average  bad-{args.thresh:.0f}: {avg_bad:.2f}%  EPE: {avg_epe:.3f}")


if __name__ == "__main__":
    main()
