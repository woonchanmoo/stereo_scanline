# main.py
# 역할: 스테레오 Disparity 추정 파이프라인의 진입점.
#       커맨드라인 인수로 모델과 샘플을 선택하고, 추론 결과를 results/ 에 저장한다.
#
# 사용 예:
#   python main.py --model dp_baseline --input 000000_10
#   python main.py --model dp_baseline --input all --vis

import argparse
import time
from pathlib import Path

from models import get_model
from utils.loader import load_stereo_pair, load_gt_disparity
from utils.visualization import save_disparity, side_by_side
import cv2


def parse_args():
    """커맨드라인 인수를 파싱한다.

    Output:
        argparse.Namespace 객체. 속성:
            model (str) : 사용할 모델 이름. models/__init__.py 에 등록된 키.
            input (str) : 처리할 샘플 ID (예: "000000_10") 또는 "all".
            out   (str) : 결과를 저장할 최상위 디렉토리. 기본값 "results".
            vis   (bool): True 이면 원본·예측·GT 비교 이미지도 함께 저장.
    """
    p = argparse.ArgumentParser(description="Run stereo disparity estimation on KITTI samples.")
    p.add_argument("--model", default="dp_baseline",
                   help="Model name registered in models/__init__.py (default: dp_baseline)")
    p.add_argument("--input", required=True,
                   help="Sample ID e.g. '000000_10', or 'all' to process every sample")
    p.add_argument("--out", default="results",
                   help="Root output directory (default: results/)")
    p.add_argument("--vis", action="store_true",
                   help="Also save side-by-side visualization (left | pred | GT)")
    return p.parse_args()


def run_single(model, sample_id: str, out_dir: Path, vis: bool):
    """단일 샘플에 대해 추론을 실행하고 결과를 저장한다.

    Input:
        model     (StereoModel): 초기화된 모델 인스턴스.
        sample_id (str)        : KITTI 샘플 ID. 예) "000000_10"
        out_dir   (Path)       : 결과 저장 루트 디렉토리.
        vis       (bool)       : True 이면 비교 이미지도 저장.

    Output:
        disp (np.ndarray): 계산된 Disparity Map. shape=(H,W), dtype=float32.
        (side effect) results/<model.name>/<sample_id>.png 에 컬러 Disparity 저장.
        (side effect) --vis 지정 시 results/<model.name>/<sample_id>_vis.png 에 비교 이미지 저장.

    콘솔 출력:
        [모델명] 샘플ID  처리시간(초)
    """
    # 1. 스테레오 이미지 쌍 로드 (image_2 = left, image_3 = right)
    left, right = load_stereo_pair(sample_id)

    # 2. 모델 추론 + 처리 시간 측정
    t0 = time.perf_counter()
    disp = model.compute(left, right)
    elapsed = time.perf_counter() - t0

    # 3. Disparity Map을 컬러 PNG로 저장
    save_disparity(disp, out_dir / model.name / f"{sample_id}.png")

    # 4. (선택) GT와 나란히 비교한 시각화 이미지 저장
    if vis:
        gt = load_gt_disparity(sample_id)   # disp_occ_0 로드
        panel = side_by_side(left, disp, gt)
        cv2.imwrite(str(out_dir / model.name / f"{sample_id}_vis.png"), panel)

    print(f"[{model.name}] {sample_id}  {elapsed:.2f}s")
    return disp


def main():
    """진입점: 인수 파싱 → 모델 로드 → 샘플 목록 구성 → 순차 추론."""
    args = parse_args()

    # MODEL_REGISTRY에서 모델 인스턴스 생성
    model = get_model(args.model)
    out_dir = Path(args.out)

    # 처리할 샘플 ID 목록 결정
    if args.input == "all":
        # data_scene_flow/training/image_2/ 내 *_10.png 파일을 모두 수집
        ids = sorted(p.stem for p in Path("data_scene_flow/training/image_2").glob("*_10.png"))
    else:
        ids = [args.input]

    # 각 샘플에 대해 순차 처리
    for sid in ids:
        run_single(model, sid, out_dir, args.vis)


if __name__ == "__main__":
    main()
