# models/__init__.py
# 역할: 사용 가능한 모든 스테레오 모델을 한 곳에서 등록·조회하는 팩토리 모듈.
#       main.py 등 외부 코드가 모델 클래스를 직접 import하지 않고
#       get_model("이름") 한 줄로 인스턴스를 얻을 수 있게 한다.

from .dp_baseline import DPBaseline

# ── 모델 레지스트리 ──────────────────────────────────────────────────
# 새 모델을 추가할 때는 여기에 한 줄만 추가하면 된다.
#   "키(문자열)" : 클래스(인스턴스 아님)
MODEL_REGISTRY = {
    "dp_baseline": DPBaseline,
    # 예시: "dp_census": DPCensus,
    # 예시: "sgm":        SGM,
}


def get_model(name: str):
    """이름으로 모델 인스턴스를 생성해 반환한다.

    Input:
        name (str): MODEL_REGISTRY에 등록된 모델 이름.
                    예) "dp_baseline"

    Output:
        StereoModel 서브클래스의 인스턴스 (기본 하이퍼파라미터로 초기화됨).

    Raises:
        ValueError: 등록되지 않은 이름을 요청했을 때.
    """
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{name}'. Available: {list(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[name]()
