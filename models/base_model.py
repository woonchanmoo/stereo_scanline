# models/base_model.py
# 역할: 모든 스테레오 매칭 모델이 반드시 구현해야 하는 공통 인터페이스를 정의한다.
#       새 알고리즘을 추가할 때는 이 클래스를 상속하고 name / compute 를 구현하면 된다.
#       인터페이스를 통일함으로써 main.py · evaluate.py가 모델 종류와 무관하게 동작한다.

from abc import ABC, abstractmethod
import numpy as np


class StereoModel(ABC):
    """스테레오 Disparity 추정 모델의 추상 베이스 클래스.

    새 모델 추가 방법:
      1. models/my_model.py 를 만들고 StereoModel 을 상속한다.
      2. name 프로퍼티와 compute() 메서드를 구현한다.
      3. models/__init__.py 의 MODEL_REGISTRY 에 등록한다.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """모델의 고유 식별자 문자열.

        Output:
            str: 모델 이름. 결과 파일 경로(results/<name>/)에도 그대로 사용된다.
                 공백 없이 소문자 + 밑줄 권장. 예) "dp_baseline", "sgm_v2"
        """
        ...

    @abstractmethod
    def compute(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        """좌·우 이미지 쌍으로부터 왼쪽 이미지 기준 Disparity Map을 계산한다.

        Input:
            left  (np.ndarray): 왼쪽(기준) 이미지. image_2 에서 로드한 값.
                                shape = (H, W) 또는 (H, W, 3), dtype = uint8.
            right (np.ndarray): 오른쪽(타겟) 이미지. image_3 에서 로드한 값.
                                shape = (H, W) 또는 (H, W, 3), dtype = uint8.

        Output:
            disp (np.ndarray): 왼쪽 이미지 픽셀 기준 Disparity Map.
                               shape = (H, W), dtype = float32.
                               값의 의미: disp[v, u] = 왼쪽 픽셀 u 에 대응하는
                               오른쪽 픽셀까지의 수평 거리(픽셀 단위).
                               0.0 은 유효하지 않은(매칭 불가) 픽셀을 나타낸다.
        """
        ...
