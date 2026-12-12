# 공통 코드

- build_embedding_cache.py: CLIP/CARZero × COCO/NIH의 image, text, noise 캐시 생성. 이미지 배치 256, 텍스트 배치 1024.
- encoders.py: models/encoders.py의 호환 import. 실제 로딩·전처리는 models, NIH 입력·문장은 data/nih.py에서 관리.
- fixed_encoder_analysis.py: main의 고정 인코더 분석. 데이터·모델 공통 구현 호출.
- ../data/cache.py: 원자적 NPZ 저장·읽기.
- ../data/token_cache.py: 길이·특수 토큰·padding을 보존하는 uniform 본문 토큰 생성.
- geometry.py: 평균·노이즈 평면 추정과 `u = alpha*rhat + beta*bhat + v`의 3항 분해. 전체 잔차 v는 두 기준 방향에 직교합니다.
- output.py: 세부 결과를 CSV 한 개와 PNG 한 개로 통합 저장.
- positive_analysis.py: 세 항의 크기·분산·점수 기여, 평균–노이즈 평면 기준 코사인 범위, 성분 제거 후 재정규화 분석.
- coordinate_geometry.py: conformity, imageness, 평면 밖 잔차 크기 계산.

기존 실험·학습·검증 코드와 이전 main/sub는 ../old에 보관합니다.
