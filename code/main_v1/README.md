# MICCAI2027 실험과 산출물

[논문 개요](../../outlines/outline_v1.md) · [공통 실험 설정](../main_v2/Settings.md)

실험 번호는 기존 분석 순서를 따른다. 논문 절은 각 분석이 연결되는 위치를 나타낸다. 실험 파일과 같은 이름의 폴더에 결과를 저장한다.

| 실행 파일 | 분석 내용 | 논문 절 | 산출물 |
|---|---|---|---|
| [01_concentration](experiments/01_concentration.py) | 이미지·텍스트와 Uniform 기준 집중도 | 2.2 | [표 1](outputs/01_concentration/tables/) |
| [02_modality_gap](experiments/02_modality_gap.py) | Uniform 기준 글로벌·로컬 갭 | 2.4 · 4.2 | [표 2](outputs/02_modality_gap/tables/) |
| [03_cosine](experiments/03_cosine.py) | 원본과 잔차의 코사인 | 2.5 | [표 1](outputs/03_cosine/tables/) |
| [04_noise_reference](experiments/04_noise_reference.py) | 기준 방향과 손상 종점의 상위 문장 | 2.2 · 2.3 | [표 2](outputs/04_noise_reference/tables/) |
| [05_sentence_path](experiments/05_sentence_path.py) | 손상 단계별 문장 순위와 평균 방향 | 2.3 | [표 3](outputs/05_sentence_path/tables/) · [그림 3](outputs/05_sentence_path/figures/) |
| [06_residual_separation](experiments/06_residual_separation.py) | 라벨 양성·음성 집단의 잔차 구분 | 2.5 · 2.7 | [표 5](outputs/06_residual_separation/tables/) · [그림 1](outputs/06_residual_separation/figures/) |
| [07_noise_preference](experiments/07_noise_preference.py) | 질환 선호 일치율과 마진 RMS | 2.6 · 4.3 | [표 2](outputs/07_noise_preference/tables/) · [그림 1](outputs/07_noise_preference/figures/) |
| [08_plane_orthogonality](experiments/08_plane_orthogonality.py) | 글로벌·로컬 이미지 평면과 질환 차벡터의 직교각 | 2.6 | [표 3](outputs/08_plane_orthogonality/tables/) |
| [09_disease_stability](experiments/09_disease_stability.py) | 직교각과 마진 변화·부호 유지의 관계 | 2.7 · 4.5 | [표 4](outputs/09_disease_stability/tables/) · [그림 1](outputs/09_disease_stability/figures/) |
| [10_downscaling](experiments/10_downscaling.py) | 해상도 감소에 따른 이동과 질환 판별력 | 3.2 · 3.3 | [표 8](outputs/10_downscaling/tables/) · [그림 102](outputs/10_downscaling/figures/) · [PDF·HTML 8](outputs/10_downscaling/reports/) · [비교표 4](outputs/10_downscaling/comparisons/tables/) |

## 산출물 범위

- 01–09의 표와 그림에는 기존 파일명과 번호를 유지했다. 02는 이미지 Uniform과 텍스트 토큰 노이즈 기준을 사용한다. 07–09는 Gaussian과 Uniform 경로를 다룬다.
- 10은 1024 기준과 16개 축소 조건에서 Gaussian 기준 평면을 사용한 분석이다. 직접 생성하는 표는 두 모델의 levels, correlations, projection_cos, checks 총 8개다. 비교표 4개, 그림 102개와 보고서 8개는 별도로 작성한 기존 산출물이다.
- 10의 그림은 chexzero, biovil, comparisons로 구분한다. reports에는 PDF와 HTML을 모았다.
- 논문 개요의 아홉 경로와 일곱 기준 방향 전체를 교차 비교하는 실험은 검증 계획에 해당한다.

## 입력과 실행

NIH 공식 test 25,596장과 프롬프트 300개를 사용한다. [공통 캐시](../utils/4_embedding_cache.py)의 EmbeddingCache에서 원본과 손상 단계, 수렴점 표본을 구분해 읽는다. [손상 생성식](../utils/noise.py)과 [전처리](../utils/3_preprocess.py)는 두 모델이 공유한다.

01–09는 기존 캐시를 읽는다. 10은 원본 영상을 읽고 GPU로 다시 인코딩한다. 실행하면 해당 실험의 같은 이름을 가진 산출물이 갱신된다.
