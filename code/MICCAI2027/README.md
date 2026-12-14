# MICCAI2027

[결과와 해석](Results.md)

[공통 실험 세팅](Settings.md) · NIH 공식 test, 원본 전체 시야, 1024 → 중간 해상도 → CheXzero 224 / BioViL 480.

1–5번은 300개 개별 문장에 대한 모달리티 분석, 6–9번은 15개 항목의 긍정·부정 쌍 분석이다. 글로벌·로컬은 평면의 기준이다.

| 번호 | 실험 | 코드 | 산출물 |
| --- | --- | --- | --- |
| 1 | 평균 집중도 | [Python](code/1_concentration.py) | [폴더](outputs/1_concentration) |
| 2 | 글로벌·로컬 이미지–텍스트 평면 배치 | [Python](code/2_modality_gap.py) | [폴더](outputs/2_modality_gap) |
| 3 | 글로벌 잔차의 이미지–문장 코사인 | [Python](code/3_cosine.py) | [폴더](outputs/3_cosine) |
| 4 | 순수 노이즈의 개별 문장 순위 | [Python](code/4_noise_reference.py) | [폴더](outputs/4_noise_reference) |
| 5 | 손상 비율별 문장 순위·평균 방향 | [Python](code/5_sentence_path.py) | [폴더](outputs/5_sentence_path) |
| 6 | 글로벌 잔차의 항목별 라벨 집단 구분 | [Python](code/6_residual_separation.py) | [폴더](outputs/6_residual_separation) |
| 7 | 항목별 선택 일치율·글로벌 노이즈 항 RMS | [Python](code/7_noise_preference.py) | [폴더](outputs/7_noise_preference) |
| 8 | 글로벌·로컬 평면과 항목별 차벡터 각도 | [Python](code/8_plane_orthogonality.py) | [폴더](outputs/8_plane_orthogonality) |
| 9 | 글로벌·로컬 직교각과 손상 안정성 | [Python](code/9_disease_stability.py) | [폴더](outputs/9_disease_stability) |

2번은 글로벌·로컬 이미지–텍스트 주각을 비교하고, 8·9번은 같은 항목별 차벡터에 대해 글로벌·로컬 직교각과 실제 안정성을 비교한다. 3·6번은 공통 평균·노이즈 성분 제거의 효과를 보므로 글로벌 잔차를 사용한다.

각 섹션의 Python 파일 하나가 해당 표·그림을 생성한다. `6_table2_cosine.csv`는 표 6-2, `6_figure1_residual_directions.png`는 그림 6-1에 대응한다. 숫자는 계산 정밀도를 유지한 뒤 출력에서 소수점 넷째 자리로 반올림한다.

공통 입력 생성 진입점은 code/common_inputs.py이다. CUDA 환경에서 직접 실행하면 clean, 분포별 손상 20수준, 중간 해상도별 단위 임베딩을 생성한다. 1–9번 분석은 이 이미지 캐시와 기존 300문장 텍스트 캐시를 사용해 outputs_common에 결과를 기록한다. 위 표의 outputs는 기존 전처리로 측정한 결과이다.
## 10. 다운스케일링 이동과 긍정·부정 마진 보존

[10_downscaling.py](code/10_downscaling.py)를 CUDA 환경에서 인자 없이 한 번 실행한다. 두 모델을 순차 처리하며 이미지 임베딩은 메모리에서만 사용한다. 기존 300문장 텍스트 출력만 읽는다. 1024 clean 평균과 첫 1,000개 순수 가우시안의 평균 방향을 고정해 17개 해상도와 가우시안 혼합 20단계를 같은 기준으로 평가한다. 가우시안의 λ=0은 scale=1024 행이다.

결과 위치는 outputs_common/10_downscaling이다. 모델별 levels 표에서 항목별 AUROC, 14질환 macro AUROC, 마진 변화의 정규화 RMS·부호 유지율, 세 항 및 잔차 길이·방향 항의 평균과 RMS를 확인한다. step_dot_rms는 바로 앞 단계 대비 차벡터 방향의 정규화 마진 변화이고, bound는 로컬 평면 안팎 이동으로 계산한 표본별 상한의 평균이다. plane_energy_fraction은 전체 이동 제곱합 중 로컬 평면 안의 비율이다. correlations는 해상도별 15항목의 직교각과 점수 변화 사이 Spearman 상관이다.

projection_cos는 영상별 인접 이동들이 생성하는 공간에 투영된 단위 차벡터의 길이를 영상 전체에서 평균한다. scale·gaussian·joint 열은 각각 해상도 경로, 노이즈 경로, 두 공간의 합이다. 0이면 해당 공간과 직교하며 그 경로의 마진이 보존된다. checks는 표본별 3항 복원 오차, 잔차 길이·방향 복원 오차, 로컬 상한 초과량의 최댓값이다.

10번에서 기준 노이즈 1,000개는 stream 0, 평가용 가우시안은 stream 1이다. checks의 중복 경로 검산은 CheXzero 224, BioViL 480과 1024를 비교한다. 상관 표는 중복 경로와 기준점을 제외하고 손상별 정규화·상대 마진 변화와 선택 유지율의 ρ와 p를 기록한다. 상수 입력은 NaN이다. levels의 normalized_rms는 각 성분을 차벡터 길이로 나눈 RMS이며 bound_rms는 표본별 로컬 상한의 RMS이다. projection_cos는 평균 투영 길이, 평균 제곱 길이, 평균 유효 차원과 차원 비율을 담는다. joint_max_violation은 두 개별 투영 길이 중 큰 값이 결합 투영 길이를 초과한 최대량이다.
