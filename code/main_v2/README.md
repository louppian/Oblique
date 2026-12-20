# MICCAI2027 V2

## NIH 실험 01–07과 CSV 산출물

[연구 개요](../../outlines/outline_v2.md) · [결과](results.md) · [공통 설정](Settings.md)

| 순서 | 기존 실험 | 연구 질문 | CSV 산출물 |
|---|---|---|---|
| [01](experiments/01_robustness.py) | 16 | 손상에 따라 Zero-shot 강건성은 어떻게 달라지는가? | [AUROC, 판정 유지율, 마진](outputs/01_robustness/) |
| [02](experiments/02_distributions.py) | 01–03 | 원본과 손상 기준은 어떻게 분포하는가? | [Modality Gap, 집중도, PCA, 기준 방향 간 각도](outputs/02_distributions/) |
| [03](experiments/03_modality_gap.py) | 04–06 | 분포와 표본 수준의 기하는 어떻게 다른가? | [Global Gap, Local Gap, 평면 기울기](outputs/03_modality_gap/) |
| [04](experiments/04_trajectories.py) | 07–09, 20 | 실제 영상은 예상 수렴점으로 어떻게 이동하는가? | [수렴 경로, 종점, Imageness, 평면 내부 이동](outputs/04_trajectories/) |
| [05](experiments/05_preference.py) | 10–12 | 손상 방향은 어떤 질환 판정을 선호하는가? | [질환 선호, 판정 일치율, 마진 분해](outputs/05_preference/) |
| [06](experiments/06_margin_stability.py) | 13–15, 17 | 결정경계와 손상 경로의 관계가 마진 변화를 설명하는가? | [직교각, 이탈각, 마진 민감도, 상관관계](outputs/06_margin_stability/) |
| [07](experiments/07_decisions.py) | 18–19 | 마진 변화가 실제 강건성에 어떻게 전달되는가? | [경계 거리, 판정 반전, 영상 간 순위 변화](outputs/07_decisions/) |

5개 모델의 결과는 총 710개 CSV로 구성된다. 모델 가중치와 NIH 캐시는 로컬에서 준비한다.

## 실행

`code/main_v2`에서 아래 순서대로 실행한다. 각 파일은 CheXzero, BioViL, BioViL-T, CXR-CLIP-R50, CXR-CLIP-SwinT의 기존 NIH test 임베딩 캐시를 읽는다. 06은 01에서 저장한 질환별 지표를 사용한다.

```powershell
python experiments/01_robustness.py
python experiments/02_distributions.py
python experiments/03_modality_gap.py
python experiments/04_trajectories.py
python experiments/05_preference.py
python experiments/06_margin_stability.py
python experiments/07_decisions.py
```

## 표 읽는 법

- 파일명 앞에 모델명, 경로별 표에는 손상 이름을 붙인다. `k`는 원본 0부터 종점 20까지의 단계다. Downscaling의 `level`은 해상도 s, Contrast 증가의 `alpha_gain`은 α, 나머지 경로의 `level`은 λ다.
- 01의 Macro AUROC는 14질환 평균이다. 판정 유지와 마진 변화에는 No Finding을 포함한다.
- 02의 방향 벡터는 차원별로 저장한다. 03의 텍스트 표본 번호는 프롬프트 순서에 따라 0부터 시작한다. 주각 분포의 구간 폭은 1°다.
- 04의 summary는 종점 각도와 중간 단계의 평균 내부 이동 비율을 비교한다. 전체 이동량이 0인 단계는 에너지 비율을 비워 두고 평균에서 제외한다.
- 05의 양성·음성 집단은 질환별 NIH 라벨로 나눈다.
- 06은 중간 19단계 평균과 종점을 나누어 계산한다. 상수 조건은 제외하고 Spearman ρ와 양측 원시 p값을 기록한다. 이동량이 0이면 이탈각도 미정의다.
- 07의 `distance_bin`은 경계에 가까운 순서로 0–4와 전체 all이다. `g_in/g_out`은 글로벌, `inside_flip/outside_flip`은 로컬 성분별 반전율이다. 순위 전환의 p, n, t는 각각 정순위, 역순위, 동점을 뜻한다. 첫 글자는 원본, 둘째 글자는 손상 후 상태다.
- 이전 실행 파일과 산출물은 [V1 폴더](../main_v1/)에 보관했다. 논문 개요의 기존 실험 번호는 위 표에서 대응시킨다.
