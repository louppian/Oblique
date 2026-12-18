## 5 Results

NIH ChestX-ray14 test 25,596장에서 같은 영상의 손상 전후를 비교했다. Macro AUROC는 14개 질환의 평균이고, 판정 유지율과 마진 변화는 No Finding을 포함한 15개 항목을 대상으로 했다. 선그래프의 가로축은 원본 0부터 종점 20까지의 단계다. 같은 단계에서도 손상별 강도 단위가 다르다.

### 5.1 Zero-Shot Robustness across Corruptions

9개 경로의 10단계에 같은 가중치를 부여했다. 평균 Macro AUROC는 CXR-CLIP-R50이 가장 높았고, 평균 판정 유지율은 CheXzero가 가장 높았다.

| 모델 | 원본 Macro AUROC | 10단계 Macro AUROC | 하락량 | 10단계 판정 유지율 |
|---|---:|---:|---:|---:|
| CheXzero | 0.6736 | 0.6155 | 0.0581 | 77.09% |
| BioViL | 0.6962 | 0.5909 | 0.1053 | 68.78% |
| BioViL-T | 0.6637 | 0.5764 | 0.0873 | 70.60% |
| CXR-CLIP-R50 | 0.7009 | 0.6258 | 0.0751 | 73.33% |
| CXR-CLIP-SwinT | 0.6945 | 0.6112 | 0.0833 | 75.65% |

원본 판정을 많이 유지한 모델이 양성과 음성도 더 잘 구분할까? Downscaling 10단계에서 CheXzero는 원본 판정의 **98.7%**, BioViL은 **84.7%**를 유지했다. 같은 단계의 Macro AUROC는 각각 **0.675와 0.671**로 가까웠다.

![9개 손상 경로의 단계별 Macro AUROC · 9개 손상 경로의 단계별 원본 판정 유지율](figures/section_1.png)

Gaussian 10단계에서는 두 지표의 차이가 함께 나타났다. CheXzero와 BioViL의 Macro AUROC는 각각 0.622와 0.520, 판정 유지율은 77.6%와 50.0%였다. 같은 두 모델에서도 손상에 따라 달라지는 이 차이를 이해하기 위해 먼저 원본과 손상 입력의 위치를 비교했다.

[단계별 AUROC·판정 유지율·마진 CSV](outputs/01_robustness/) · 실험 1

### 5.2 Embedding Distributions and Reference Directions

원본 이미지와 텍스트의 평균 거리는 CheXzero에서 더 컸고, 평균 방향 사이의 각도는 BioViL에서 더 컸다. 평균 거리에는 두 분포의 집중도도 반영된다.

| 모델 | 이미지 집중도 | 텍스트 집중도 | Modality Gap | 평균 방향각 |
|---|---:|---:|---:|---:|
| CheXzero | 0.849 | 0.934 | 0.907 | 60.9° |
| BioViL | 0.300 | 0.606 | 0.642 | 83.0° |
| BioViL-T | 0.396 | 0.570 | 0.674 | 86.6° |
| CXR-CLIP-R50 | 0.452 | 0.723 | 0.741 | 74.1° |
| CXR-CLIP-SwinT | 0.467 | 0.697 | 0.732 | 75.0° |

![NIH와 일곱 독립 기준의 원본 임베딩 공간 방향각](figures/section_2.png)

Gaussian과 Uniform은 CheXzero에서 1.1°, BioViL에서 8.8° 떨어져 있었다. Gaussian과 Solid gray 사이의 각도는 각각 **13.2°와 90.7°**였다. 같은 기대 밝기에서도 픽셀마다 밝기를 뽑는 입력과 영상 전체가 한 밝기를 공유하는 입력 사이의 차이가 모델별로 달랐다.

[집중도·평균 방향·PCA·각도 CSV](outputs/02_distributions/) · 실험 2

### 5.3 Global and Local Gaps

원본 평균과 기준 방향으로 구성한 평면의 배치가 개별 영상과 문장에서도 유지되는지 살펴봤다. 그림에서 Global은 이미지·텍스트 글로벌 평면 사이의 주각이고, Local은 영상·문장 조합별 로컬 평면 사이 주각의 평균이다. 숫자 1과 2는 첫째와 둘째 주각을 뜻한다.

![일곱 기준별 Global과 Local의 두 주각](figures/section_3.png)

Gaussian 기준에서 CheXzero의 첫 주각은 Global **57.9°**, Local 평균 **81.5°**였다. BioViL은 각각 **47.3°와 48.1°**로 가까웠지만, 로컬 첫 주각의 5–95백분위 구간은 32–58°였다. 평균이 비슷해도 개별 영상과 문장이 만드는 각도에는 차이가 있었다.

[주각 분포·공유 축·평면 기울기 CSV](outputs/03_modality_gap/) · 실험 3

### 5.4 Corruption Trajectories and Plane Geometry

예상 수렴점에 가까워지는 과정은 손상마다 달랐다. 위쪽 패널은 단계별 영상 평균과 예상 수렴점 사이 각도, 아래쪽 패널은 원본 평균 방향을 1, 예상 수렴점을 0으로 놓은 Imageness의 영상별 평균이다.

![단계별 평균 방향과 예상 수렴점 사이 각도 · 9개 경로의 단계별 평균 Imageness](figures/section_4.png)

종점에 가장 가까운 기준과 중간 19단계의 변위를 가장 많이 포함한 평면을 따로 비교했다. 아래는 두 기준이 달라지는 사례다. G와 L은 각각 글로벌·로컬 평면을 나타낸다.

| 모델 · 손상 | 예상 수렴점 | 종점 최근접 기준과 각도 | 중간 최대 G / L |
|---|---|---|---|
| CheXzero · Contrast 증가 | Salt-and-pepper | Solid gray · 40.2° | Gaussian / Gaussian |
| BioViL · Contrast 증가 | Salt-and-pepper | Solid gray · 49.5° | Salt-and-pepper / Salt-and-pepper |
| BioViL · Contrast 감소 | Solid gray | Solid gray · 9.7° | Grid / Grid |

Contrast 증가의 종점은 두 모델 모두 최근접 기준과도 40° 이상 떨어져 있었다. 반면 BioViL의 Contrast 감소는 종점이 Solid gray와 가까웠지만, 중간 이동의 로컬 평면 내부 비율은 Grid가 **24.9%**, Solid gray가 **19.1%**였다. 종점의 위치와 그곳까지의 이동은 서로 다른 정보를 준다.

[단계별 경로·Imageness·일곱 평면 비교 CSV](outputs/04_trajectories/) · 실험 4

### 5.5 Disease Preferences and Margin Decomposition

해부학적 구조가 사라진 입력에서도 긍정과 부정 프롬프트의 점수 차이가 남았다. 파란색은 긍정, 주황색은 부정 프롬프트의 점수가 더 높은 경우다.

색상 범위는 모델별 최대 절댓값에 맞췄다. 모델 간 크기 비교에는 각 셀의 수치를 사용한다.

![모델별 일곱 기준 방향에서 15개 항목의 프롬프트 선호](figures/section_5.png)

Gaussian 기준에서 CheXzero는 폐렴에 긍정, 결절에 부정을 선호했다. BioViL은 두 항목에서 반대의 선호를 보였다. 실제 영상의 판정이 Gaussian 기준의 선호와 일치한 비율은 10단계에서 종점까지 CheXzero **60.4% → 97.1%**, BioViL **65.4% → 98.7%**로 높아졌다.

중간 단계에서는 잔차가 판정의 부호까지 바꿀 수 있었다. CheXzero의 Gaussian 10단계에서 NIH 양성 집단의 15항목 평균을 보면 원본 평균 항과 기준 방향 항은 각각 −0.0021과 −0.0019였다. 잔차 항이 +0.0066을 더해 전체 마진은 +0.0027이 됐다.

[프롬프트 선호·판정 일치율·집단별 마진 분해 CSV](outputs/05_preference/) · 실험 5

### 5.6 Orthogonality and Margin Stability

7개 기준과 15개 항목에 걸쳐 평균했다. 로컬 직교각은 CheXzero에서 가장 컸고 정규화 상한이 1 미만인 비율은 CXR-CLIP-SwinT에서 가장 높았다.

| 모델 | 로컬 직교각 | 실제 투영 비율 | 정규화 주각 상한 | 상한 1 미만 비율 |
|---|---:|---:|---:|---:|
| CheXzero | 81.62° | 0.1454 | 0.4826 | 96.15% |
| BioViL | 58.59° | 0.5078 | 1.5416 | 22.75% |
| BioViL-T | 64.35° | 0.4210 | 1.1102 | 64.33% |
| CXR-CLIP-R50 | 81.03° | 0.1553 | 0.6141 | 91.38% |
| CXR-CLIP-SwinT | 81.53° | 0.1468 | 0.5057 | 97.66% |

질환 법선이 손상 평면에 수직에 가까울수록 마진 변화가 작았을까? 중간 19단계의 지표를 평균한 뒤 15개 항목에서 직교각과 정규화된 마진 변화량, 판정 유지율의 Spearman 상관을 각각 구했다. 주황색은 음의 상관, 파란색은 양의 상관이다.

![글로벌·로컬 직교각과 마진 변화 및 판정 유지율의 상관](figures/section_6.png)

CheXzero의 Gaussian 경로에서 직교각과 마진 변화의 상관은 글로벌 **−0.036**, 로컬 **−0.821**이었다. 같은 모델의 Contrast 증가에서는 로컬 상관이 **−0.279**였다.

두 경로에서 예상 수렴점이 만드는 로컬 평면은 중간 이동 에너지의 각각 **47.5%와 10.4%**를 포함했다. 평면 밖 이동이 큰 경우에는 그 성분이 질환 법선에 얼마나 투영되는지도 함께 살펴야 한다.

[직교각·이탈각·마진 기여·Spearman 상관과 양측 원시 p값 CSV](outputs/06_margin_stability/) · 실험 6

### 5.7 Decision Boundaries and Pairwise Ranking

같은 손상에서도 초기 결정경계까지의 거리에 따라 판정 유지율이 달랐다. 각 항목에서 경계에 가장 가까운 영상부터 가장 먼 영상까지 다섯 집단으로 나누고 10단계의 실제 유지율을 비교했다.

![초기 결정경계 거리 5분위별 10단계 판정 유지율 · 손상 10단계에서 14개 질환별 원본 대비 AUROC 하락량](figures/section_7.png)

Gaussian에서 CheXzero의 판정 유지율은 가장 가까운 집단의 **57.4%**에서 가장 먼 집단의 **94.5%**까지 높아졌다. BioViL에서는 두 집단의 유지율이 각각 **46.7%와 59.3%**였다.

질환 판별력은 양성·음성 영상 쌍의 순위에 달려 있다. 위 그림 오른쪽의 파란색은 원본 대비 AUROC 하락, 주황색은 상승을 뜻한다.

BioViL의 Brightness 감소 종점에서는 원본 판정의 **53.6%**가 유지됐지만 모든 영상 쌍이 동점이 되어 14개 질환의 AUROC가 모두 **0.5**였다. 개별 판정이 유지된 영상에서도 양성과 음성을 구별하던 점수 차이는 사라질 수 있다.

[거리별 보장률·반전율·순위 전환과 동점 CSV](outputs/07_decisions/) · 실험 7

[기존 두 모델의 전체 수치표와 단색 종점의 수치 정밀도 기록](https://github.com/louppian/Oblique/blob/831ea76a03e9ec4f54f9d282fbe46533afc387bc/code/MICCAI2027/results.md)
