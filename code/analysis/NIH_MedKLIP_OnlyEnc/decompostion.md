# NIH · MedKLIP · cross-attention 이전 · 이미지/텍스트 256차원 분해 결과

## 모델과 자료

- 공식 MedKLIP 체크포인트 고정. cross-attention 이전의 영상·텍스트 표현을 사용.
- 영상: image_encoder의 196 × 256차원 패치를 산술평균한 뒤 L2 단위정규화. 텍스트: Bio_ClinicalBERT CLS 768차원 → 학습된 disease_embedding_layer 256차원 → L2 단위정규화.
- NIH 공식 test 25,596장, 기존 CARZero의 300문장 은행과 실제 라벨별 동일 긍정·부정 문장 선택.
- 원본 점수: 영상 단위벡터와 문장 단위벡터의 내적. 긍정 점수 > 부정 점수의 비율을 질환별 양성 영상에서 계산.
- 분해 기준: test 이미지 평균·300문장 평균 및 각각 입력 노이즈 평균. 영상 균등 그레이스케일 1,000개, 문장 무작위 토큰 300개, seed 0.
- 평균·노이즈·잔차의 추가 가중치 (1,1,1), 내적 9항 가중치 모두 1. 잔차 코사인은 양쪽 잔차를 각각 다시 단위정규화.
- 이번 점수는 투영·패치 평균으로 정의한 cross-attention 이전 코사인 진단이다. 원문 분류 확률은 별도 계산 경로다.

## 분해와 그림의 좌표

$$\vec u=\alpha\hat{\vec r}+\beta\hat{\vec b}+\vec v,\qquad\vec v^\top\hat{\vec r}=\vec v^\top\hat{\vec b}=0.$$

$$\alpha=\frac{\vec u^\top\hat{\vec r}-\hat\gamma\vec u^\top\hat{\vec b}}{1-\hat\gamma^2},\qquad\beta=\frac{\vec u^\top\hat{\vec b}-\hat\gamma\vec u^\top\hat{\vec r}}{1-\hat\gamma^2}.$$

고정한 추정 기준에 조건부로 개별 좌표와 잔차를 계산한다. 아래첨자는 이미지 I, 텍스트 T만 사용한다.

- x축 **노이즈에서 멀어짐 (°)**: 평면 안의 방향 각도 $s$.
$$s=\operatorname{atan2}\!\left(\frac{\vec u^\top\hat{\vec r}-\hat\gamma\vec u^\top\hat{\vec b}}{\sqrt{1-\hat\gamma^2}},\ \vec u^\top\hat{\vec b}\right).$$

atan2 결과를 도로 변환한다. 노이즈 방향이 0°, 평균 방향이 세로 점선이다. 평균 방향을 넘어간 위치도 유지한다.
- y축 **잔차크기(평면에서 멀어짐)**: $\|\vec v\|=\|\vec u-\hat Q\vec u\|$.
- 그림의 보조 눈금 $\theta$는 출력과 자기 평면 사이 각도로, $\|\vec v\|=\sin\theta$이다. $\hat\theta$는 두 추정 방향 사이 각도이다.

## 표 1. 인코더별 추정량

| 추정모수(의미) | 추정량 | 이미지 | 텍스트 |
|---|---|---:|---:|
| 데이터 집중도 | $\hat R=\|\hat{\vec\mu}\|$ | 0.8314 | 0.9599 |
| 노이즈 집중도 | $\|\hat{\bar{\vec u}}\|$ | 0.9992 | 0.9192 |
| 평균–노이즈 방향 코사인 | $\hat\gamma=\hat{\vec r}^\top\hat{\vec b}$ | 0.8517 | 0.8058 |
| 평균–노이즈 방향 각도 (°) | $\hat\theta$ | 31.6077 | 36.3127 |
| 단위초구 위 호의 길이 (rad) | $\hat\theta$ | 0.5517 | 0.6338 |
| Conformity–imageness 각도 (°) | $\arccos(\hat{\vec r}^\top\hat{\vec m})$ | 74.1961 | 71.8436 |
| 평균 방향 좌표의 평균 | $\frac1N\sum\alpha$ | 0.8314 | 0.9599 |
| 평균 방향 좌표의 표준편차 | $\alpha$의 표준편차 | 0.2287 | 0.0908 |
| 노이즈 방향 좌표의 평균 | $\frac1N\sum\beta$ | 0.0000 | 0.0000 |
| 노이즈 방향 좌표의 표준편차 | $\beta$의 표준편차 | 0.2755 | 0.0997 |
| 평균 방향 정렬의 평균 | $\frac1N\sum\vec u^\top\hat{\vec r}$ | 0.8314 | 0.9599 |
| 노이즈 방향 코사인의 평균 | $\frac1N\sum\vec u^\top\hat{\vec b}$ | 0.7080 | 0.7735 |
| Conformity 평균 | $\frac1N\sum C$ | 0.6911 | 0.9214 |
| Imageness 평균 | $\frac1N\sum h$ | 0.9157 | 0.9800 |
| Imageness 표준편차 | $h$의 표준편차 | 0.2475 | 0.0945 |
| 개별 잔차크기의 평균 | $\hat L(\vec v)$ | 0.5154 | 0.2633 |
| 개별 잔차크기의 표준편차 | $\|\vec v\|$의 표준편차 | 0.1206 | 0.0722 |
| 평균 잔차의 크기 | $\hat R(\vec v)$ | 0.0000 | 0.0000 |
| 잔차 크기로 가중한 방향 집중도 | $\hat\kappa$ | 0.0000 | 0.0000 |
| 잔차 크기로 가중한 방향 분산 | $\hat V$ | 1.0000 | 1.0000 |
| 잔차 전체의 분산 | $\operatorname{tr}(\hat\Sigma)$ | 0.2802 | 0.0745 |
| 노이즈에서 멀어짐 평균 (°) | $s$의 평균 | 31.8429 | 36.2865 |
| 노이즈에서 멀어짐 표준편차 (°) | $s$의 표준편차 | 10.2586 | 3.5780 |
| 노이즈에서 멀어짐과 잔차크기 상관 | Pearson 상관계수 | 0.2327 | -0.3474 |

전체 평균 방향을 추정한 표본과 잔차 집계 표본이 같으므로 평균 잔차는 수치 오차 수준에서 0이다. 따라서 가중 방향 집중도는 0, 가중 방향 분산은 1이다.

## 표 2. 두 인코더 사이 방향 관계

| 추정모수(의미) | 추정량 | 이미지 | 텍스트 | 각도 (°) |
|---|---|---|---|---:|
| 평균–평균 | $\arccos(\hat{\vec r}_I^\top\hat{\vec r}_T)$ | $\hat{\vec r}_I$ | $\hat{\vec r}_T$ | 91.6702 |
| 평균–노이즈 | $\arccos(\hat{\vec r}_I^\top\hat{\vec b}_T)$ | $\hat{\vec r}_I$ | $\hat{\vec b}_T$ | 90.2567 |
| 평균–Imageness | $\arccos(\hat{\vec r}_I^\top\hat{\vec m}_T)$ | $\hat{\vec r}_I$ | $\hat{\vec m}_T$ | 92.2683 |
| 노이즈–평균 | $\arccos(\hat{\vec b}_I^\top\hat{\vec r}_T)$ | $\hat{\vec b}_I$ | $\hat{\vec r}_T$ | 94.2548 |
| 노이즈–노이즈 | $\arccos(\hat{\vec b}_I^\top\hat{\vec b}_T)$ | $\hat{\vec b}_I$ | $\hat{\vec b}_T$ | 92.4389 |
| 노이즈–Imageness | $\arccos(\hat{\vec b}_I^\top\hat{\vec m}_T)$ | $\hat{\vec b}_I$ | $\hat{\vec m}_T$ | 92.9099 |
| Imageness–평균 | $\arccos(\hat{\vec m}_I^\top\hat{\vec r}_T)$ | $\hat{\vec m}_I$ | $\hat{\vec r}_T$ | 85.2561 |
| Imageness–노이즈 | $\arccos(\hat{\vec m}_I^\top\hat{\vec b}_T)$ | $\hat{\vec m}_I$ | $\hat{\vec b}_T$ | 85.9917 |
| Imageness–Imageness | $\arccos(\hat{\vec m}_I^\top\hat{\vec m}_T)$ | $\hat{\vec m}_I$ | $\hat{\vec m}_T$ | 88.8231 |

두 평면의 비교에는 다음 행렬식 기반 코사인 정의를 사용한다.

$$\frac{|(\hat{\vec r}_I^\top\hat{\vec r}_T)(\hat{\vec b}_I^\top\hat{\vec b}_T)-(\hat{\vec r}_I^\top\hat{\vec b}_T)(\hat{\vec b}_I^\top\hat{\vec r}_T)|}{\sqrt{1-\hat\gamma_I^2}\sqrt{1-\hat\gamma_T^2}}.$$

값은 **0.0029**, 이 정의에 대응하는 각도는 **89.8324°**이다.

## 그림 1. 2×2 히스토그램

![그림 1](figure1.png)

## 그림 2. 1×2 산점도

![그림 2](figure2.png)

## 그림 3. 두 평면과 단위초구 위 호

![그림 3](figure3.png)

각 인코더의 평균–노이즈 각도를 보존하고, 네 방향의 인코더 간 내적 오차를 최소화하여 3차원에 배치했다. 표 2는 원래 임베딩 차원의 측정값이며 그림 3은 시각화를 위한 근사이다.

인코더 간 코사인 근사의 RMSE: 0.0827.

## 분포의 의미

이미지의 노이즈에서 멀어짐과 잔차크기 상관은 0.2327, 텍스트는 -0.3474이다.

같은 산점도 위치의 출력도 서로 다른 잔차 방향을 가질 수 있다. 잔차크기는 평균·노이즈 평면으로 설명한 뒤 남는 성분의 양을 나타낸다.

$$\operatorname{tr}(\hat\Sigma)=\frac1N\sum\|\vec v\|^2-\left\|\frac1N\sum\vec v\right\|^2.$$

잔차크기의 표준편차는 이미지 0.1206, 텍스트 0.0722이며, 잔차 전체의 분산은 각각 0.2802, 0.0745이다. 전자는 길이의 변동을, 후자는 잔차 벡터 전체의 퍼짐을 나타낸다.

## 재현

`python D:\Oblique\code\analysis\NIH_MedKLIP_OnlyEnc\decomposition.py`

같은 데이터의 평균·입력 노이즈 방향으로 3항을 분해하고 표 2개와 그림 3개를 생성한다. 입력 노이즈 캐시는 cache/ 아래에 저장한다.

## 질환별 결과

원본 선택률: $P(i^Tt^+>i^Tt^-\mid y_d=1)$. 기존 CARZero test의 영상–라벨 항목·문장 선택을 그대로 사용.

집단 차이: $E[i^T\hat w_d\mid y_d=1]-E[i^T\hat w_d\mid y_d=0]$, $w_d=\operatorname{mean}_{10}(t_d^+-t_d^-)$, $\hat w_d=w_d/\|w_d\|$. 양쪽 잔차에서는 $i$를 단위 잔차로, $w_d$를 정규화 전 문장 잔차의 평균 차이로 교체한다.

| 질환 | 양성 수 | 원본 있음 선택률 | 순위 | 양쪽 잔차 선택률 | 원본 집단 차이 | 양쪽 잔차 집단 차이 |
|---|---:|---:|---:|---:|---:|---:|
| Atelectasis | 3279 | 21.44% | 12 | 49.98% | 0.000055 | 0.005479 |
| Cardiomegaly | 1069 | 23.20% | 11 | 47.15% | -0.010569 | -0.004708 |
| Effusion | 4658 | 25.08% | 5 | 49.06% | 0.001140 | -0.000558 |
| Infiltration | 6112 | 24.35% | 7 | 57.77% | 0.021417 | 0.031226 |
| Mass | 1748 | 23.28% | 10 | 48.34% | -0.004790 | -0.012519 |
| Nodule | 1623 | 21.07% | 13 | 50.34% | 0.002340 | 0.003139 |
| Pneumonia | 555 | 25.77% | 2 | 59.46% | 0.013904 | 0.020973 |
| Pneumothorax | 2665 | 24.09% | 9 | 45.74% | -0.006593 | -0.008209 |
| Consolidation | 1815 | 25.51% | 3 | 56.47% | 0.020000 | 0.026445 |
| Edema | 925 | 24.11% | 8 | 62.05% | 0.030813 | 0.040963 |
| Emphysema | 1093 | 19.03% | 14 | 43.37% | -0.009474 | -0.014232 |
| Fibrosis | 435 | 24.83% | 6 | 43.22% | -0.014056 | -0.027478 |
| Pleural Thickening | 1143 | 25.11% | 4 | 44.44% | -0.010577 | -0.019037 |
| Hernia | 86 | 15.12% | 15 | 44.19% | -0.025265 | -0.033680 |
| No Finding | 9861 | 72.04% | 1 | 47.43% | -0.010354 | -0.013209 |

전체 9항의 질환별 평균 긍정−부정 기여는 disease.csv의 mean_mean부터 residual_residual 열에 저장했다. 9항 합은 원본 코사인 차이를 복원하며, 잔차 재정규화 점수는 별도 열에 기록했다.

9항 복원 최대 오차: 2.39e-16. 질환별 양성 표본 수는 기존 CARZero 결과와 전부 일치.
