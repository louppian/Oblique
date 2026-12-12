# NIH · CheXzero ViT-B/32 · 인코더 고정 분해 결과

## 모델과 자료

- 공식 CheXzero 단일 체크포인트: best_64_0.0001_original_35000_0.864.pt. ViT-B/32, 224px, 512차원.
- NIH 공식 test 이미지 25,596장, 기존 15항목 × 긍정·부정 × 10템플릿 = 300문장.
- 이미지 노이즈: 224px 1ch 균등노이즈 1,000개, SeedSequence([0,1101]); 모델 입력 채널에 동일 값 복제.
- 텍스트 노이즈: 300문장 각각의 본문 토큰 수를 유지한 무작위 토큰, seed 0. 특수 토큰과 패딩 유지.
- 이미지·텍스트 인코더 고정. 각 모달리티의 전체 데이터 평균 및 노이즈 평균 방향을 한 번 계산해 고정.
- 기존 code/utils/three_term_decomposition.py의 분석·표·그림 함수를 그대로 사용.
- 이미지 임베딩과 이미지 노이즈는 앞선 A/E 분석과 동일.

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
| 데이터 집중도 | $\hat R=\|\hat{\vec\mu}\|$ | 0.8305 | 0.9337 |
| 노이즈 집중도 | $\|\hat{\bar{\vec u}}\|$ | 0.9972 | 0.8601 |
| 평균–노이즈 방향 코사인 | $\hat\gamma=\hat{\vec r}^\top\hat{\vec b}$ | 0.7476 | 0.9560 |
| 평균–노이즈 방향 각도 (°) | $\hat\theta$ | 41.6154 | 17.0625 |
| 단위초구 위 호의 길이 (rad) | $\hat\theta$ | 0.7263 | 0.2978 |
| Conformity–imageness 각도 (°) | $\arccos(\hat{\vec r}^\top\hat{\vec m})$ | 69.1923 | 81.4688 |
| 평균 방향 좌표의 평균 | $\frac1N\sum\alpha$ | 0.8305 | 0.9337 |
| 평균 방향 좌표의 표준편차 | $\alpha$의 표준편차 | 0.0712 | 0.1292 |
| 노이즈 방향 좌표의 평균 | $\frac1N\sum\beta$ | 0.0000 | 0.0000 |
| 노이즈 방향 좌표의 표준편차 | $\beta$의 표준편차 | 0.0789 | 0.1291 |
| 평균 방향 정렬의 평균 | $\frac1N\sum\vec u^\top\hat{\vec r}$ | 0.8305 | 0.9337 |
| 노이즈 방향 코사인의 평균 | $\frac1N\sum\vec u^\top\hat{\vec b}$ | 0.6209 | 0.8926 |
| Conformity 평균 | $\frac1N\sum C$ | 0.6897 | 0.8718 |
| Imageness 평균 | $\frac1N\sum h$ | 0.9152 | 0.9669 |
| Imageness 표준편차 | $h$의 표준편차 | 0.0724 | 0.1280 |
| 개별 잔차크기의 평균 | $\hat L(\vec v)$ | 0.5508 | 0.3438 |
| 개별 잔차크기의 표준편차 | $\|\vec v\|$의 표준편차 | 0.0536 | 0.0857 |
| 평균 잔차의 크기 | $\hat R(\vec v)$ | 0.0000 | 0.0000 |
| 잔차 크기로 가중한 방향 집중도 | $\hat\kappa$ | 0.0000 | 0.0000 |
| 잔차 크기로 가중한 방향 분산 | $\hat V$ | 1.0000 | 1.0000 |
| 잔차 전체의 분산 | $\operatorname{tr}(\hat\Sigma)$ | 0.3063 | 0.1256 |
| 노이즈에서 멀어짐 평균 (°) | $s$의 평균 | 41.6068 | 17.0603 |
| 노이즈에서 멀어짐 표준편차 (°) | $s$의 표준편차 | 3.6177 | 2.3626 |
| 노이즈에서 멀어짐과 잔차크기 상관 | Pearson 상관계수 | -0.0519 | -0.0455 |

전체 평균 방향을 추정한 표본과 잔차 집계 표본이 같으므로 평균 잔차는 수치 오차 수준에서 0이다. 따라서 가중 방향 집중도는 0, 가중 방향 분산은 1이다.

## 표 2. 두 인코더 사이 방향 관계

| 추정모수(의미) | 추정량 | 이미지 | 텍스트 | 각도 (°) |
|---|---|---|---|---:|
| 평균–평균 | $\arccos(\hat{\vec r}_I^\top\hat{\vec r}_T)$ | $\hat{\vec r}_I$ | $\hat{\vec r}_T$ | 60.4686 |
| 평균–노이즈 | $\arccos(\hat{\vec r}_I^\top\hat{\vec b}_T)$ | $\hat{\vec r}_I$ | $\hat{\vec b}_T$ | 58.5307 |
| 평균–Imageness | $\arccos(\hat{\vec r}_I^\top\hat{\vec m}_T)$ | $\hat{\vec r}_I$ | $\hat{\vec m}_T$ | 95.6366 |
| 노이즈–평균 | $\arccos(\hat{\vec b}_I^\top\hat{\vec r}_T)$ | $\hat{\vec b}_I$ | $\hat{\vec r}_T$ | 65.0016 |
| 노이즈–노이즈 | $\arccos(\hat{\vec b}_I^\top\hat{\vec b}_T)$ | $\hat{\vec b}_I$ | $\hat{\vec b}_T$ | 63.3630 |
| 노이즈–Imageness | $\arccos(\hat{\vec b}_I^\top\hat{\vec m}_T)$ | $\hat{\vec b}_I$ | $\hat{\vec m}_T$ | 94.9778 |
| Imageness–평균 | $\arccos(\hat{\vec m}_I^\top\hat{\vec r}_T)$ | $\hat{\vec m}_I$ | $\hat{\vec r}_T$ | 84.3207 |
| Imageness–노이즈 | $\arccos(\hat{\vec m}_I^\top\hat{\vec b}_T)$ | $\hat{\vec m}_I$ | $\hat{\vec b}_T$ | 84.0454 |
| Imageness–Imageness | $\arccos(\hat{\vec m}_I^\top\hat{\vec m}_T)$ | $\hat{\vec m}_I$ | $\hat{\vec m}_T$ | 90.9233 |

두 평면의 비교에는 다음 행렬식 기반 코사인 정의를 사용한다.

$$\frac{|(\hat{\vec r}_I^\top\hat{\vec r}_T)(\hat{\vec b}_I^\top\hat{\vec b}_T)-(\hat{\vec r}_I^\top\hat{\vec b}_T)(\hat{\vec b}_I^\top\hat{\vec r}_T)|}{\sqrt{1-\hat\gamma_I^2}\sqrt{1-\hat\gamma_T^2}}.$$

값은 **0.0019**, 이 정의에 대응하는 각도는 **89.8899°**이다.

## 그림 1. 2×2 히스토그램

![그림 1](figure1.png)

## 그림 2. 1×2 산점도

![그림 2](figure2.png)

## 그림 3. 두 평면과 단위초구 위 호

![그림 3](figure3.png)

각 인코더의 평균–노이즈 각도를 보존하고, 네 방향의 인코더 간 내적 오차를 최소화하여 3차원에 배치했다. 표 2는 원래 임베딩 차원의 측정값이며 그림 3은 시각화를 위한 근사이다.

인코더 간 코사인 근사의 RMSE: 0.0505.

## 분포의 의미

이미지의 노이즈에서 멀어짐과 잔차크기 상관은 -0.0519, 텍스트는 -0.0455이다.

같은 산점도 위치의 출력도 서로 다른 잔차 방향을 가질 수 있다. 잔차크기는 평균·노이즈 평면으로 설명한 뒤 남는 성분의 양을 나타낸다.

$$\operatorname{tr}(\hat\Sigma)=\frac1N\sum\|\vec v\|^2-\left\|\frac1N\sum\vec v\right\|^2.$$

잔차크기의 표준편차는 이미지 0.0536, 텍스트 0.0857이며, 잔차 전체의 분산은 각각 0.3063, 0.1256이다. 전자는 길이의 변동을, 후자는 잔차 벡터 전체의 퍼짐을 나타낸다.

## 재현

`python D:\Oblique\code\analysis\NIH_CheXzero\decomposition.py`

같은 데이터의 평균·입력 노이즈 방향으로 3항을 분해하고 표 2개와 그림 3개를 생성한다. 입력 노이즈 캐시는 cache/ 아래에 저장한다.
