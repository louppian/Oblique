# NIH CARZero 인코더의 평균–노이즈 기하와 3항 분해

## 1. 분석 목적과 조건

NIH 이미지와 텍스트의 인코더 출력을 평균 방향, 노이즈 방향, 두 방향이 만드는 평면 밖 잔차로 분해한다. 평균 방향의 집중과 개별 표본의 변동을 구분하고, 노이즈 방향과 잔차의 관계를 두 인코더에서 비교한다.

| 항목 | 이미지 | 텍스트 |
|---|---|---|
| 인코더 | ViT-B/16 | BioClinicalMPBERT |
| 분석 표본 | NIH 전체 영상 112,120개 | No Finding 포함 15항목 × 10템플릿 × 긍정·부정, 총 300문장 |
| 노이즈 참조 | 1채널 균등노이즈 1,000개 | 기준 문장별 본문 토큰 수를 유지한 무작위 token 300개 |
| 분석 출력 | Fusion 전 768차원 전역 출력의 단위벡터 | Fusion 전 768차원 전역 출력의 단위벡터 |

이미지 노이즈는 1채널 U(0,1)에서 생성하고 모델 입력에 맞춰 세 채널에 동일하게 복제했다. 텍스트 노이즈는 300개 문장 각각의 본문 토큰을 tokenizer의 특수 토큰을 제외한 어휘에서 균등·복원추출했다. 원문의 특수 토큰, attention mask, padding을 유지하여 기준 문장과 노이즈의 토큰 수 분포를 정확히 맞췄다. 무작위 생성의 seed는 0이다.

각 인코더의 전체 표본과 노이즈 참조에서 각각 기준 방향을 추정했다. 결과는 원래 표본 사이의 기하를 기술한다. 입력 노이즈 강도에 따른 변화는 별도의 실험으로 구분한다.

## 2. 정의와 분해

단위 출력 $\vec u$에 대해 데이터 평균과 노이즈 평균을 각각 계산한다.

$$
\hat{\vec\mu}=\frac1N\sum\vec u,\quad \hat R=\|\hat{\vec\mu}\|,\quad
\hat{\vec r}=\hat{\vec\mu}/\hat R,\qquad
\hat{\bar{\vec u}}=\frac1K\sum\vec u,\quad
\hat{\vec b}=\hat{\bar{\vec u}}/\|\hat{\bar{\vec u}}\|.
$$

첫 번째 합은 데이터, 두 번째 합은 노이즈 참조에 대한 합이다. 평균–노이즈 각도와 평균 방향 정렬을 다음과 같이 정의한다.

$$
\hat\gamma=\hat{\vec r}^{\top}\hat{\vec b}=\cos\hat\theta,
\qquad c=\vec u^\top\hat{\vec r},\qquad C=\hat R c.
$$

$C$는 전체 참조 집합과의 평균 코사인인 conformity이다. 각 인코더의 두 기준 방향을 고정하면

$$
\vec u=\alpha\hat{\vec r}+\beta\hat{\vec b}+\vec v,\qquad
\vec v^\top\hat{\vec r}=\vec v^\top\hat{\vec b}=0,
$$

$$
\alpha=\frac{c-\hat\gamma\vec u^\top\hat{\vec b}}{1-\hat\gamma^2},\qquad
\beta=\frac{\vec u^\top\hat{\vec b}-\hat\gamma c}{1-\hat\gamma^2}.
$$

따라서 노이즈 방향 코사인과 잔차 크기는

$$
\boxed{\vec u^\top\hat{\vec b}=\hat\gamma c+(1-\hat\gamma^2)\beta},\qquad
\boxed{\|\vec v\|^2=1-c^2-(1-\hat\gamma^2)\beta^2}
$$

로 연결된다.

## 3. 평균–노이즈 각도와 잔차 분포

| 측정량 | 이미지 | 텍스트 |
|---|---:|---:|
| 데이터 집중도 $\hat R$ | 0.730 | 0.628 |
| 노이즈 집중도 $\Vert\hat{\bar{\vec u}}\Vert$ | 0.999 | 0.927 |
| 평균–노이즈 코사인 $\hat\gamma$ | 0.116 | 0.425 |
| 평균–노이즈 각도 $\hat\theta$ (°) | 83.336 | 64.856 |
| 노이즈 방향 코사인의 평균 | 0.085 | 0.267 |
| 잔차 크기의 평균 $\hat L(\vec v)$ | 0.660 | 0.761 |
| 잔차 크기의 표준편차 | 0.111 | 0.070 |
| 잔차 분산 $\operatorname{tr}(\hat\Sigma)$ | 0.448 | 0.584 |
| 전체 중심화 분산 $1-\hat R^2$ | 0.467 | 0.606 |
| 전체 중심화 분산 중 잔차 비율 | 95.886% | 96.331% |

표준편차는 전체 표본 수를 분모로 계산했으며 비율은 반올림 전 값으로 계산했다. 노이즈 집중도는 노이즈 출력끼리 모이는 정도를, 평균–노이즈 각도는 그 집중 방향과 데이터 평균 방향의 상대적 위치를 나타낸다.

평균 방향을 추정한 표본과 잔차를 집계한 표본이 같으므로 $\frac1N\sum\vec v=\vec0$이다. 따라서

$$
1-\hat R^2=
\frac1N\sum[(c-\hat R)^2+(1-\hat\gamma^2)\beta^2]
+\operatorname{tr}(\hat\Sigma).
$$

표의 잔차 비율은 전체 표본 간 변동 중 평균–노이즈 평면 밖에 놓이는 비중이다. 평균 방향의 공통 성분과 개별 표본의 변동 위치를 구분해 읽는다.

### 분포 그림

가로축은 평면에 투영한 방향과 노이즈 방향 사이의 부호 있는 각도이며, 다음 값을 도 단위로 표시한다.

$$
\operatorname{atan2}\!\left(\frac{c-\hat\gamma\vec u^\top\hat{\vec b}}{\sqrt{1-\hat\gamma^2}},\ \vec u^\top\hat{\vec b}\right).
$$

0°는 노이즈 방향, 세로 점선은 평균 방향이다. 산점도의 세로축은 잔차 크기 $\|\vec v\|$이다. 보조 눈금은 출력과 평면 사이 각도이며 평균–노이즈 각도 $\hat\theta$와 구분한다.

![그림 1. 평면 방향각과 잔차 크기 분포](/D:/Oblique/code/analysis/NIH/figure1.png)

![그림 2. 평면 방향각과 잔차 크기의 관계](/D:/Oblique/code/analysis/NIH/figure2.png)

## 4. 노이즈 방향과 잔차의 관계

| Pearson 상관 | 이미지 | 텍스트 |
|---|---:|---:|
| 평면 방향각과 잔차 크기 | -0.544 | 0.188 |
| 노이즈 방향 코사인과 잔차 크기 | 0.385 | -0.492 |
| $\beta$와 $c$ | -0.560 | 0.113 |

이미지에서는 노이즈 방향 코사인이 클수록 잔차가 큰 경향이 관측된다(Pearson 0.385).

텍스트에서는 노이즈 방향 코사인이 클수록 잔차가 작은 경향이 관측된다(Pearson -0.492).

이 상관은 §2의 두 항등식에 따라 해석한다. $c^2$ 감소는 잔차 제곱을 늘리고, $\beta^2$ 증가는 잔차 제곱을 줄인다. 노이즈 코사인에는 $c$와 $\beta$가 서로 다른 가중치로 들어간다. 두 축의 각도는 이 가중치를 정하며, 표본에서 두 좌표가 함께 변하는 방식이 상관에 기여한다.

평균 방향을 제거한 출력에는 다음 성분이 남는다.

$$
\vec u-c\hat{\vec r}=\beta(\hat{\vec b}-\hat\gamma\hat{\vec r})+\vec v,\qquad
\|\hat{\vec b}-\hat\gamma\hat{\vec r}\|=\sin\hat\theta.
$$

현재 $\sin\hat\theta$는 이미지 0.993, 텍스트 0.905이다. 평균 방향 제거 후에도 크기 $|\beta|\sin\hat\theta$인 노이즈 방향 성분이 남는다. 3항 분해는 이 성분과 평면 밖 잔차를 구분한다.

노이즈 방향점까지의 실제 거리는 $\|\vec u-\hat{\vec b}\|^2=2(1-\vec u^\top\hat{\vec b})$이다. 노이즈 방향점에 수렴할 때는 $\alpha\to0$, $\beta\to1$, $\|\vec v\|\to0$이 함께 성립한다. 평면 방향각과 잔차 크기를 함께 읽어야 실제 노이즈 근접도가 정해진다.

## 5. 두 인코더의 관계와 점수 기여

| 방향 쌍 | 각도 (°) |
|---|---:|
| $\hat{\vec r}_I$, $\hat{\vec r}_T$ | 80.611 |
| $\hat{\vec r}_I$, $\hat{\vec b}_T$ | 87.427 |
| $\hat{\vec b}_I$, $\hat{\vec r}_T$ | 83.369 |
| $\hat{\vec b}_I$, $\hat{\vec b}_T$ | 87.274 |

![그림 3. 각 인코더의 평균–노이즈 평면과 단위초구 위 호](/D:/Oblique/code/analysis/NIH/figure3.png)

그림 3은 각 인코더의 평균–노이즈 각도를 보존하고, 인코더 간 네 내적의 오차를 최소화하여 두 평면을 한 3차원 좌표계에 배치한 근사이다. 인코더 간 각도의 측정값은 위 표의 768차원 내적으로 읽는다.

각 잔차는 자기 인코더의 평면에 수직이다. 이미지–텍스트 내적에는 평면 성분끼리의 내적, 평면 성분과 상대 인코더 잔차 사이의 두 교차항, 잔차끼리의 내적이 함께 들어간다.

두 텍스트 후보의 차이를 $\Delta\vec u_T$로 쓰면 후보 점수 차이는

$$
\vec u_I^\top\Delta\vec u_T
=\alpha_I\hat{\vec r}_I^\top\Delta\vec u_T
+\beta_I\hat{\vec b}_I^\top\Delta\vec u_T
+\vec v_I^\top\Delta\vec u_T.
$$

노이즈 방향 성분의 후보 구분 기여는 두 번째 항이다. 후보 차이가 이미지 평면에 수직이면 앞의 두 항은 0이며 잔차의 투영이 점수 차이를 결정한다. 따라서 잔차 크기와 후보 차이에 대한 잔차 방향을 함께 보아야 검색 및 uncertainty와 연결된다. CARZero 최종 판단과의 연결은 cross-attention 이후 실제 점수를 기준으로 평가한다.

## 6. 선행연구와의 연결

[Mind the Gap]의 출력 집중과 모달리티 간 간격 관점에, 현재 분석은 별도로 추정한 노이즈 방향의 위치를 더한다. [Double-Ellipsoid]의 평균 코사인 conformity는 $C=\hat R c$에 연결되며, 현재 분해는 평균 방향 정렬에 함께 섞이는 노이즈 방향 성분과 잔차를 구분한다.

[A4D]는 공격에 따른 임베딩 이동과 텍스트별 코사인 반응을 이용한다(§3.2–3.4, Fig. 4). 현재 분해는 그 점수 변화를 평균 방향·노이즈 방향·잔차의 투영으로 나누어 기술하는 근거를 제공한다. [Whitened CLIP]의 손상 분석은 whitening 이후 크기를 사용한다(§4.2, Fig. 3). 현재의 평면 밖 잔차와 비교할 때 각각의 크기를 정의한 공간을 구분한다.

[Mind the Gap]: </D:/Oblique/reference/Theory/Mind the Gap Understanding the Modality Gap in Multi-modal Contrastive Representation Learning.pdf>
[Double-Ellipsoid]: </D:/Oblique/reference/Theory/The Double-Ellipsoid Geometry of CLIP.pdf>
[A4D]: </D:/Oblique/reference/Application/A Classifier-Agnostic Zero-Shot Adversarial Attack Dection via CLIP.pdf>
[Whitened CLIP]: </D:/Oblique/reference/Application/Whitened CLIP as a Likelihood Surrogate of Images and Captions.pdf>
