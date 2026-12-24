# Predicting Corruption-Induced Margin Changes, Decision Flips, and AUROC Degradation in Chest X-Ray Vision-Language Models

## Abstract

같은 흉부 X선 영상에 손상을 가해도 소견마다 마진이 달라지는 정도와 판정이 바뀌는 빈도가 다르다. 의료 영상·언어 모델(VLM) 5개에서 MIMIC-CXR Train 237,972장의 원본과 손상 임베딩을 짝지어 손상 9종의 단계별 평균과 공분산, 원본과의 교차공분산을 추정했다. 이 통계량을 소견별 결정경계 법선에 투영하고, 평가 영상의 원본 마진이 주어졌을 때 손상 후 마진의 조건부 분포를 구했다. 이 분포에서 조건부 마진 변화 분산, 조건부 판정 반전율, 가중 AUROC 저하를 계산했다.

MIMIC-CXR Test 3,403장과 NIH ChestX-ray14 Test 25,596장에서 각 예측값과 관찰값의 소견별 순위를 비교했다. 두 집합에서 마진 변화 분산의 Spearman ρ는 각각 **0.9890과 0.9385**, 판정 반전율은 **0.9725와 0.9429**였다. 가중 AUROC 저하와 실제 AUROC 저하의 ρ는 **0.2637과 0.0989**였다. Train 통계량과 평가 집합의 원본 영상을 이용해 마진 변화가 크거나 판정이 자주 바뀌는 소견을 선별했다. 실제 AUROC 저하 순위와의 일치도는 상대적으로 낮았다.

**Keywords** Chest X-ray · Vision-Language Models · Zero-Shot Classification · Conditional Margin Distribution · Corruption Robustness

# 1. Introduction

흉부 X선 한 장에 잡음을 더했을 때 폐렴 판정은 바뀌고 심비대 판정은 유지될 수 있다. 영상·언어 모델(VLM)에서 두 소견은 같은 영상 임베딩을 공유한다. 그러나 긍정·부정 프롬프트가 정하는 판별 방향이 달라서 같은 임베딩 변위도 각 소견의 마진을 서로 다른 폭으로 바꾼다. 여러 영상에 같은 손상을 적용하면 영상별 변위의 크기와 방향도 달라진다. 이 차이를 이용해 **새 영상 집합에 손상을 가하기 전에, 어떤 소견부터 강건성을 검증할지 정할 수 있을까?**

이 질문에 답하려면 마진 변화와 판정 변화, 판별력 저하를 구분해야 한다. 한 소견에서 모든 영상의 마진에 같은 값이 더해진다고 하자. 마진 변화 분산은 0이고 영상 간 순서가 유지되므로 AUROC도 같다. 이때도 결정경계를 넘어간 영상의 판정은 바뀐다. 반대로 양성 영상과 비양성 영상의 마진이 모두 경계의 같은 쪽에 머물면서 서로 순서를 바꾸면, 두 영상의 판정은 그대로인 채 AUROC에 대한 기여가 달라진다. 따라서 어떤 소견이 민감한지 판단하려면 마진 변화의 영상 간 분산, 개별 영상에서 결정경계까지의 거리, 두 영상의 마진 간격을 각각 살펴야 한다.

손상 벤치마크는 영상에 여러 유형과 강도의 손상을 적용해 실제 성능 변화를 측정한다 [5,13]. 본 연구의 9개 손상과 중간 19단계를 모두 평가하면 모델당 원본 영상 $N$장에 $171N$개의 영상·조건 조합이 생긴다. MIMIC-CXR Train은 40,693,212개, MIMIC-CXR Test는 581,913개, NIH ChestX-ray14 Test는 4,376,916개다. 원본과 종점을 제외하고 캐시 재사용을 반영하기 전의 수치다. 한 번 추정한 손상 전후의 관계를 재사용할 수 있다면, 새 집합에서는 원본 $N$장을 인코딩한 뒤 각 손상에서 먼저 검증할 소견을 고를 수 있다.

우리는 MIMIC Train에서 소견을 지정하기 전에 같은 영상의 원본과 손상 임베딩을 짝짓는다. 단계별 평균과 공분산으로 영상 집합이 어디로 이동하며 얼마나 퍼지는지 측정한다. 원본과 손상 임베딩의 교차공분산은 각 영상의 출발 위치와 손상 후 위치가 함께 변하는 정도를 나타낸다. 이 통계량을 소견별 결정경계 법선에 투영하면 원본 마진에 따른 손상 마진의 조건부 평균과 잔차 분산을 구할 수 있다. 손상 통계량은 모델별로 고정하고, 새 집합에서는 각 영상의 실제 원본 마진을 조건으로 사용한다. 이렇게 하면 평가 집합이나 소견이 바뀌어도 같은 Train 통계량을 재사용할 수 있다.

**Contributions**

1. 손상 변위 공분산의 고유방향과 소견별 결정경계 법선의 각도로 마진 변화 분산을 설명하고, Train과 Test의 원본 마진 분산 차이가 예측에 기여하는 항을 유도한다.
2. 하나의 조건부 마진 분포에서 영상 집합의 마진 변화 분산, 영상별 경계 통과 확률의 평균, 영상 쌍의 순서 변화에 따른 가중 AUROC 저하를 도출한다.
3. 의료 VLM 5개와 손상 9종에 대해 MIMIC Test와 NIH Test에서 예측 순위와 관찰 순위를 비교한다. 마진 변화 분산에 대해서는 상위 세 소견의 일치도와 손상별 순위 변화를 평가하고, 공통 7개와 NIH 고유 7개 소견에서 전이 범위를 확인한다.

# 2. Related Work

**영상·텍스트 임베딩과 결정경계.** CLIP은 영상과 텍스트를 공통 공간에 배치하고 내적을 이용해 새로운 클래스의 점수를 구한다 [1]. 흉부 X선 VLM에서도 영상과 소견별 텍스트의 유사도로 제로샷 분류를 수행한다 [9–12]. Liang 등은 두 모달리티의 임베딩 분포 사이에 간격이 형성되는 과정을 분석했다 [2]. Chowers 등은 두 모달리티의 평균을 잇는 방향이 각 모달리티 내부의 변동과 직교한다고 가정했다. 이 가정에서 한 모달리티의 임베딩을 질의로 두고 다른 모달리티의 후보 임베딩에 잡음을 더했다. 모달리티 간격을 줄이면 잡음을 더한 뒤에도 원래의 최근접 이웃이 유지될 확률이 높아짐을 보였다 [3]. 본 연구에서는 입력 영상에 손상을 가하고, 그에 따른 임베딩 변위가 소견별 긍정·부정 프롬프트의 점수 차이를 얼마나 바꾸는지 측정한다. 이를 위해 손상 변위 공분산의 고유방향과 소견별 결정경계 법선 사이의 각도를 분석한다.

**손상에 따른 분산과 판정 변화.** ImageNet-C는 손상 유형과 강도에 따른 분류 오류를 측정한다. ImageNet-P는 연속적인 변환에서 인접한 영상끼리, 독립 잡음에서는 원본과 교란 영상을 비교해 판정 반전 확률을 구한다 [5]. Imam 등은 흉부 X선을 포함한 여러 의료 영상에서 합성 손상에 따른 VLM의 분류 강건성을 평가했다 [13]. Mint는 손상 강도가 높아질 때 영상 임베딩의 클래스 내·간 분산이 함께 감소하는 현상을 관찰하고 이를 테스트 시점 적응에 활용했다 [4]. 손상 후 영상들이 좁은 영역에 모여도 각 영상이 이동한 거리는 출발점에 따라 달라진다. 우리는 원본과 각 손상 단계의 대응을 유지해 이 변동을 측정하고 원본 판정이 바뀔 확률을 추정한다.

**공분산과 예측의 불확실성.** ISDA는 클래스별 특징 공분산으로 의미적 변동을 모델링하고 [14], ProDA는 다양한 프롬프트가 만드는 분류 가중치의 분포를 학습한다 [15]. BayesVLM은 영상·텍스트 투영층의 가중치에 대한 사후분포를 근사해 코사인 유사도의 불확실성을 구한다 [16]. 본 연구에서는 인코더와 프롬프트를 고정하고 영상 손상에서 발생하는 변동을 다룬다. 원본과 손상 마진의 교차공분산을 이용하면 손상 후 마진에서 원본 위치로 설명되는 부분과 같은 위치의 영상 사이에 남는 변동을 분리할 수 있다.

**라벨 없는 평가 집합에서의 성능 추정.** ATC는 라벨이 있는 검증 집합에서 신뢰도 임계값을 정하고 목표 집합에서 이를 넘는 표본의 비율로 정확도를 추정한다 [6]. Flühmann 등은 흉부 X선 분류기의 신뢰도 점수를 이용해 여러 임계값에서 참양성률과 거짓양성률을 추정하고 ROC 곡선을 적분해 AUROC를 구했다 [18]. Robbins 등은 텍스트 또는 합성 영상에서 얻은 점수의 순위를 실제 데이터의 클래스별 제로샷 정확도 순위와 비교했다 [17]. 본 연구가 순위를 구하는 시점에는 손상된 Test 영상의 출력이 아직 없다. Train에서 추정한 손상 전후 마진의 조건부 관계를 Test 원본 마진에 적용해 같은 영상 집합에서 손상 유형별로 변화가 큰 소견을 예측한다.

**AUROC와 영상 쌍의 가중치.** AUROC는 양성 영상의 점수가 비양성 영상보다 높을 확률에 동점 확률의 절반을 더한 값이다 [19]. Tu 등은 온도 조정으로 VLM의 신뢰도 보정 오차를 줄였다 [20]. 본 연구에서는 Test 라벨 없이 원본 영상의 긍정·부정 프롬프트 점수 차이와 모델별 온도로 양성 가중치를 구한다. 이 가중치를 모든 손상 단계에 고정하고, 영상 쌍의 순서 변화로 추정한 AUROC 저하량을 실제 라벨로 측정한 저하량과 비교한다.

# 3. Method

**Figure 1.** (A) MIMIC Train에서 원본과 손상 임베딩의 결합 통계량을 소견과 무관하게 추정한다. (B) 이 통계량을 소견별 법선에 투영해 원본 마진에 따른 손상 마진의 조건부 분포를 구한다. (C) 같은 조건부 분포에 Train 원본 마진의 추정 분포와 Test 원본 마진의 경험분포를 각각 적용한다. 마진 변화 분산, 판정 반전율, AUROC 저하에 대해 소견별 예측 순위를 관찰 순위와 비교한다. Test 손상 영상은 관찰값 계산에, Test 라벨은 정답 여부와 실제 AUROC 평가에 사용한다.

하나의 모델을 고정하고 영상, 소견, 손상 경로, 단계를 각각 $i,d,a,k$로 표기한다. 3.1–3.5.1절의 영상 통계량은 MIMIC Train에서 구한다. 각 영상에 같은 가중치를 주며 경험적 공분산의 분모는 해당 집합의 영상 수 $N$이다.

## 3.1 Embedding Geometry along Corruption Paths

손상 강도가 높아질 때 영상들이 어디로 이동하며 얼마나 모이는지 먼저 살핀다. 정규화한 원본 임베딩을 $u_i\in\mathbb S^{p-1}$, 손상 임베딩을 $u_{i,k}^a$로 둔다. 모든 경로에서 $u_{i,0}^a=u_i$이다. $k=1,\ldots,19$는 중간 단계이고 $k=20$은 종점이다. 평균 임베딩 $\mu_{a,k}=\mathbb E_i[u_{i,k}^a]$의 길이 $R_{a,k}=\|\mu_{a,k}\|$는 집중도이고, $\gamma_a(k)=\mu_{a,k}/R_{a,k}$는 평균 방향이다. 단위 임베딩의 공분산을 $\Sigma_{a,k}$로 두면 전체 분산은 다음과 같다.

$$
\operatorname{tr}(\Sigma_{a,k})=1-R_{a,k}^2
=\tfrac12\mathbb E_{i,j}\|u_{i,k}^a-u_{j,k}^a\|^2.
$$

여기서 $i,j$는 같은 단계의 영상 집합에서 독립적으로 복원 추출한 두 영상이다. 집중도가 1에 가까워질수록 영상 간 평균 제곱거리가 작아진다. 각 경로의 평균 방향이 어디에 가까워지는지는 별도로 생성한 독립 기준 입력으로 평가한다. 기준 입력 $r$의 평균 임베딩을 $\nu_r$, 집중도를 $R_r^{\mathrm{ref}}=\|\nu_r\|$로 둔다. 기준 방향 $b_r^{\mathrm{ref}}=\nu_r/R_r^{\mathrm{ref}}$와 실제 경로의 각도는 $\arccos(\gamma_a(k)^\top b_r^{\mathrm{ref}})$이다. 두 경로 $a,a'$의 종점끼리 비교할 때는 $\arccos(\gamma_a(20)^\top\gamma_{a'}(20))$를 쓴다. 방향은 평균 벡터의 길이가 양수일 때 정의한다.

## 3.2 Corruption Displacement Covariance

같은 종점에 도달한 두 영상도 출발 위치가 다르면 이동량이 다르다. 영상별 변위를 측정하기 위해 원본과 손상 영상의 대응을 유지한다.

$$
\Delta u_{i,k}^a=u_{i,k}^a-u_i,\qquad
\Sigma_{\Delta,a,k}=\operatorname{Cov}_i(\Delta u_{i,k}^a).
$$

원본 공분산을 $\Sigma_I$, 손상과 원본의 교차공분산을 $\Sigma_{a,k;0}=\operatorname{Cov}_i(u_{i,k}^a,u_i)$로 두면

$$
\Sigma_{\Delta,a,k}
=\Sigma_{a,k}+\Sigma_I-\Sigma_{a,k;0}-\Sigma_{a,k;0}^{\top}.
$$

예를 들어 원본과 손상 임베딩이 같으면 두 교차항이 앞의 두 항을 상쇄해 변위 분산이 0이다. 반대로 모든 영상이 같은 한 점으로 이동하면 손상 후 분산은 0이고 변위 공분산은 $\Sigma_I$가 된다. 종점 임베딩이 원본과 독립이고 그 공분산이 기준 입력 임베딩의 공분산 $\Sigma_r^{\mathrm{ref}}$와 같으면 모집단에서 $\Sigma_{\Delta,a,20}=\Sigma_I+\Sigma_r^{\mathrm{ref}}$이다.

Contrast 증가는 종점에서도 원본의 공간 구조를 보존한다. 이 경로의 독립 이진 입력은 평균 방향을 비교하는 기준으로 쓰고, 변위 공분산에는 실제 영상 쌍에서 구한 교차항을 유지한다.

## 3.3 From InfoNCE to Zero-Shot Decision Boundaries

영상의 변위가 어느 소견의 판정에 영향을 미치는지는 프롬프트가 정하는 판별 방향에 달려 있다. 대조학습에 쓰이는 단위 영상·텍스트 임베딩을 $u_i,t_j$로 두고, 온도 $\tau>0$에서 $s_{ij}=u_i^\top t_j/\tau$로 쓴다. 배치 크기 $B$인 대칭 InfoNCE의 두 방향은 같은 내적을 사용한다 [1].

$$
\mathcal L=-\frac1{2B}\sum_i\left[
\log\frac{e^{s_{ii}}}{\sum_j e^{s_{ij}}}
+\log\frac{e^{s_{ii}}}{\sum_j e^{s_{ji}}}\right].
$$

고정된 텍스트 인코더로 소견 $d$의 긍정·부정 프롬프트를 각각 $K=10$개씩 인코딩해 각 텍스트 임베딩을 단위 길이로 정규화한다. 긍정·부정 집합의 평균 임베딩 간 차벡터 $w_d$와 단위 법선 $h_d$를 구하면 두 로짓이 같은 결정경계는 $u^\top h_d=0$이다.

$$
w_d=\frac1K\sum_{j=1}^{K}(t_{d,j}^{+}-t_{d,j}^{-}),\qquad
h_d=\frac{w_d}{\|w_d\|},\qquad
\tilde m_d(u)=u^\top h_d.
$$

두 평균 임베딩은 그 길이를 유지한 채 차이를 구한다. 정규화 마진 $\tilde m_d$의 변화는 $(\Delta u_{i,k}^a)^\top h_d$이다. 긍정·부정 로짓 차이 $m_d(u)=u^\top w_d/\tau$는 정규화 마진에 $\|w_d\|/\tau$를 곱한 값이다. 이 양의 배율은 소견 안에서 판정 부호와 영상 순서를 보존하지만 마진 변화 분산에는 제곱으로 작용한다. 소견 간 변동을 비교할 때는 단위 법선을 쓰고, 양성 가중치를 구할 때는 로짓 차이를 복원한다.

## 3.4 Mean Corruption Trajectories and Decision Boundaries

한 소견의 마진이 평균적으로 얼마나 이동했는지와 영상마다 얼마나 다르게 이동했는지를 분리한다. 경로 $a$를 고정하고 $\mu_k=R_k\gamma_k$로 쓰면, 원본에서 단계 $k$까지의 평균 마진 변화는 다음 두 항의 합이다.

$$
\begin{aligned}
\Delta\bar m_{k,d}
&=(\mu_k-\mu_0)^\top h_d\\
&=\underbrace{(R_k-R_0)\gamma_0^\top h_d}_{\text{Concentration}}
+\underbrace{R_k(\gamma_k-\gamma_0)^\top h_d}_{\text{Direction}}.
\end{aligned}
$$

첫 항은 원본 방향에서 집중도만 바꾼 기여이고, 둘째 항은 단계 $k$의 집중도에서 방향을 바꾼 기여다. 각 항의 값은 분해 순서에 의존한다. 이 평균 이동을 중심으로 영상마다 얼마나 다르게 움직이는지는 변위 공분산의 투영으로 구한다.

$$
\mathbb E_i\!\left[\big((\Delta u_{i,k}^a)^\top h_d\big)^2\right]
=(\Delta\bar m_{k,d})^2+h_d^\top\Sigma_{\Delta,a,k}h_d.
$$

왼쪽은 단계별 마진 변화 RMS의 제곱이다. 평균 이동이 커도 영상들이 비슷하게 움직이면 오른쪽의 분산 항은 작다. 이 구분이 Table 3에서 변화 분산과 RMS를 따로 평가하는 이유다.

## 3.5 Conditional Distribution of Corrupted Margins

### 3.5.1 Projecting Paired Train Statistics

한 손상 단계에서 소견마다 마진 변화 분산이 달라지는 이유를 변위의 방향으로 설명할 수 있다. $\Sigma_{\Delta,a,k}$의 정규직교 고유벡터를 $q_{a,k,j}$, 대응하는 고유값을 $\lambda_{a,k,j}$로 둔다. 고유벡터의 부호에 영향을 받지 않도록 법선과의 각도를 $\theta_{a,k,j,d}=\arccos\lvert q_{a,k,j}^\top h_d\rvert\in[0,\pi/2]$로 정의한다.

$$
\begin{aligned}
\Sigma_{\Delta,a,k}q_{a,k,j}&=\lambda_{a,k,j}q_{a,k,j},\\
V_{a,k,d}^{T}
&=h_d^\top\Sigma_{\Delta,a,k}h_d
=\sum_{j=1}^{p}\lambda_{a,k,j}\cos^2\theta_{a,k,j,d}.
\end{aligned}
$$

어떤 방향의 변위 분산이 커도 그 방향이 법선과 직교하면 마진 변화에 대한 기여는 0이다. 법선과 나란하면 해당 고유값 전체가 기여한다. 따라서 같은 변위 공분산을 공유하는 소견도 큰 고유값에 대응하는 방향과 얼마나 나란한지에 따라 순위가 달라진다.

이제 손상 경로 $a$와 소견 $d$를 고정하고 두 첨자를 생략한다. Train의 원본 마진을 $X=u^\top h_d$, 단계 $k$의 손상 마진을 $Y_k=(u_k^a)^\top h_d$로 둔다. 원본과 손상의 평균, 분산, 교차공분산을 같은 법선에 투영한다.

$$
\begin{aligned}
b_0&=\mu_0^\top h_d, & b_k&=\mu_{a,k}^\top h_d,\\
v_0&=h_d^\top\Sigma_I h_d, & v_k&=h_d^\top\Sigma_{a,k}h_d,\\
c_k&=h_d^\top\Sigma_{a,k;0}h_d.
\end{aligned}
$$

이때 $\operatorname{Var}_T(Y_k-X)=v_0+v_k-2c_k$는 위의 $V_{a,k,d}^{T}$와 같다. 이 값은 Train 영상 전체의 변화 분산을 요약한다. 다섯 통계량을 각각 유지하면 원본 마진이 서로 다른 두 영상에 대해 손상 후 위치도 따로 추정할 수 있다.

### 3.5.2 Conditioning on Clean Test Margins

$v_0>0$에서 $Y_k$를 $X$에 선형 회귀하면 기울기는 $\beta_k=c_k/v_0$이고 잔차 $\epsilon_k=Y_k-b_k-\beta_k(X-b_0)$는 $X$와 무상관이다. 잔차 분산을 $s_k^2=v_k-c_k^2/v_0$로 두면 두 분산은 다음과 같이 구분된다.

$$
\operatorname{Var}_T(Y_k)=\beta_k^2v_0+s_k^2,\qquad
\operatorname{Var}_T(Y_k-X)=(\beta_k-1)^2v_0+s_k^2.
$$

$\beta_k$는 원본 마진 간격이 손상 후 평균적으로 얼마나 남는지를 나타낸다. 예를 들어 $\beta_k=0$이면 예상 손상 마진은 $b_k$로 같아지지만, 각 영상이 그 위치까지 이동하는 양에는 원본 마진의 차이가 그대로 남는다.

Train에서 $(X,Y_k)$를 이변량 정규분포로 근사하고, 원본 마진에 따른 손상 마진의 조건부 분포가 평가 집합 $Q$에도 유지된다고 가정한다. Test 원본 영상 $i$의 마진은 $x_i=(u_i^Q)^\top h_d$이고, Train의 해당 소견 마진을 기준으로 표준화한 위치는 $Z_i=(x_i-b_0)/\sqrt{v_0}$이다. 이때 손상 마진 $Y_{ik}$의 조건부 분포는 다음과 같다.

$$
\begin{aligned}
\hat m_{ik}&=b_k+\beta_k(x_i-b_0)
=b_k+\frac{c_k}{\sqrt{v_0}}Z_i,\\
Y_{ik}\mid x_i&\sim\mathcal N(\hat m_{ik},s_k^2).
\end{aligned}
$$

하나의 모델·손상·단계·소견에서 조건부 평균은 영상의 원본 위치에 따라 달라지고, 잔차 분산은 모든 영상에 같다. Test 원본 마진의 분포는 각 평가 집합에서 관찰한 경험분포를 그대로 사용한다.

## 3.6 Predictions from Train and Test Margin Distributions

Test 원본 마진이 예측에 얼마나 기여하는지 확인하기 위해 각 관찰 대상에 대해 두 예측값을 구한다. **Train 기준**에서는 MIMIC Train 통계량으로 추정한 원본 마진 분포 $T=\mathcal N(b_0,v_0^T)$를 사용한다. **Test 원본 반영**에서는 평가 집합 $Q$의 원본 마진 $x_1,\ldots,x_{N_Q}$에 같은 가중치를 준다. 모델, 프롬프트, 손상 단계별 조건부 분포와 양성 가중치 함수는 두 예측에서 동일하게 유지한다.

원본 마진이 $x$일 때 손상 후 조건부 평균을 $\hat m_k(x)$로 쓴다. $v_0^T=v_0$이고 $\hat m_k(x_i)=\hat m_{ik}$이다.

$$
\hat m_k(x)=b_k+\beta_k(x-b_0),\qquad
\beta_k=\frac{c_k}{v_0^T},\qquad
s_k^2=v_k-\frac{c_k^2}{v_0^T}.
$$

각 예측값은 단계별로 계산한 뒤 원본과 종점을 제외한 중간 19단계에서 평균한다. 이하 $\overline{f_k}=\frac1{19}\sum_{k=1}^{19}f_k$로 표기한다.

### 3.6.1 마진 변화 분산

**Theorem 1. 원본 마진 분산 차이에 따른 보정.** 손상 경로 $a$와 소견 $d$를 고정한다. Train과 Test의 원본 마진 분산을 각각 $v_{0,d}^T>0$과 $v_{0,d}^Q$로 둔다. 각 단계에서 두 집합에 동일한 조건부 모형을 적용한다. 손상 마진의 조건부 평균은 $\hat m_k(x)=b_k+\beta_k(x-b_0)$이고 조건부 분산은 모든 원본 마진에서 $s_k^2$로 일정하다. $M_a=\overline{\Sigma_{\Delta,a,k}}$일 때 두 집합의 마진 변화 분산 예측값은 다음과 같다.

$$
\begin{aligned}
\widehat V_{a,d}^{T}
&=h_d^\top M_a h_d,\\
\widehat V_{a,d}^{Q}
&=h_d^\top M_a h_d+
\overline{(\beta_{a,k,d}-1)^2}\,(v_{0,d}^{Q}-v_{0,d}^{T}).
\end{aligned}
$$

**Proof.** 원본 마진 $x$에서 예상 변화량은 $\hat m_k(x)-x=(b_k-b_0)+(\beta_k-1)(x-b_0)$이다. 영상 간 분산을 구하면 공통 이동량 $b_k-b_0$은 사라진다. Test에서 $v_{0,d}^Q=\operatorname{Var}_{i\sim Q}(x_i)$이므로 마진 변화량에 전체분산법칙을 적용하면 다음 식을 얻는다.

$$
\widehat V_k^Q
=\operatorname{Var}_{i\sim Q}\!\left(\hat m_k(x_i)-x_i\right)+s_k^2
=(\beta_k-1)^2v_{0,d}^Q+s_k^2.
$$

첫 항은 영상별 예상 변화량의 분산이고, 둘째 항은 원본 마진이 주어졌을 때의 잔차 분산이다. Train에서도 같은 식이 성립하므로 두 예측값의 차이는 $(\beta_k-1)^2(v_{0,d}^Q-v_{0,d}^T)$이다. 3.5.1절에서 Train의 단계별 변화 분산은 $h_d^\top\Sigma_{\Delta,a,k}h_d$이다. 이를 중간 19단계에 걸쳐 평균하면 $h_d^\top M_a h_d$가 되고, 단계별 차이를 평균하면 두 번째 식의 보정항을 얻는다.

두 집합의 원본 마진 분산이 같으면 두 예측값이 일치한다. 기울기가 1에 가까운 단계일수록 원본 분산 차이의 영향은 작다. 기울기가 0에 가까운 단계에서는 그 차이가 거의 그대로 반영된다.

### 3.6.2 판정 반전율

마진이 0 이상이면 양성으로 판정한다. 원본에서 양성이면 손상 마진이 0보다 작아질 확률을, 비양성이면 0 이상이 될 확률을 구한다. $\Phi$는 표준정규 누적분포함수다. $s_k>0$일 때 원본 마진 $x$에서의 반전 확률은

$$
F_k(x)=
\begin{cases}
\Phi(-\hat m_k(x)/s_k), & x\ge 0,\\
\Phi(\hat m_k(x)/s_k), & x<0.
\end{cases}
$$

Train 기준에서는 $F_k$를 분포 $T$에 대해 적분한다. 이는 3.5.2절의 결합분포에서 $P(X\ge0,Y_k<0)+P(X<0,Y_k\ge0)$를 구하는 것과 같다. 조건부 판정 반전율은 각 Test 영상의 실제 출발 위치에서 같은 확률을 구해 평균한다.

$$
\begin{aligned}
\widehat F_k^T&=\mathbb E_{X\sim T}[F_k(X)],&
\widehat F^T&=\overline{\widehat F_k^T},\\
\widehat F_k^Q&=\frac1{N_Q}\sum_{i=1}^{N_Q}F_k(x_i),&
\widehat F^Q&=\overline{\widehat F_k^Q}.
\end{aligned}
$$

변화량의 분산에서 사라졌던 공통 이동량이 여기서는 $\hat m_{ik}$를 통해 작용한다. 예를 들어 원본에서 양성인 두 영상의 예상 손상 마진이 각각 $0$과 $2s_k$이면 판정 반전 확률은 각각 50%와 약 2.28%다. 같은 이동을 겪더라도 경계 부근에 영상이 얼마나 모여 있는지에 따라 반전율이 달라진다.

### 3.6.3 AUROC 저하

실제 AUROC는 양성 영상 $i$와 비양성 영상 $j$의 마진 차이 $z$에 대해 $g(z)=\mathbf1[z>0]+\tfrac12\mathbf1[z=0]$를 평균한 값이다 [19]. 손상 후 두 영상의 조건부 잔차가 서로 독립이라고 가정하면, 마진 차이에서 공통 이동량이 상쇄되고 두 잔차의 분산이 더해진다. $s_k>0$일 때

$$
\begin{aligned}
Y_{ik}-Y_{jk}\mid x_i,x_j
&\sim\mathcal N\!\left(\beta_k(x_i-x_j),2s_k^2\right),\\
P(Y_{ik}>Y_{jk}\mid x_i,x_j)
&=\Phi\!\left(\frac{\beta_k(x_i-x_j)}{\sqrt{2}\,s_k}\right).
\end{aligned}
$$

$\beta_k>0$이면 두 영상의 원본 마진 간격이 클수록 순서가 유지될 확률이 높다. 예측 시점에는 원본 프롬프트의 로짓 차이로 각 영상의 양성 가중치를 정한다. Train과 Test 모두 4.5절의 모델별 온도를 사용한다.

$$
p(x)=\operatorname{sigmoid}\!\left(\frac{\|w_d\|x}{\tau}\right),\qquad
p_i=p(x_i),\quad \omega_{ij}=p_i(1-p_j),\quad W=\sum_{i\ne j}\omega_{ij}.
$$

각 영상 쌍의 가중치를 고정하고 원본에서는 관찰된 마진 순서를, 손상 후에는 조건부 순서 확률을 가중평균한다.

$$
\widehat A_0^Q=\frac{\sum_{i\ne j}\omega_{ij}g(x_i-x_j)}{W},
\qquad
\widehat A_k^Q=\frac{\sum_{i\ne j}\omega_{ij}
\Phi\!\left(\frac{\beta_k(x_i-x_j)}{\sqrt{2}\,s_k}\right)}{W}.
$$

**Theorem 2. 가중 AUROC 저하의 영상 쌍별 분해.** 단계 $k$에서 원본 마진이 주어졌을 때 각 영상의 잔차가 서로 독립이고 공통 분포 $\mathcal N(0,s_k^2)$를 따르며 $s_k>0$이라고 가정한다. 원본 마진에 대해 단조 증가하는 함수 $p$로 정한 가중치를 손상 후에도 고정한다. 원본 마진이 $x,x'$인 한 쌍에서 양방향 기여를 합한 기대 손실은 다음과 같다.

$$
G_k(x,x')=\lvert p(x)-p(x')\rvert\,
\Phi\!\left(-\frac{\beta_k\lvert x-x'\rvert}{\sqrt{2}\,s_k}\right).
$$

Train에서는 $X,X'$를 $T$에서 독립적으로 추출하고 $\bar p_T=\mathbb E_{X\sim T}[p(X)]$로 둔다. $0<\bar p_T<1$이고 $W>0$일 때 Train 기준과 Test 원본 마진을 반영한 AUROC 저하 예측값은 다음과 같다.

$$
\begin{aligned}
\widehat{\Delta A}_k^T
&=\frac{\mathbb E_{(X,X')\sim T\otimes T}[G_k(X,X')]}
{2\bar p_T(1-\bar p_T)},&
\widehat{\Delta A}^T&=\overline{\widehat{\Delta A}_k^T},\\
\widehat{\Delta A}_k^Q
&=\frac{1}{W}\sum_{i<j}G_k(x_i,x_j),&
\widehat{\Delta A}^Q&=\overline{\widehat{\Delta A}_k^Q}.
\end{aligned}
$$

여기서 $\widehat{\Delta A}_k^Q=\widehat A_0^Q-\widehat A_k^Q$이다. 두 예측값은 모두 0 이상이다.

**Proof.** $x_i>x_j$인 영상 쌍의 순서가 바뀌면 $i$를 양성으로 보는 방향에서 $\omega_{ij}$만큼 잃고 반대 방향에서 $\omega_{ji}$만큼 얻는다. 두 방향의 가중치 차이는 $\omega_{ij}-\omega_{ji}=p_i-p_j$이다. 여기에 순서 반전 확률 $\Phi(-\beta_k(x_i-x_j)/(\sqrt{2}\,s_k))$을 곱하면 기대 손실을 얻는다. $x_i<x_j$이면 두 영상의 역할을 바꾸고, $x_i=x_j$이면 양방향 가중치가 같아 순손실이 0이다. 따라서 세 경우 모두 영상 쌍의 기대 손실은 $G_k(x_i,x_j)$이다.

Test에서는 각 쌍을 $i<j$에 대해 한 번씩 합산하고 양방향 가중치의 총합 $W$로 나눈다. Train에서는 두 영상이 독립이므로 한 방향의 기대 가중치가 $\bar p_T(1-\bar p_T)$이고 양방향의 합은 그 두 배다. $G_k$가 항상 0 이상이고 두 분모가 양수이므로 단계별 저하량과 그 평균도 0 이상이다.

**Train 기댓값의 계산.** $v_k>0$일 때 $Z=(X-b_0)/\sqrt{v_0^T}$, $r_k=c_k/\sqrt{v_0^T v_k}$로 둔다. 한 영상의 $Z$를 고정하면 독립적으로 뽑은 상대 영상보다 마진이 클 확률은 원본에서 $\Phi(Z)$, 손상 후에는 $\Phi(r_k Z/\sqrt{2-r_k^2})$이다. 방향별 가중치 $p(X)(1-p(X'))$를 전개하면 $p(X)p(X')$가 곱해진 항은 두 영상의 순서를 바꿀 때 부호가 뒤집혀 기댓값이 0이다. 따라서 Train 저하량은 다음 일차원 적분으로 계산할 수 있다.

$$
\widehat{\Delta A}_k^T=
\frac{\mathbb E_{X\sim T}\!\left[
p(X)\left\{\Phi(Z)-\Phi\!\left(\frac{r_k Z}{\sqrt{2-r_k^2}}\right)\right\}
\right]}{\bar p_T(1-\bar p_T)}.
$$

**잔차 분산이 0인 단계.** $s_k=0$이면 $\hat m_k(x)\ge 0$일 때 양성으로 판정하고 $g(\hat m_k(x)-\hat m_k(x'))$로 순서와 동점을 처리한다. 이때 $G_k(x,x')$의 $\Phi$ 항은 $g(-\beta_k\lvert x-x'\rvert)$로 대체한다. $v_k=0$이면 모든 손상 마진이 같아 손상 후 AUROC는 0.5다. Downscaling에서 모델 입력 해상도와 같은 단계는 원본 임베딩을 재사용하므로 두 입력 조건에서 세 변화량이 모두 0이다.

# 4. Experimental Setup

## 4.1 Models and MIMIC-CXR Train

CheXzero [9], BioViL [10], BioViL-T [11], CXR-CLIP-R50과 CXR-CLIP-SwinT [12]를 사용한다. 다섯 모델은 영상과 텍스트 임베딩의 내적으로 소견을 판정하며 인코더, 입력 크기, 임베딩 차원이 다르다. BioViL-T에는 단일 영상을 입력한다. 모델별 구성은 Table 1A에 정리한다.

MIMIC-CXR [7]의 영상, 메타데이터와 공식 분할은 PhysioNet이 배포한 [MIMIC-CXR-JPG v2.1.0](https://physionet.org/content/mimic-cxr-jpg/2.1.0/)에서 가져왔다. 공식 Train 분할에서 영상 메타데이터의 ViewPosition이 AP 또는 PA인 정면 영상 237,972장(63,169명, 213,365건의 검사)을 사용한다. 추정 단위는 영상이다. 영상마다 원본과 9개 경로의 손상 영상을 짝지으며, 각 모델에 같은 영상과 손상 조건을 적용한다.

## 4.2 Estimation on MIMIC Train

MIMIC Train에서 9개 경로의 원본($k=0$), 중간 단계($k=1,\ldots,19$), 종점($k=20$)에 대해 집중도와 평균 방향, 전체 분산을 구한다. 동일 영상의 원본과 손상을 짝지어 단계별 평균, 공분산과 원본과의 교차공분산을 추정한다. 이 통계량을 모델별로 고정한 뒤 평가 소견에 해당하는 프롬프트 법선에 투영한다. 손상 후 마진의 조건부 분포를 계산할 때는 중간 19단계의 통계량을 각각 사용한다.

## 4.3 Independent Reference Inputs

독립 입력은 $1024\times1024$에서 생성한다. Gaussian은 평균 0.5와 분산 $1/12$의 정규분포를 [0,1]로 제한한다. Uniform은 균등분포, S&P는 Bernoulli(0.5), Grid는 주기 32에 축별 독립 균등 위상, Solid gray는 256개 밝기 중 균등 추출을 사용한다. 각 1,000장과 고정 White·Black 각 1장을 사용한다. 독립 입력 시드는 0이다.

각 손상 경로의 평균 방향을 독립 기준 방향과 비교한다. Downscaling과 Contrast 감소는 Solid gray를, Salt-and-pepper와 Contrast 증가는 S&P를 기준으로 공유한다. 두 쌍에서 실제 종점 사이의 각도와 중간 단계의 궤적을 각각 살핀다.

## 4.4 Evaluation Cohorts and Corruption Protocol

### 4.4.1 MIMIC-CXR Test and NIH ChestX-ray14 Test

MIMIC Train에서 추정한 관계를 MIMIC Test의 새 환자 영상과 NIH Test의 외부 영상에 적용한다. 각 평가 집합의 소견에 대해 Train 통계만 사용한 예측과 Test 원본 마진을 반영한 예측을 모두 계산한 뒤 손상 결과와 대조한다. MIMIC-CXR-JPG의 공식 Test 분할에는 Train과 같은 AP·PA 기준을 적용한다. 두 집합의 환자 중복은 0명이며 공식 검증 분할은 제외한다.

외부 검증에는 Wang 등 [8]의 ChestX-ray8을 14개 소견으로 확장한 [NIH ChestX-ray14](https://nihcc.app.box.com/v/ChestXray-NIHCC)를 사용한다. 공식 Test 목록의 영상 25,596장 전체를 평가하며, 영상 ID를 메타데이터의 Patient ID에 연결해 환자 2,797명을 확인했다.

**Table 1. Models and datasets**

**A. Model architecture**

| Model | Image encoder | Text encoder | Dimension | Input |
|---|---|---|---:|---:|
| CheXzero | ViT-B/32 | CLIP Transformer | 512 | 224 |
| BioViL | ResNet-50 | CXR-BERT | 128 | 480 |
| BioViL-T | ResNet-50 + Transformer | CXR-BERT | 128 | 448 |
| CXR-CLIP-R50 | ResNet-50 | BioClinicalBERT | 512 | 224 |
| CXR-CLIP-SwinT | Swin-Tiny | BioClinicalBERT | 512 | 224 |

**B. Dataset splits [7,8]**

| Dataset | Patients | Studies | Images | 역할 |
|---|---:|---:|---:|---|
| MIMIC Train | 63,169 | 213,365 | 237,972 | 기하 구조 분석 및 사전 추정 |
| MIMIC Test | 289 | 3,041 | 3,403 | 내부 검증 |
| NIH Test | 2,797 | — | 25,596 | 외부 검증 |

체크포인트마다 평가 영상이 사전학습에 포함됐을 가능성을 구분한다. CheXzero는 MIMIC-CXR 전체 규모를 보고했고 BioViL 계열은 자체 분할을 사용했다. CXR-CLIP 두 모델은 MIMIC 공식 Train 기반 체크포인트를 쓴다.

### 4.4.2 Corruption Paths and Severity Levels

두 평가 집합에도 MIMIC Train과 동일한 9개 경로와 21단계를 적용한다. Table 2는 경로별 생성식, 손상 강도가 최대일 때의 입력, 방향을 비교할 독립 기준을 구분해 보여준다.

**Table 2. Corruption paths and expected convergence directions**

| 분류 | 손상 | 생성식 | 극한 입력 | 예상 수렴점 |
|---|---|---|---|---|
| 연속 노이즈 | Gaussian | $(1-\lambda)X+\lambda G$ | Gaussian noise | Gaussian |
| 연속 노이즈 | Uniform | $(1-\lambda)X+\lambda U$ | Uniform noise | Uniform |
| 이진 영상 | Salt-and-pepper | $(1-M_\lambda)X+M_\lambda B$ | 무작위 이진 영상 | S&P |
| 이진 영상 | Contrast 증가 | $C(\alpha(X-\bar X)+\bar X)$ | 원본 구조 기반 흑백 패턴 | S&P |
| 주기적 영상 | Grid | $(1-\lambda)X+\lambda[\frac12+\frac14(\cos(2\pi x/32+\psi_x)+\cos(2\pi y/32+\psi_y))]$ | 주기적 격자 | Grid |
| 단색 영상 | Downscaling | $R_S(R_s(X))$ | 영상별 축소 밝기 단색 | Solid gray |
| 단색 영상 | Contrast 감소 | $(1-\lambda)(X-\bar X)+\bar X$ | 영상별 평균 밝기 단색 | Solid gray |
| 단색 영상 | Brightness 증가 | $C(X+\lambda)$ | White | White |
| 단색 영상 | Brightness 감소 | $C(X-\lambda)$ | Black | Black |

$C$는 [0,1] 클리핑, $R_s$는 Lanczos 리사이징, $S$는 모델 입력 크기다. $k=0,\ldots,20$, $\lambda=k/20$, $M_\lambda=\mathbf1[A<\lambda]$이며 $A$는 균등 난수 영상이다. $\alpha_k=20/(20-k)$를 사용하고 마지막 단계는 평균 밝기 기준의 극한값으로 처리한다. Contrast 증가의 S&P는 비교용 기준이며 실제 종점은 원본 구조를 보존한다. Downscaling과 Contrast 감소는 영상별 밝기 정보가 남는다. 손상 시드는 1이며 동일 영상의 난수와 위상은 단계와 모델 간 공유한다.

Downscaling의 해상도는 1024, 768, 640, 512, 480, 448, 384, 320, 256, 224, 192, 160, 128, 96, 64, 32, 16, 8, 4, 2, 1이다.

### 4.4.3 Prior Use of the Evaluation Cohorts

파일럿은 NIH Test에서 추정한 점수를 MIMIC Test에서 평가했다. 이후 MIMIC Train 통계량을 두 Test 집합에 적용한 결과를 검토하고 세 예측 지표를 선정했다. 제시하는 수치는 같은 평가 집합에서 얻은 탐색적 비교 결과다.

## 4.5 Findings and Prompt Ensemble

NIH의 Effusion을 Pleural Effusion에 대응시킨다. 공통 집합은 두 데이터셋에서 같은 7개 법선으로 다시 순위를 매긴다. NIH 고유 7개는 행렬 고정 후 적용하는 별도 프롬프트 집합이다. 신규성의 기준은 손상 구조 추정 시점이다.

| 구분 | 소견 | 개수 |
|---|---|---:|
| 공통 | Atelectasis, Cardiomegaly, Consolidation, Edema, Pleural Effusion, Pneumonia, Pneumothorax | 7 |
| MIMIC 전용 | Enlarged Cardiomediastinum, Fracture, Lung Lesion, Lung Opacity, Pleural Other, Support Devices | 6 |
| NIH 전용 | Infiltration, Mass, Nodule, Emphysema, Fibrosis, Pleural Thickening, Hernia | 7 |

소견별 긍정 10개와 부정 10개의 프롬프트를 사용하고 No Finding은 순위에서 제외한다. MIMIC 전체 13개, NIH 전체 14개, 두 데이터셋의 공통 소견 각각 7개, NIH 고유 7개를 별도로 평가한다. 무작위 Top-3 일치율은 각각 23.0769%, 21.4286%, 42.8571%다. 공통 소견에는 동일한 법선을 사용한다.

MIMIC-CXR-JPG v2.1.0에서 제공하는 검사 단위 CheXpert 라벨을 검사 ID로 해당 검사의 각 영상에 연결한다. 소견별 라벨이 1이면 양성으로, 불확실·미기재를 포함한 나머지는 비양성으로 분류한다. NIH ChestX-ray14에서는 영상별 Finding Labels에 해당 소견이 포함되면 양성으로 분류한다.

Train 기준과 Test 원본 마진을 반영한 AUROC 저하 예측에서 모델별 온도 $\tau$는 양성 가중치 $p(x)$를 계산할 때만 사용한다. 체크포인트에서 구한 $1/\tau$는 CheXzero 79.4570, CXR-CLIP-R50 23.4761, CXR-CLIP-SwinT 24.1571이다. BioViL의 양성 가중치 계산에는 원 논문 [10]의 영상·언어 대조학습 온도 $\tau_2=0.5$를 적용했다. **BioViL-T에는 BioViL과 같은 $\tau=0.5$를 가정했다.**

## 4.6 Evaluation Protocol

### 4.6.1 Pre-Corruption Scores

Table 4A는 3.6절의 세 관찰 대상마다 Train 기준과 Test 원본을 반영한 예측을 짝지어 평가한다. Table 3과 Table 5에서는 아래 세 예측값이 여러 관찰 지표와 어떤 상관을 보이는지 비교한다. Table 4B는 이 가운데 조건부 마진 변화 분산으로 손상별 순위 변화와 소견 집합별 전이를 평가한다.

| 방법 | 정의 | 평가 목적 |
|---|---|---|
| 조건부 마진 변화 분산 | $\frac1{19}\sum_{k=1}^{19}\widehat V_k^Q$ | 원본 마진 분산을 반영한 영상 간 변화 분산 |
| 조건부 판정 반전율 | $\frac1{19}\sum_{k=1}^{19}\widehat F_k^Q$ | 영상별 경계 통과 확률의 평균 |
| 가중 AUROC 저하 | $\frac1{19}\sum_{k=1}^{19}\widehat{\Delta A}_k^Q$ | 원본 마진 간격과 양성 가중치로 추정한 순서 변화 |

### 4.6.2 Observed Margin Sensitivity

평가 집합 $Q$에서 동일 영상의 손상 마진과 원본 마진의 차이를 $\Delta\tilde m_{i,k,d}^a=(u_{i,k}^{Q,a}-u_i^Q)^\top h_d$로 둔다. 각 단계에서 영상 간 분산과 RMS를 계산한 뒤 19단계를 평균한다.

$$
V_{a,d}^Q=\frac1{19}\sum_{k=1}^{19}\operatorname{Var}_{i\sim Q}(\Delta\tilde m_{i,k,d}^a),
\qquad
D_{a,d}^Q=\frac1{19}\sum_{k=1}^{19}\sqrt{\mathbb E_{i\sim Q}[(\Delta\tilde m_{i,k,d}^a)^2]}.
$$

각 단계에서 RMS의 제곱은 변화 분산과 평균 변화의 제곱을 더한 값이다. Table 3의 Var와 RMS는 각각 이 두 관찰 대상 $V_{a,d}^Q$와 $D_{a,d}^Q$를 뜻한다.

### 4.6.3 Paired Comparisons by Outcome

Table 4A에서는 두 예측을 각각 해당 관찰값과 비교한다. 마진 변화 분산은 4.6.2절에서 정의한 관찰 분산을, 판정 반전율과 AUROC 저하는 4.6.7절에서 정의한 실제 반전율과 AUROC 저하량을 사용한다. 모델, 손상 경로, 평가 영상과 소견 집합을 고정하고 각 쌍의 순위 상관을 계산한다. Train 기준에서도 평가 소견의 프롬프트를 사용한다.

Table 3의 Top-3 분석에서는 조건부 마진 변화 분산과 가중 AUROC 저하로 고른 상위 세 소견을 관찰 분산 상위 세 소견과 대조한다. 상위 세 소견의 구성이 달라진 경우와 같은 세 소견의 순서만 바뀐 경우를 구분한다.

### 4.6.4 Sensitivity Rankings across Corruption Paths

각 모델에서 9개 경로의 관찰 분산 순위를 두 경로씩 짝지어 총 36개 상관을 구한다. 단계별 RMS를 평균한 순위에도 같은 절차를 적용한다.

### 4.6.5 Prediction of Corruption-Specific Ranking Changes

각 모델과 평가 소견 집합에서 점수가 큰 소견에 1위를 부여하고 동점은 평균 순위로 처리한다. Top-3의 경계에서 동점이 발생하면 공통 명칭으로 통일한 영문 소견명의 오름차순으로 세 소견을 확정한다. 사전 순위와 관찰 순위 각각에서 소견별 9개 경로 평균을 뺀다.

$$
\Delta R_{a,d}
=
R_{a,d}-\frac19\sum_{a'}R_{a',d}
$$

$$
\rho_{\mathrm{shift}}
=
\operatorname{Spearman}_{a,d}
(\Delta R_{a,d}^{pred},\Delta R_{a,d}^{obs})
$$

$$
\mathrm{MAE}_{shift}
=
\frac1{9L}
\sum_{a,d}
\lvert\Delta R_{a,d}^{pred}-\Delta R_{a,d}^{obs}\rvert
$$

고정 순위의 예측 변화량은 $\Delta R^{pred}=0$이다. 이때 MAE는 관찰 순위 변화의 절댓값 평균이다. 소견 수를 $L$이라 두면 MIMIC과 NIH 전체에서 모델당 각각 117개와 126개의 순위 변화를 비교한다. Table 4B에서 제안 방법은 조건부 마진 변화 분산이며 MAE의 단위는 순위다.

### 4.6.6 Transfer across Datasets and Findings

공통 7개 소견에는 동일한 법선과 Train 통계량을 적용하고, 두 평가 집합의 원본 마진으로 각각 점수를 구한다. NIH 고유 7개는 고정된 Train 통계량에 해당 프롬프트 법선을 적용한다. 세 부분집합 모두 7개 소견 안에서 예측 순위와 관찰 순위를 다시 계산한다.

### 4.6.7 Classification Robustness

원본과 손상 마진의 부호로 판정 반전율을 구한다. 정답→오답 비율은 원본에서 맞고 손상 후 틀린 영상 수를 전체 영상 수로 나눈 값이다. 두 비율 모두 중간 19단계의 평균을 보고한다.

실제 AUROC $A_{a,k,d}$는 해당 소견의 라벨이 양성인 영상과 비양성인 영상의 마진 차이 $z_k$에 대해 $g(z_k)$를 평균한 값이다. 동점에는 0.5를 준다. 원본 AUROC를 $A_{0,d}$로 두면 실제 저하량과 상대 저하율은 다음과 같다.

$$
\Delta A_{a,d}=\frac1{19}\sum_{k=1}^{19}(A_{0,d}-A_{a,k,d}),\qquad
\Delta A^{rel}_{a,d}=100\,\Delta A_{a,d}/A_{0,d}\quad(A_{0,d}>0).
$$

Test 손상 영상은 관찰값을 계산할 때 사용한다. Test 라벨은 정답→오답 비율과 실제 AUROC 관련 관찰값을 계산할 때 사용한다.

### 4.6.8 Statistical Analysis

모델과 손상을 고정하고 소견별 Spearman ρ를 구한다. 모델마다 9개 경로의 ρ 중앙값을 구한 뒤 5개 모델의 중앙값을 보고한다. Overlap@3은 예측과 관찰 상위 세 소견의 교집합 크기를 3으로 나눈 뒤 45조건의 산술평균을 백분율로 표시한다. Shift ρ와 MAE는 모델별로 계산한 뒤 중앙값을 취한다.

Table 4A에서 모델 $m$과 손상 $a$를 고정하고, 각 관찰 대상의 소견별 순위와 두 예측 순위의 Spearman 상관을 각각 $\rho^T_{m,a}$와 $\rho^Q_{m,a}$로 둔다. Test 원본을 반영했을 때의 변화는 같은 조건 안에서 먼저 계산한다.

$$
\Delta\rho=\operatorname{median}_{m,a}\!\left(\rho^Q_{m,a}-\rho^T_{m,a}\right).
$$

이 집계 순서에 따라 Δρ는 두 대표 ρ를 뺀 값과 다를 수 있다. 5개 모델과 9개 경로의 조합에서 얻은 45개 차이를 기술 통계로 요약한다. Table 3과 Table 5의 굵은 값은 각 열에서 ρ 또는 일치율이 가장 높은 지표를 가리킨다.

# 5. Results

## 5.1 Embedding Geometry on MIMIC Train

**Figure 2C.** MIMIC Train 원본의 전체 분산은 모델 중앙값 기준 0.8017이었다. 중간 단계 $k=10$에서 원본 대비 전체 분산 변화의 모델 중앙값은 Downscaling에서 −0.0129, Contrast 감소에서 +0.0107이었다. 두 경로의 실제 종점 사이 각도는 0.5036°였다. Salt-and-pepper와 Contrast 증가에서는 같은 단계의 분산 변화가 각각 −0.7049와 −0.0302였고, 종점 사이 각도는 63.2815°였다.

## 5.2 Mean Trajectories Relative to Independent References

**Figure 2A.** 원본의 집중도 중앙값은 0.4453이었다. 독립 기준 입력의 집중도는 Gaussian 0.9986, Uniform 0.9986, Salt-and-pepper 0.9988, Grid 0.9974, Solid gray 0.9779였다. 고정된 단일 입력 White와 Black의 집중도는 각각 1이었다.

**Figure 2B.** 실제 종점과 독립 기준 방향의 각도 중앙값은 Gaussian 0.0816°, Uniform 0.0873°, Salt-and-pepper 0.0859°, Grid 0.1050°였다. Solid gray를 기준으로 한 Downscaling과 Contrast 감소는 각각 8.1641°와 8.1626°였다. 원본의 공간 구조가 남는 Contrast 증가의 종점은 독립 S&P 방향과 63.2581° 떨어져 있었다. 각도는 원래 임베딩 공간에서 계산했다.

## 5.3 Conditional Prediction on MIMIC Test and NIH Test

### 5.3.1 Finding-Specific Predictions from Clean Test Margins

조건부 마진 변화 분산에는 소견별 원본 마진 분산을, 조건부 판정 반전율에는 영상별 원본 마진을, 가중 AUROC 저하에는 서로 다른 모든 영상 쌍의 원본 마진 간격과 가중치를 사용했다. 같은 Train 통계량에 MIMIC Test 13개와 NIH Test 14개 소견의 원본 마진을 각각 적용했다. 모델 5개와 손상 경로 9개에서 MIMIC 585개, NIH 630개의 모델·손상·소견 조합에 대해 세 관찰 대상별로 Train 기준과 Test 원본을 반영한 점수를 각각 계산했다.

### 5.3.2 Predicted and Observed Rankings

각 모델에서 손상 경로 36쌍의 관찰 순위 상관을 구했다. 모델별 중앙값을 다시 5개 모델에서 중앙값으로 요약하면, 마진 변화 분산은 MIMIC 0.9066, NIH 0.8637이었고 RMS는 각각 0.4725와 0.4901이었다. 두 집합 모두 각 관찰 대상에서 180쌍이 유효했다.

### Table 3. Prediction of margin sensitivity across datasets

**A. Spearman ρ**

| Method | MIMIC Var ρ | NIH Var ρ | MIMIC RMS ρ | NIH RMS ρ |
|---|---:|---:|---:|---:|
| 조건부 마진 변화 분산 | **0.9890** | **0.9385** | **0.7198** | **0.7495** |
| 조건부 판정 반전율 | 0.0495 | -0.0681 | 0.2198 | 0.3363 |
| 가중 AUROC 저하 | 0.7253 | 0.4462 | 0.4560 | 0.2747 |

**B. Overlap@3 (%)**

| Method | MIMIC Var (%) | NIH Var (%) | MIMIC RMS (%) | NIH RMS (%) |
|---|---:|---:|---:|---:|
| 조건부 마진 변화 분산 | **94.8148** | **82.2222** | **62.2222** | **53.3333** |
| 조건부 판정 반전율 | 16.2963 | 30.3704 | 37.0370 | 45.9259 |
| 가중 AUROC 저하 | 40.7407 | 45.1852 | 34.8148 | 37.7778 |

모든 열에서 집합별 45조건이 유효했다. 표의 행 순서대로 관찰 분산 Top-3와 일치한 소견은 135개 중 MIMIC 128·22·55개, NIH 111·41·61개였다. 관찰 RMS에서는 각각 84·50·47개와 72·62·51개였다. 무작위 일치율은 MIMIC 23.0769%, NIH 21.4286%다.

## 5.4 Contribution of Clean Test Margins and Transfer across Findings

### 5.4.1 Paired Changes in Rank Correlation

Table 4A의 세 지표 쌍은 두 평가 집합 모두에서 45조건 전체가 유효했다. Test 원본 마진을 반영하자 마진 변화 분산의 대표 ρ는 MIMIC의 경우 0.8462에서 0.9890으로, NIH의 경우 0.6264에서 0.9385로 높아졌다. 순위 상관이 높아진 조건은 각각 44개와 41개였고, Δρ는 두 집합 모두 +0.1319였다.

판정 반전율에서 Δρ가 가장 컸다. MIMIC의 대표 ρ는 0.4670에서 0.9725로, NIH의 대표 ρ는 0.5253에서 0.9429로 높아졌다. Δρ는 각각 +0.3132와 +0.3429였다.

AUROC 저하의 Δρ는 MIMIC +0.0275, NIH +0.0176이었다. 대표 ρ는 MIMIC의 경우 0.2308에서 0.2637로 높아졌고, NIH의 경우 0.1033에서 0.0989로 낮아졌다. NIH에서는 45조건 중 28개에서 상관이 높아져 조건별 차이의 중앙값이 양수였다. 각 방법의 상관을 모델별로 먼저 요약한 대표 ρ에서는 Train 기준이 더 높았다.

### 5.4.2 Changes in the Top Three Findings

Table 3B에서 조건부 마진 변화 분산과 가중 AUROC 저하의 Top-3 구성이 달라진 조건은 MIMIC 43개, NIH 41개였다. 나머지 2개와 4개 조건에서는 같은 세 소견의 순서만 달라졌다. 구성이 달라진 조건에서 관찰 분산 상위 세 소견과 일치한 수는 두 지표 순으로 MIMIC 122/129와 49/129, NIH 100/123과 50/123이었다.

### 5.4.3 Corruption-Specific Ranking Changes

**Figure 3A–B.** 각 소견에서 9개 손상의 평균 순위를 빼고 관찰 분산의 순위 변화와 조건부 마진 변화 분산의 순위 변화를 비교했다. 고정 순위 대비 MAE가 감소한 모델은 MIMIC 5개, NIH 4개였다. NIH의 BioViL-T에서는 MAE가 1.1129에서 1.5044로 증가했다.

### 5.4.4 Generalization to New Findings

공통 7개 소견에서 관찰 분산과의 ρ는 MIMIC 1.0000, NIH 0.9643이었다. NIH 고유 7개 소견의 ρ는 0.9643, Shift ρ는 0.6516이었다. 고유 소견에서 5개 모델 중 3개의 MAE가 감소했고, 모델별 MAE의 중앙값은 고정 순위 0.5150, 조건부 마진 변화 분산 0.5538이었다.

### Table 4. Contribution of clean test margins and transfer of variance rankings

**A. Test 원본 마진 반영에 따른 예측 성능 변화**

| 예측 지표 | MIMIC ρ | MIMIC Δρ | NIH ρ | NIH Δρ |
|---|---:|---:|---:|---:|
| Train 마진 변화 분산 | 0.8462 | — | 0.6264 | — |
| 조건부 마진 변화 분산 | **0.9890** | +0.1319 | **0.9385** | +0.1319 |
| Train 판정 반전율 | 0.4670 | — | 0.5253 | — |
| 조건부 판정 반전율 | **0.9725** | +0.3132 | **0.9429** | +0.3429 |
| Train AUROC 저하 | 0.2308 | — | **0.1033** | — |
| 가중 AUROC 저하 | **0.2637** | +0.0275 | 0.0989 | +0.0176 |

각 지표의 첫 행은 Train 기준, 둘째 행은 Test 원본 마진을 반영한 결과다. ρ는 모델별로 9개 경로의 중앙값을 구한 뒤 5개 모델의 중앙값을 취했다. Δρ는 같은 조건에서 둘째 행의 ρ에서 첫 행의 ρ를 뺀 45개 차이의 중앙값이다. 굵은 값은 각 쌍에서 더 높은 대표 ρ를 나타낸다.

**B. 순위 변화와 신규 소견 전이**

| 평가 집합 | 분산 ρ | Shift ρ | 유효 모델 수 | 고정 순위 MAE | 제안 방법 MAE |
|---|---:|---:|---:|---:|---:|
| MIMIC 전체 13 | 0.9890 | 0.8692 | 5/5 | 1.2422 | 0.5280 |
| NIH 전체 14 | 0.9385 | 0.6687 | 5/5 | 1.1623 | 1.0758 |
| MIMIC 공통 7 | 1.0000 | 0.8211 | 5/5 | 0.6208 | 0.2575 |
| NIH 공통 7 | 0.9643 | 0.6004 | 5/5 | 0.6032 | 0.5432 |
| NIH 고유 7 | 0.9643 | 0.6516 | 5/5 | 0.5150 | 0.5538 |

Table 4B의 분산 ρ는 모델과 손상을 고정한 소견별 순위 일치도다. Shift ρ와 두 MAE는 각 소견이 손상에 따라 평균 순위에서 얼마나 벗어나는지를 평가한다.

## 5.5 Prediction Flips and Classification Performance

소견별 양성·비양성 영상 수는 MIMIC에서 각각 63–1,211장과 2,192–3,340장, NIH에서 86–6,112장과 19,484–25,510장이었다. 소견별 원본 AUROC의 모델 중앙값은 MIMIC에서 0.5215–0.8282, NIH에서 0.5723–0.7844였다. 소견과 모델별 원본 수치는 [MIMIC Test](../code/main/outputs/mimic_test/clean.csv)와 [NIH Test](../code/main/outputs/nih_test/clean.csv)에 정리돼 있다.

### Table 5. Association with classification robustness

**A. MIMIC Test**

| Method | Flip ρ | Correct→Wrong ρ | ΔAUROC ρ | Relative ΔAUROC ρ |
|---|---:|---:|---:|---:|
| 조건부 마진 변화 분산 | 0.0220 | 0.2747 | **0.4011** | **0.2253** |
| 조건부 판정 반전율 | **0.9725** | 0.0495 | -0.1484 | -0.0714 |
| 가중 AUROC 저하 | -0.1374 | **0.4560** | 0.2637 | 0.2143 |

**B. NIH Test**

| Method | Flip ρ | Correct→Wrong ρ | ΔAUROC ρ | Relative ΔAUROC ρ |
|---|---:|---:|---:|---:|
| 조건부 마진 변화 분산 | 0.1868 | -0.0418 | **0.2308** | **0.2484** |
| 조건부 판정 반전율 | **0.9429** | **0.1473** | 0.0549 | 0.1692 |
| 가중 AUROC 저하 | -0.0462 | -0.0549 | 0.0989 | 0.1033 |

각 집합의 모든 비교에서 45조건이 유효했다. 조건부 판정 반전율과 실제 반전율의 ρ는 MIMIC 0.9725, NIH 0.9429였다. 같은 지표와 정답→오답 비율의 ρ는 각각 0.0495와 0.1473이었다. Table 5의 세 예측 지표 중 실제 AUROC 저하와의 상관은 두 집합 모두 조건부 마진 변화 분산이 가장 높았다. 가중 AUROC 저하와 실제 저하량의 ρ는 각각 0.2637과 0.0989였다.

# 6. Discussion and Conclusion

## 6.1 Concentration and Mean Trajectories

Downscaling과 Contrast 감소는 종점의 평균 방향이 0.5036° 차이였지만, 중간 단계 $k=10$에서 원본 대비 전체 분산 변화의 부호가 달랐다. Salt-and-pepper와 Contrast 증가는 같은 이진 영상 기준을 공유해도 실제 종점 사이 각도가 63.2815°였다. 두 관찰은 각 손상의 중간 단계에서 원본과 손상 영상의 대응을 유지해 통계량을 추정한 이유를 보여준다.

## 6.2 From Train Statistics to Clean Test Margins

Table 4A는 같은 MIMIC Train 통계량과 소견별 법선을 사용하면서 원본 마진 분포를 바꾼 결과다. 마진 변화 분산의 보정량은 두 집합의 원본 마진 분산 차이와 $(\beta_k-1)^2$의 곱이다. 기울기가 1에 가까우면 이 항은 작고, 0에 가까우면 두 집합의 분산 차이가 거의 그대로 반영된다. 이 보정을 적용하자 MIMIC과 NIH 모두에서 관찰 분산과의 순위 상관이 높아졌다.

판정 반전율은 두 집합에서 Δρ가 가장 컸다. 이 예측은 같은 분산을 가진 소견에서도 결정경계 근처의 영상 수와 예상 이동 방향에 따라 달라진다. Train 정규분포에 대해 구한 평균을 Test 영상별 확률의 평균으로 바꾸면 각 집합에서 경계에 가까운 영상이 차지하는 비중이 반영된다.

## 6.3 Overall Rankings and Corruption-Specific Changes

Table 4B의 고정 순위는 소견마다 손상에 따른 순위 변화량을 0으로 두는 기준이다. Table 4A의 Train 기준은 각 손상 경로의 통계량을 따로 사용하므로 손상에 따라 예측 순위가 달라질 수 있다.

조건부 마진 변화 분산은 두 평가 집합에서 전체 소견의 순위를 잘 예측했다. 소견마다 9개 손상에 걸친 평균 순위를 뺀 뒤 계산한 Shift ρ는 MIMIC 0.8692, NIH 0.6687이었다. 고정 순위 대신 조건부 마진 변화 분산을 적용하자 MIMIC의 MAE는 1.2422에서 0.5280으로, NIH의 MAE는 1.1623에서 1.0758로 줄었다. NIH 고유 7개에서는 분산 ρ가 0.9643이었지만 MAE 중앙값은 0.5150에서 0.5538로 높아졌다. 외부 집합에서는 변화 분산이 큰 소견을 잘 찾아도 손상에 따라 각 소견이 몇 순위 이동하는지 예측할 때의 이득은 작았다.

## 6.4 Transfer across Datasets and Findings

공통 7개 소견은 결정경계 법선과 Train 조건부 관계를 공유한다. 평가 집합의 원본 마진 분포가 달라지면 같은 소견에서도 예측값이 달라진다. NIH 고유 7개에서는 고정한 Train 통계량에 새 법선을 적용했다. 여기서 신규 소견은 손상 통계량을 추정할 때 지정할 필요가 없었던 소견을 뜻한다.

## 6.5 Margin Changes and Classification Robustness

판정 반전에는 정답에서 오답으로, 오답에서 정답으로 바뀌는 경우가 모두 포함된다. 조건부 판정 반전율의 ρ는 전체 반전율에서 MIMIC 0.9725, NIH 0.9429였고 정답→오답 비율에서는 0.0495와 0.1473이었다. 판정이 자주 바뀌는 소견을 잘 찾아도 원래 맞았던 판정이 오답으로 바뀌는 비율과의 순위 상관은 낮았다.

AUROC 저하 예측에서는 Train과 Test 모두 원본 마진에서 양성 가중치와 영상 순서를 정한다. Test 원본을 반영하면 영상 쌍의 실제 마진 간격은 알 수 있지만, 순서가 바뀐 쌍이 실제 양성·비양성 쌍인지와 어느 쪽이 양성인지는 여전히 가중치로 추정한다. 두 예측식에서 순서 반전의 기여는 항상 0 이상이다. 실제 AUROC 저하에는 원본에서 잘못 정렬된 쌍의 순서가 회복되는 효과도 들어간다. 손상 후 AUROC가 원본보다 높은 조합은 MIMIC 585개 중 29개, NIH 630개 중 22개였다.

영상 쌍의 분포를 바꿨을 때 AUROC 저하의 Δρ는 두 집합 모두 세 관찰 대상 중 가장 작았다. 특히 NIH에서 대표 ρ는 두 방법 모두 0.1 부근이었다. 따라서 판정 안정성은 원본 마진으로 소견별 순위를 추정할 수 있지만, 실제 판별력 저하는 라벨로 확인한 양성·비양성 쌍의 순서 변화를 따로 평가해야 한다.

## 6.6 Limitations

단계별 조건부 평균에는 선형 관계를, 잔차에는 등분산 정규분포를 가정했다. 영상 쌍의 순서 확률은 조건부 잔차가 서로 독립이라는 가정에 의존한다. 동일 환자의 반복 영상과 소견별 원본 마진 위치에 따른 잔차 분산 차이가 이 근사에 영향을 줄 수 있다. 양성 가중치는 프롬프트와 온도 설정에 의존하며, BioViL-T의 온도는 가정값이다. 판정 반전율과 AUROC 저하의 Δρ에는 Train과 Test의 원본 마진 분포 차이와 정규분포 근사에서 경험분포로 바꾼 효과가 함께 반영된다.

두 평가 집합의 기존 분석 이력, 체크포인트별 사전학습 분할, 환자 구성과 라벨 정의 차이를 고려해 결과를 해석한다. 평가 범위는 동일한 전처리와 단계 가중치를 사용한 9종의 합성 손상이다. 보고한 ρ는 소견별 순위 일치도를 측정한다.

## 6.7 Conclusion

MIMIC Train에서 추정한 손상 전후의 관계에 Test 원본 마진을 반영하면 두 평가 집합에서 마진 변화 분산과 판정 반전율의 소견별 순위 일치도가 높아졌다. 조건별 ρ 차이의 중앙값은 판정 반전율에서 MIMIC +0.3132, NIH +0.3429로 가장 컸다. 조건부 마진 변화 분산의 상위 세 소견 일치율은 각각 94.8148%와 82.2222%였다. 가중 AUROC 저하와 실제 저하량의 ρ는 0.2637과 0.0989였다. 원본 마진은 판정이 불안정한 소견을 선별하는 데 유용했고, 실제 판별력 저하를 판단하려면 라벨에 기반한 별도 검증이 필요했다.

# Submission plan and internal records

**제출본 구성안.** LNCS 기준 본문 8쪽을 목표로 제목·초록 0.5쪽, 서론 0.9쪽, 관련 연구 0.5쪽, 방법 2.0쪽, 실험 1.3쪽, 결과 2.1쪽, 논의와 결론 0.7쪽으로 배분한다. 참고문헌은 최대 2쪽을 잠정 기준으로 두고 MICCAI 2027 최종 지침을 확인한다. 표는 8pt 이상 텍스트로 작성하고, 코드와 데이터 사용 정보를 익명 심사 요건에 맞춘다. 데이터 이용 조건과 소속기관의 윤리 심의 정보를 제출 전에 확인한다.

| 그림 | 구성 |
|---|---|
| Figure 1 | Train 단계별 통계 추정, Test 원본 마진이 주어졌을 때 손상 마진의 분포와 세 예측값 |
| Figure 2 | 독립 입력 집중도, 실제 경로와 기준 방향의 각도, 단계별 원본 대비 분산 변화 |
| Figure 3 | MIMIC Test(A)와 NIH Test(B)의 손상별 예측 순위 변화와 관찰 순위 변화 |

**버전별 변경점**

- [v4.1](outline_v4.1.md)에서는 원본과 독립 기준 방향으로 Global·Local Plane을 구성하고, 질환 법선과 평면의 직교각으로 마진 변화 RMS 순위를 예측했다.
- [v4.2](outline_v4.2.md)에서는 Train 원본과 손상 영상의 변위 공분산을 법선에 투영해 마진 변화 분산을 주 평가 대상으로 삼았다. RMS는 보조 관찰값으로 유지했다.
- [v4.3](outline_v4.3.md)에서는 Train 통계 고정, 법선 투영, Test 관찰의 순서를 명시했다. Top-3 구성 교체와 순서 변경을 구분하고 본 실험과 파일럿을 분리했다.
- [v4.4](outline_v4.4.md)에서는 단계별 Train 통계량에 각 Test 영상의 원본 마진을 결합했다. 조건부 마진 변화 분산, 조건부 판정 반전율, 가중 AUROC 저하로 예측 지표를 한정하고 두 평가 집합의 순위 일치도를 비교했다.
- [v4.5](outline_v4.5.md)에서는 서론에서 마진 변화, 판정 반전, 영상 쌍의 순서 변화를 구분하고 관련 연구에 라벨 없는 AUROC 추정과 소견별 성능 예측을 보강했다. 방법에는 변위 공분산의 고유방향과 법선의 각도, Train과 Test의 원본 마진 분산 차이에 따른 보정항, 양방향 영상 쌍의 가중치를 합쳐 저하량을 구하는 과정을 명시했다.
- **v4.6**에서는 각 관찰 대상에 대해 Train 기준과 Test 원본 마진을 반영한 예측을 3.6절에서 짝지어 유도했다. Table 4A에 각 방법의 대표 ρ와 조건별 차이의 중앙값을 제시하고, 세 관찰 대상에서 Test 원본 마진의 기여가 어떻게 달라지는지 논의했다.

**본 실험 자료.** [Train 통계 추정](../code/utils/5_train_estimation.py)에서 구한 평균·공분산과 소견별 프롬프트로 Train 기준을 계산하고, 같은 통계량과 원본 Test 임베딩으로 Test 원본을 반영한 예측을 구했다. [MIMIC 관찰값](../code/main/outputs/mimic_test/observed.csv)과 [NIH 관찰값](../code/main/outputs/nih_test/observed.csv)을 평가 집합·모델·경로·소견으로 대응시키고 [순위 집계](../code/main/experiments/section53_prediction.py)와 [분류 평가](../code/main/experiments/section55_classification.py)의 기준을 적용했다. Table 4A의 Train 판정 반전율은 이변량 정규분포의 경계 통과 확률로, Train AUROC 저하는 3.6.3절의 일차원 적분으로 계산했다. 예측값 계산과 표 3–5의 집계는 메모리에서 수행했다.

**파일럿 기록.** NIH Test에서 추정하고 MIMIC Test에서 평가한 기존 표 P1·P2와 상세 비교는 [v4.3의 내부 연구 기록](outline_v4.3.md#submission-plan-and-internal-records)에 수록했다.

# References

1. Radford et al. [Learning Transferable Visual Models From Natural Language Supervision](https://proceedings.mlr.press/v139/radford21a.html). ICML, 2021.
2. Liang et al. [Mind the Gap: Understanding the Modality Gap in Multi-modal Contrastive Representation Learning](https://proceedings.neurips.cc/paper_files/paper/2022/hash/702f4db7543a7432431df588d57bc7c9-Abstract-Conference.html). NeurIPS, 2022.
3. Chowers et al. [Is the Modality Gap a Bug or a Feature? A Robustness Perspective](https://openaccess.thecvf.com/content/CVPR2026/papers/Chowers_Is_the_Modality_Gap_a_Bug_or_a_Feature_A_CVPR_2026_paper.pdf). CVPR, 2026.
4. Bao et al. [Mint: A Simple Test-Time Adaptation of Vision-Language Models against Common Corruptions](https://proceedings.neurips.cc/paper_files/paper/2025/file/54df19dc823e2cacff6d26640bac6c10-Paper-Conference.pdf). NeurIPS, 2025.
5. Hendrycks and Dietterich. [Benchmarking Neural Network Robustness to Common Corruptions and Perturbations](https://openreview.net/forum?id=HJz6tiCqYm). ICLR, 2019.
6. Garg et al. [Leveraging Unlabeled Data to Predict Out-of-Distribution Performance](https://openreview.net/forum?id=o_HsiMPYh_x). ICLR, 2022.
7. Johnson et al. [MIMIC-CXR, a De-identified Publicly Available Database of Chest Radiographs with Free-text Reports](https://pubmed.ncbi.nlm.nih.gov/31831740/). Scientific Data, 2019.
8. Wang et al. [ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax Diseases](https://openaccess.thecvf.com/content_cvpr_2017/papers/Wang_ChestX-ray8_Hospital-Scale_Chest_CVPR_2017_paper.pdf). CVPR, 2017.
9. Tiu et al. [Expert-level Detection of Pathologies from Unannotated Chest X-ray Images via Self-supervised Learning](https://pubmed.ncbi.nlm.nih.gov/36109605/). Nature Biomedical Engineering, 2022.
10. Boecking et al. [Making the Most of Text Semantics to Improve Biomedical Vision–Language Processing](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136960001.pdf). ECCV, 2022.
11. Bannur et al. [Learning to Exploit Temporal Structure for Biomedical Vision-Language Processing](https://openaccess.thecvf.com/content/CVPR2023/papers/Bannur_Learning_To_Exploit_Temporal_Structure_for_Biomedical_Vision-Language_Processing_CVPR_2023_paper.pdf). CVPR, 2023.
12. You et al. [CXR-CLIP: Toward Large Scale Chest X-ray Language-Image Pre-training](https://doi.org/10.1007/978-3-031-43895-0_10). MICCAI, LNCS 14221, 101–111, 2023.
13. Imam et al. [On the Robustness of Medical Vision-Language Models: Are They Truly Generalizable?](https://doi.org/10.1007/978-3-031-98688-8_17). MIUA 2025, LNCS 15916, 233–256, 2026.
14. Wang et al. [Implicit Semantic Data Augmentation for Deep Networks](https://proceedings.neurips.cc/paper_files/paper/2019/hash/15f99f2165aa8c86c9dface16fefd281-Abstract.html). NeurIPS, 2019.
15. Lu et al. [Prompt Distribution Learning](https://openaccess.thecvf.com/content/CVPR2022/papers/Lu_Prompt_Distribution_Learning_CVPR_2022_paper.pdf). CVPR, 2022.
16. Baumann et al. [Post-hoc Probabilistic Vision-Language Models](https://proceedings.iclr.cc/paper_files/paper/2026/hash/8d35d225230a9d77b29c1dd300e48ad9-Abstract-Conference.html). ICLR, 2026.
17. Robbins et al. [Will It Zero-Shot?: Predicting Zero-Shot Classification Performance for Arbitrary Queries](https://doi.org/10.1109/ICDMW69685.2025.00181). IEEE ICDM Workshops, 1513–1523, 2025.
18. Flühmann et al. [Label-Free Estimation of Clinically Relevant Performance Metrics Under Distribution Shifts](https://doi.org/10.1007/978-3-032-06593-3_8). UNSURE at MICCAI 2025, LNCS 16166, 81–90, 2026.
19. Hanley and McNeil. [The Meaning and Use of the Area under a Receiver Operating Characteristic (ROC) Curve](https://pubmed.ncbi.nlm.nih.gov/7063747/). Radiology 143(1), 29–36, 1982.
20. Tu et al. [An Empirical Study Into What Matters for Calibrating Vision-Language Models](https://proceedings.mlr.press/v235/tu24a.html). ICML, 2024.
