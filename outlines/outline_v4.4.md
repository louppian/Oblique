# Predicting Corruption-Induced Margin Changes, Decision Flips, and AUROC Degradation in Chest X-Ray Vision-Language Models

## Abstract

같은 흉부 X선 영상에 손상을 가해도 소견마다 마진이 달라지는 정도와 판정이 바뀌는 빈도가 다르다. 의료 영상·언어 모델(VLM) 5개에서 MIMIC-CXR Train 237,972장의 원본과 손상 임베딩을 짝지어 손상 9종의 단계별 평균과 공분산, 원본과의 교차공분산을 추정했다. 이 통계량을 소견별 결정경계 법선에 투영하고, 평가 영상의 원본 마진이 주어졌을 때 손상 후 마진의 조건부 분포를 구했다. 이 분포에서 조건부 마진 변화 분산, 조건부 판정 반전율, 가중 AUROC 저하를 계산했다.

MIMIC-CXR Test 3,403장과 NIH ChestX-ray14 Test 25,596장에서 각 예측값과 관찰값의 소견별 순위를 비교했다. 두 집합에서 마진 변화 분산의 Spearman ρ는 각각 **0.9890과 0.9385**, 판정 반전율은 **0.9725와 0.9429**였다. 가중 AUROC 저하와 실제 AUROC 저하의 ρ는 **0.2637과 0.0989**였다. Train 통계량과 평가 집합의 원본 영상을 이용해 마진 변화가 크거나 판정이 자주 바뀌는 소견을 선별했다. 실제 AUROC 저하 순위와의 일치도는 상대적으로 낮았다.

**Keywords** Chest X-ray · Vision-Language Models · Zero-Shot Classification · Conditional Margin Distribution · Corruption Robustness

# 1. Introduction

흉부 X선 한 장을 손상시키면 모든 소견이 같은 영상 임베딩의 변위를 공유한다. 소견별 판정 마진의 변화량은 이 변위가 각 소견의 판별 방향에 얼마나 투영되는지에 따라 달라진다. 판정 반전에는 각 영상의 원본 마진과 결정경계 사이의 거리가, AUROC 저하에는 양성·비양성 영상 사이의 원본 마진 간격과 손상 후 순서가 관여한다.

모델당 영상 $N$장에 손상 9종을 적용하고 중간 19단계를 평가하면 $171N$개의 영상·조건 조합이 생긴다. MIMIC Train은 40,693,212개, MIMIC Test는 581,913개, NIH Test는 4,376,916개다. 원본·종점을 제외하고 캐시 재사용을 반영하기 전의 논리적 규모다. 한 번 구축한 손상 구조로 새 평가 집합의 순위를 먼저 추정하면 직접 측정할 조합을 좁힐 수 있다.

원본 마진이 0 근처에 몰린 소견에서는 작은 이동으로도 여러 영상의 판정이 바뀔 수 있다. 모든 마진에 같은 값이 더해지면 판정이 바뀌어도 영상 간 순서는 유지된다. 이 차이를 반영하기 위해 Train에서 손상 전후 마진의 관계를 추정하고, 각 Test 영상의 실제 출발 위치에서 손상 후 마진 분포를 예측한다.

**Contributions**

1. MIMIC Train에서 손상 유형과 단계별로 원본·손상 임베딩의 평균, 공분산 및 교차공분산을 추정하고, 소견별 법선에 투영해 원본 마진과 손상 마진의 관계를 구한다.
2. Test 원본 마진에 조건화한 하나의 분포에서 영상 간 마진 변화 분산, 영상별 판정 반전 확률의 평균, 영상 쌍의 순서 변화에 따른 가중 AUROC 저하를 도출한다.
3. MIMIC Test와 NIH Test에서 세 예측과 실제 변화의 소견별 순위를 비교하고, 손상별 분산 순위 변화와 공통·고유 소견으로의 전이를 평가한다.

# 2. Related Work

CLIP은 이미지와 텍스트를 공통 공간에 배치하고 텍스트 표현과의 유사도로 영상을 분류한다 [1]. Liang 등은 모달리티 간 간격의 형성을, Chowers 등은 이 간격의 방향과 모달리티 내부 변동의 직교성이 강건성과 맺는 관계를 분석했다 [2,3]. 여기서는 한 영상의 손상 전후 차이를 각 소견의 판별 방향에 투영한다.

ImageNet-C는 손상 유형과 강도에 따른 분류 성능을 비교한다 [5]. 의료 VLM에서도 촬영 잡음과 인공물에 대한 강건성을 여러 영상 양식에서 평가했다 [13]. Mint는 손상에 따른 클래스 간·내 분산의 감소를 분석하고 이를 테스트 시점 적응에 활용했다 [4]. 손상 후 영상들이 한곳에 모여도 각 영상의 출발점에 따라 이동량은 다르다. 이 차이를 측정하기 위해 동일 영상의 원본과 손상 임베딩을 짝짓는다.

ISDA는 클래스별 특징 공분산으로 의미적 변동을 모델링하고 [14], ProDA는 프롬프트에 따른 분류 가중치의 분포를 학습한다 [15]. BayesVLM은 투영층의 불확실성을 임베딩과 예측으로 전파한다 [16]. 여기서는 원본과 손상 임베딩 사이의 교차공분산을 이용해 원본 마진으로 설명되는 변동과 잔차 분산을 구분한다.

ATC는 레이블이 없는 목표 데이터의 신뢰도 분포를 활용해 정확도를 추정한다 [6]. Will It Zero-Shot?은 주어진 질의에 대한 VLM의 분류 성능을 예측한다 [17]. 본 연구는 평가 집합을 손상시키기 전에 모델과 손상 유형을 고정하고, 우선 검증할 소견의 상대 순위를 추정한다. 목표 집합에서 측정한 분류 성능은 사전 점수의 활용 범위를 평가하는 데 쓴다.

# 3. Method

**Figure 1.** MIMIC Train의 원본·손상 영상 쌍에서 단계별 통계량을 추정한다. 소견별 프롬프트로 얻은 법선과 Test 원본 영상으로 손상 후 마진의 조건부 분포를 구한다. 이 분포에서 세 예측값을 계산하고, 별도로 측정한 Test 손상 결과와 비교한다.

모델을 고정한다. $i,d,a,k,c$는 각각 영상, 소견, 손상, 단계, 독립 기준 입력을 뜻한다. 경험적 공분산은 영상 수 $N$으로 나눈다.

## 3.1 Embedding Geometry along Corruption Paths

정규화한 원본 영상 임베딩을 $u_i\in\mathbb S^{p-1}$, 손상 경로 $a$의 단계 $k$에서 얻은 임베딩을 $u_{i,k}^a$로 둔다. 모든 경로에서 $u_{i,0}^a=u_i$이다. 평균 임베딩 $\mu_{a,k}=\mathbb E_i u_{i,k}^a$의 길이 $R_{a,k}=\|\mu_{a,k}\|$는 집중도이고, $\gamma_a(k)=\mu_{a,k}/R_{a,k}$는 평균 방향이다. 이때 임베딩 공분산 $\Sigma_{a,k}$의 대각합인 전체 분산은 집중도로 구할 수 있다.

$$
\operatorname{tr}(\Sigma_{a,k})=1-R_{a,k}^2
=\tfrac12\mathbb E_{i,j}\|u_{i,k}^a-u_{j,k}^a\|^2.
$$

여기서 $i,j$는 같은 단계에서 독립적으로 복원 추출한 영상이다. 독립 기준 입력의 평균 임베딩 $\mu_c$에도 같은 정의를 적용해 $R_c=\|\mu_c\|$, $b_c=\mu_c/R_c$를 구한다. 두 기준 방향의 각도는 $\arccos(b_c^\top b_{c'})$이며, 손상 경로가 기준 방향에 접근하는 정도는 $\arccos(\gamma_a(k)^\top b_c)$로 측정한다.

## 3.2 Corruption Displacement Covariance

각 단계의 평균 방향은 영상 집합의 이동을 보여준다. 영상별로 얼마나 다르게 이동했는지 측정하기 위해 동일 영상의 대응을 유지한 채 변위를 구한다.

$$
\Delta u_{i,k}^a=u_{i,k}^a-u_i,\qquad
\Sigma_{\Delta,a,k}=\operatorname{Cov}_i(\Delta u_{i,k}^a).
$$

$\Sigma_I$는 원본 공분산, $\Sigma_{a,k;0}$은 대응 손상·원본 임베딩의 교차공분산이다.

$$
\Sigma_{\Delta,a,k}=\Sigma_{a,k}+\Sigma_I-\Sigma_{a,k;0}-\Sigma_{a,k;0}^\top.
$$

원본 정보가 남는 중간 단계와 종점에서는 손상 영상과 원본 사이의 교차공분산을 유지한다. 독립 기준 입력의 임베딩 공분산을 $\Sigma_c$로 둔다. 종점 임베딩이 원본과 독립이고 그 분포가 기준 입력의 임베딩 분포와 같으면 모집단에서 $\Sigma_{\Delta,a,20}=\Sigma_I+\Sigma_c$가 된다.

## 3.3 From InfoNCE to Zero-Shot Decision Boundaries

정규화한 영상과 텍스트 임베딩 $u_i,t_j\in\mathbb S^{p-1}$에 대해 $s_{ij}=u_i^\top t_j/\tau$로 둔다. 배치 크기 $B$의 대칭 InfoNCE는 다음과 같다.

$$
\mathcal L=-\frac1{2B}\sum_i\left[\log\frac{e^{s_{ii}}}{\sum_j e^{s_{ij}}}
+\log\frac{e^{s_{ii}}}{\sum_j e^{s_{ji}}}\right].
$$

소견별로 긍정·부정 표현을 각각 $K=10$개씩 사용해 두 평균의 차벡터와 단위 법선을 구한다.

$$
w_d=\frac1K\sum_j(t_{d,j}^{+}-t_{d,j}^{-}),\quad h_d=w_d/\|w_d\|,
\quad\tilde m_d(u)=u^\top h_d.
$$

결정경계는 $\tilde m_d(u)=0$이다. 정규화 마진으로 판정과 영상 간 순서를 정한다. 가중 AUROC 저하에서 소견별 양성 가중치를 구할 때는 $\|w_d\|/\tau$를 다시 곱해 원래 로짓 차이 $u^\top w_d/\tau$를 사용한다.

## 3.4 Mean Corruption Trajectories and Decision Boundaries

평균 임베딩의 변화는 $d\mu_a=\gamma_a\,dR_a+R_a\,d\gamma_a$이다. 손상 경로 $a$를 고정하고 아래에서 경로 첨자를 생략한다. 원본 방향 $\gamma_0$을 기준으로 먼저 집중도를 바꾸고, 단계 $k$의 집중도에서 방향을 바꾸면 평균 마진 변화는 다음과 같이 분해된다.

$$
\Delta\bar m_{k,d}=(\mu_k-\mu_0)^\top h_d
=\underbrace{(R_k-R_0)\gamma_0^\top h_d}_{\text{Concentration}}
+\underbrace{R_k(\gamma_k-\gamma_0)^\top h_d}_{\text{Direction}}.
$$

이 식은 평균 마진이 이동하는 이유를 설명한다. 개별 영상의 손상 후 위치를 추정하려면 원본과 손상 마진이 함께 변하는 정도도 필요하다.

## 3.5 Conditional Distribution of Corrupted Margins

### 3.5.1 Projecting Paired Train Statistics

손상 경로 $a$와 소견 $d$를 고정한다. Train의 원본 마진을 $X=u^\top h_d$, 단계 $k$의 손상 마진을 $Y_k=(u_k^a)^\top h_d$로 둔다. 평균 벡터와 공분산 행렬을 법선에 투영해 다섯 통계량을 얻는다.

$$
\begin{aligned}
b_0&=\mu_0^\top h_d, & b_k&=\mu_{a,k}^\top h_d,\\
v_0&=h_d^\top\Sigma_I h_d, & v_k&=h_d^\top\Sigma_{a,k}h_d,\\
c_k&=h_d^\top\Sigma_{a,k;0}h_d.
\end{aligned}
$$

3.2절에서 정의한 변위 공분산을 투영하면 Train의 마진 변화 분산은 $h_d^\top\Sigma_{\Delta,a,k}h_d=v_0+v_k-2c_k$이다. Test에서는 원본 마진의 분포가 달라질 수 있으므로 단계별 통계량을 유지하고 각 영상의 원본 위치를 반영한다.

### 3.5.2 Conditioning on Clean Test Margins

Train에서 $(X,Y_k)$를 이변량 정규분포로 근사한다. 평가 집합 $Q$의 원본 영상 $i$에 대해 $x_i=(u_i^Q)^\top h_d$를 구하고, Train 분포에서의 위치를 $Z_i=(x_i-b_0)/\sqrt{v_0}$로 표준화한다. $v_0>0$에서 손상 마진 $Y_{ik}$의 조건부 평균과 잔차 분산은 다음과 같다.

$$
\begin{aligned}
\beta_k&=\frac{c_k}{v_0}, &
s_k^2&=v_k-\frac{c_k^2}{v_0},\\
\hat m_{ik}&=b_k+\beta_k(x_i-b_0)
=b_k+\frac{c_k}{\sqrt{v_0}}Z_i, &
Y_{ik}\mid x_i&\sim\mathcal N(\hat m_{ik},s_k^2).
\end{aligned}
$$

각 모델·손상·단계·소견 안에서 모든 영상에 같은 잔차 분산 $s_k^2$을 적용한다. Train에서 추정한 조건부 관계가 두 Test 집합에도 유지된다고 가정한다. $Z_i$는 해당 소견의 Train 영상 전체에 대한 상대 위치다.

## 3.6 Three Predictions from the Conditional Distribution

### 3.6.1 조건부 마진 변화 분산

조건부 평균 변화는 $\hat m_{ik}-x_i=(b_k-b_0)+(\beta_k-1)(x_i-b_0)$이다. Test 원본 마진의 경험분포에 전체분산법칙을 적용한다.

$$
\boxed{\widehat V_k^Q
=\operatorname{Var}_{i\sim Q}(\hat m_{ik}-x_i)+s_k^2
=(\beta_k-1)^2\operatorname{Var}_{i\sim Q}(x_i)+s_k^2.}
$$

첫 항은 영상별 예상 변화량의 분산이고 둘째 항은 원본 마진이 주어졌을 때 남는 분산이다. 원본 분산에 Train 값 $v_0$을 대입하면 $v_0+v_k-2c_k$가 된다. Test 원본 분산이 달라질 때 예측값의 차이는 $(\beta_k-1)^2(\operatorname{Var}_Q(x)-v_0)$이다.

### 3.6.2 조건부 판정 반전율

마진이 0 이상일 때 양성으로 판정한다. 원본에서 양성이면 손상 마진이 0보다 작아질 확률을, 비양성이면 0 이상이 될 확률을 계산한다. $\Phi$는 표준정규 누적분포함수다.

$$
\boxed{\widehat F_k^Q=\frac{1}{N_Q}\sum_i
\begin{cases}
\Phi(-\hat m_{ik}/s_k), & x_i\ge 0,\\
\Phi(\hat m_{ik}/s_k), & x_i<0.
\end{cases}}
$$

각 영상의 원본 마진이 경계에서 얼마나 떨어져 있는지와 손상 후 어느 방향으로 이동하는지가 모두 반영된다.

### 3.6.3 가중 AUROC 저하

원본 영상의 긍정·부정 프롬프트 간 로짓 차이로 양성 가중치 $p_i$를 구한다. 서로 다른 두 영상 $i,j$를 순서대로 양성·비양성으로 간주할 가중치는 $\omega_{ij}$이다.

$$
p_i=\operatorname{sigmoid}\!\left(\frac{\|w_d\|x_i}{\tau}\right),\qquad
\omega_{ij}=p_i(1-p_j),\qquad W=\sum_{i\ne j}\omega_{ij}.
$$

두 영상의 조건부 잔차가 서로 독립이면 손상 후 마진 차이의 평균은 $\beta_k(x_i-x_j)$이고 분산은 $2s_k^2$이다. $g(z)=\mathbf1[z>0]+\tfrac12\mathbf1[z=0]$로 두고 원본과 손상 단계에 같은 가중치를 사용한다.

$$
\widehat A_0^Q=\frac{\sum_{i\ne j}\omega_{ij}g(x_i-x_j)}{W},
\qquad
\widehat A_k^Q=\frac{\sum_{i\ne j}\omega_{ij}
\Phi\!\left(\frac{\beta_k(x_i-x_j)}{\sqrt{2}\,s_k}\right)}{W}.
$$

두 방향의 항을 한 쌍으로 묶으면 실제 계산에 사용한 식을 얻는다.

$$
\boxed{\widehat{\Delta A}_k^Q=\widehat A_0^Q-\widehat A_k^Q
=\frac{1}{W}\sum_{i<j}|p_i-p_j|\,
\Phi\!\left(-\frac{\beta_k|x_i-x_j|}{\sqrt{2}\,s_k}\right).}
$$

분자는 각 영상 쌍을 한 번씩 합산한다. 분모는 양방향 가중치의 합으로 $\big(\sum_i p_i\big)\big(\sum_j(1-p_j)\big)-\sum_i p_i(1-p_i)$이다. $p_i$는 프롬프트 유사도에서 얻은 대리 가중치다. $p_i$가 $x_i$에 대해 단조 증가하므로 예측 저하량은 항상 0 이상이다.

$s_k=0$인 단계에서는 $\hat m_{ik}$의 부호와 영상 쌍의 $g(\hat m_{ik}-\hat m_{jk})$를 직접 사용한다. Downscaling에서 모델 입력 해상도와 같은 단계는 원본 임베딩을 재사용하므로 세 변화량이 모두 0이다. 세 예측값 모두 중간 단계 $k=1,\ldots,19$에서 먼저 계산한 뒤 산술평균한다.

# 4. Experimental Setup

## 4.1 Models and MIMIC-CXR Train

CheXzero [9], BioViL [10], BioViL-T [11], CXR-CLIP-R50과 CXR-CLIP-SwinT [12]를 사용한다. 다섯 모델은 영상과 텍스트 임베딩의 내적으로 소견을 판정하며 인코더, 입력 크기, 임베딩 차원이 다르다. BioViL-T에는 단일 영상을 입력한다. 모델별 구성은 Table 1A에 정리한다.

MIMIC-CXR [7]의 공식 Train에서 AP·PA 정면 영상 237,972장(63,169명, 213,365건의 검사)을 사용한다. 추정 단위는 영상이다. 영상마다 원본과 9개 경로의 손상 영상을 짝지으며, 각 모델에 같은 영상과 손상 조건을 적용한다.

## 4.2 Estimation on MIMIC Train

MIMIC Train에서 9개 경로의 원본($k=0$), 중간 단계($k=1,\ldots,19$), 종점($k=20$)에 대해 집중도와 평균 방향, 전체 분산을 구한다. 동일 영상의 원본과 손상을 짝지어 단계별 평균, 공분산과 원본과의 교차공분산을 추정한다. 이 통계량을 모델별로 고정한 뒤 평가 소견에 해당하는 프롬프트 법선에 투영한다. 손상 후 마진의 조건부 분포를 계산할 때는 중간 19단계의 통계량을 각각 사용한다.

## 4.3 Independent Reference Inputs

독립 입력은 $1024\times1024$에서 생성한다. Gaussian은 평균 0.5와 분산 $1/12$의 정규분포를 [0,1]로 제한한다. Uniform은 균등분포, S&P는 Bernoulli(0.5), Grid는 주기 32에 축별 독립 균등 위상, Solid gray는 256개 밝기 중 균등 추출을 사용한다. 각 1,000장과 고정 White·Black 각 1장을 사용한다. 독립 입력 시드는 0이다.

각 손상 경로의 평균 방향을 독립 기준 방향과 비교한다. Downscaling과 Contrast 감소는 Solid gray를, Salt-and-pepper와 Contrast 증가는 S&P를 기준으로 공유한다. 두 쌍에서 실제 종점 사이의 각도와 중간 단계의 궤적을 각각 살핀다.

## 4.4 Evaluation Cohorts and Corruption Protocol

### 4.4.1 MIMIC-CXR Test and NIH ChestX-ray14 Test

MIMIC Train에서 추정한 관계를 MIMIC Test의 새 환자 영상과 NIH Test의 외부 영상에 적용한다. 각 평가 집합의 원본 임베딩과 프롬프트로 세 점수를 모두 계산한 뒤 손상 결과와 대조한다. MIMIC Test는 Train과 같은 AP·PA 기준을 적용하며 두 집합의 환자 중복은 0명이다. MIMIC의 공식 검증 분할은 제외한다. NIH [8]는 공식 Test 목록을 사용하며 영상 ID를 원본 메타데이터의 Patient ID에 연결해 환자 수를 집계했다.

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

분류 평가에는 각 데이터셋의 소견 라벨을 사용한다. MIMIC-CXR은 CheXpert labeler의 값이 1인 경우를 양성으로, 불확실·미기재를 포함한 나머지를 비양성으로 묶는다. NIH는 공식 Finding Labels를 사용한다.

가중 AUROC 저하에 적용한 $1/\tau$는 CheXzero 79.4570, CXR-CLIP-R50 23.4761, CXR-CLIP-SwinT 24.1571이다. 세 값은 각각의 체크포인트에서 구했다. BioViL은 [10]의 $\tau=0.5$를 적용했다. **BioViL-T는 동일한 $\tau=0.5$를 가정했다.** 온도는 세 예측 중 가중 AUROC 저하에만 사용한다.

## 4.6 Evaluation Protocol

### 4.6.1 Pre-Corruption Scores

MIMIC Train에서 고정한 단계별 통계량과 소견별 프롬프트를 공통으로 사용한다. Test 원본 영상에서 필요한 정보는 지표별로 다음과 같다.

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

### 4.6.3 Paired Comparisons of Variance Rankings

관찰 마진 변화 분산 순위를 공통 기준으로 삼는다. 같은 모델·손상에서 조건부 마진 변화 분산의 ρ와 나머지 두 예측의 ρ를 각각 짝지어 비교한다. 상위 세 소견의 구성이 달라진 경우와 같은 세 소견의 순서만 달라진 경우도 구분한다.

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

Table 4A의 Δρ는 조건부 마진 변화 분산의 ρ에서 비교 지표의 ρ를 뺀 45개 차이의 중앙값이다. 반올림 전 차이의 절댓값이 $10^{-12}$ 미만이면 무승부로 처리한다. W/T/L은 승·무·패 조건 수이며, 같은 모델과 경로를 공유하는 45조건을 요약한 기술 통계다. Table 3과 Table 5의 굵은 값은 각 열에서 ρ 또는 일치율이 가장 높은 지표를 가리킨다.

# 5. Results

## 5.1 Embedding Geometry on MIMIC Train

**Figure 2C.** MIMIC Train 원본의 전체 분산은 모델 중앙값 기준 0.8017이었다. 중간 단계 $k=10$에서 원본 대비 전체 분산 변화의 모델 중앙값은 Downscaling에서 −0.0129, Contrast 감소에서 +0.0107이었다. 두 경로의 실제 종점 사이 각도는 0.5036°였다. Salt-and-pepper와 Contrast 증가에서는 같은 단계의 분산 변화가 각각 −0.7049과 −0.0302였고, 종점 사이 각도는 63.2815°였다.

## 5.2 Mean Trajectories Relative to Independent References

**Figure 2A.** 원본의 집중도 중앙값은 0.4453이었다. 독립 기준 입력의 집중도는 Gaussian 0.9986, Uniform 0.9986, Salt-and-pepper 0.9988, Grid 0.9974, Solid gray 0.9779였다. 고정된 단일 입력 White와 Black의 집중도는 각각 1이었다.

**Figure 2B.** 실제 종점과 독립 기준 방향의 각도 중앙값은 Gaussian 0.0816°, Uniform 0.0873°, Salt-and-pepper 0.0859°, Grid 0.1050°였다. Solid gray를 기준으로 한 Downscaling과 Contrast 감소는 각각 8.1641°와 8.1626°였다. 원본의 공간 구조가 남는 Contrast 증가의 종점은 독립 S&P 방향과 63.2581° 떨어져 있었다. 각도는 원래 임베딩 공간에서 계산했다.

## 5.3 Conditional Prediction on MIMIC Test and NIH Test

### 5.3.1 Finding-Specific Predictions from Clean Test Margins

조건부 마진 변화 분산에는 소견별 원본 마진 분산을, 조건부 판정 반전율에는 영상별 원본 마진을, 가중 AUROC 저하에는 서로 다른 모든 영상 쌍의 원본 마진 간격과 가중치를 사용했다. 같은 Train 통계량에 MIMIC Test 13개와 NIH Test 14개 소견의 원본 마진을 각각 적용했다. 모델 5개와 손상 경로 9개에서 MIMIC 585개, NIH 630개의 모델·손상·소견 조합에 대해 세 점수를 계산했다.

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

## 5.4 Corruption-Specific Ranking Changes and Generalization

### 5.4.1 Paired Differences in Variance Rankings

관찰 분산과의 상관은 두 집합 모두 45조건 전체에서 조건부 마진 변화 분산이 가장 높았다. 가중 AUROC 저하와 비교한 조건별 ρ 차이의 중앙값은 MIMIC 0.2967, NIH 0.4791이었다.

### 5.4.2 Changes in the Top Three Findings

조건부 마진 변화 분산과 가중 AUROC 저하의 Top-3 구성이 달라진 조건은 MIMIC 43개, NIH 41개였다. 나머지 2개와 4개 조건에서는 같은 세 소견의 순서만 달라졌다. 구성이 달라진 조건에서 관찰 분산 상위 세 소견과 일치한 수는 두 지표 순으로 MIMIC 122/129와 49/129, NIH 100/123과 50/123이었다.

### 5.4.3 Corruption-Specific Ranking Changes

**Figure 3A–B.** 각 소견에서 9개 손상의 평균 순위를 빼고 관찰 분산의 순위 변화와 조건부 마진 변화 분산의 순위 변화를 비교했다. 고정 순위 대비 MAE가 감소한 모델은 MIMIC 5개, NIH 4개였다. NIH의 BioViL-T에서는 MAE가 1.1129에서 1.5044로 증가했다.

### 5.4.4 Generalization to New Findings

공통 7개 소견에서 관찰 분산과의 ρ는 MIMIC 1.0000, NIH 0.9643이었다. NIH 고유 7개 소견의 ρ는 0.9643, Shift ρ는 0.6516이었다. 고유 소견에서 5개 모델 중 3개의 MAE가 감소했고, 모델별 MAE의 중앙값은 고정 순위 0.5150, 조건부 마진 변화 분산 0.5538이었다.

### Table 4. Paired comparisons and transfer of variance rankings

**A. 마진 변화 분산의 조건별 비교**

| 비교 | MIMIC Δρ | NIH Δρ | MIMIC W/T/L | NIH W/T/L |
|---|---:|---:|---:|---:|
| 조건부 마진 변화 분산 vs 조건부 판정 반전율 | 0.9505 | 0.9670 | 45/0/0 | 45/0/0 |
| 조건부 마진 변화 분산 vs 가중 AUROC 저하 | 0.2967 | 0.4791 | 45/0/0 | 45/0/0 |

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

각 집합의 모든 비교에서 45조건이 유효했다. 조건부 판정 반전율과 실제 반전율의 ρ는 MIMIC 0.9725, NIH 0.9429였다. 같은 지표와 정답→오답 비율의 ρ는 각각 0.0495와 0.1473이었다. 실제 AUROC 저하와의 상관은 두 집합 모두 조건부 마진 변화 분산이 가장 높았다. 가중 AUROC 저하와 실제 저하량의 ρ는 각각 0.2637과 0.0989였다.

# 6. Discussion and Conclusion

## 6.1 Concentration and Mean Trajectories

Downscaling과 Contrast 감소는 종점의 평균 방향이 0.5036° 차이였지만, 중간 단계 $k=10$에서 원본 대비 전체 분산 변화의 부호가 달랐다. Salt-and-pepper와 Contrast 증가는 같은 이진 영상 기준을 공유해도 실제 종점 사이 각도가 63.2815°였다. 두 관찰은 각 손상의 중간 단계에서 원본과 손상 영상의 대응을 유지해 통계량을 추정한 이유를 보여준다.

## 6.2 From Train Statistics to Clean Test Margins

조건부 마진 변화 분산에서 Test 원본 마진 분산의 기여는 $(\beta_k-1)^2$에 비례한다. $\beta_k$가 1에 가까우면 잔차 분산이 주로 남고, 0에 가까우면 Test 원본 분산이 거의 그대로 더해진다. 조건부 판정 반전율은 각 영상의 경계까지 거리와 예상 이동 방향을 함께 반영한다. 실제 반전율에 대한 조건부 마진 변화 분산의 ρ는 MIMIC 0.0220, NIH 0.1868로, 영상별 경계 통과 확률을 평균한 결과와 차이가 컸다.

## 6.3 Overall Rankings and Corruption-Specific Changes

관찰 분산 순위는 서로 다른 손상 경로 사이에서도 높은 상관을 보였다. 각 소견의 평균 순위를 제거한 Shift ρ는 MIMIC 0.8692, NIH 0.6687이었다. 전체 소견에서 고정 순위 대비 MAE 감소 폭은 MIMIC에서 더 컸다. NIH 고유 7개처럼 전체 순위의 ρ가 높아도 모델별 순위 변화 오차의 중앙값이 커지는 경우가 있다.

## 6.4 Transfer across Datasets and Findings

공통 7개 소견은 결정경계 법선과 Train 조건부 관계를 공유한다. 평가 집합의 원본 마진 분포가 달라지면 같은 소견에서도 예측값이 달라진다. NIH 고유 7개에서는 고정한 Train 통계량에 새 법선을 적용했다. 여기서 신규 소견은 손상 통계량을 추정할 때 지정할 필요가 없었던 소견을 뜻한다.

## 6.5 Margin Changes and Classification Robustness

판정 반전에는 정답에서 오답으로, 오답에서 정답으로 이동하는 경우가 모두 포함된다. 전체 반전율과의 높은 상관이 정답→오답 비율에서 얼마나 유지되는지는 Table 5의 첫 두 열에서 확인할 수 있다.

실제 AUROC 저하는 양성·비양성 쌍의 정순위 손실에서 회복을 뺀 값이다. 손상 후 AUROC가 원본보다 높은 조합은 MIMIC에서 585개 중 29개, NIH에서 630개 중 22개였다. 가중 AUROC 저하에서는 같은 원본 마진으로 양성 가중치와 원본 순서를 정한다. 이 때문에 실제 AUROC가 상승한 경우에도 예측 저하량은 0 이상이다. 영상 쌍의 마진 간격을 반영한 뒤에도 실제 판별력 저하와의 순위 상관은 두 집합 모두 낮았다.

## 6.6 Limitations

단계별 조건부 평균에는 선형 관계를, 잔차에는 등분산 정규분포를 가정했다. 영상 쌍의 순서 확률은 조건부 잔차가 서로 독립이라는 가정에 의존한다. 동일 환자의 반복 영상과 소견별 원본 마진 위치에 따른 잔차 분산 차이가 이 근사에 영향을 줄 수 있다. 양성 가중치는 프롬프트와 온도 설정에 의존하며, BioViL-T의 온도는 가정값이다.

두 평가 집합의 기존 분석 이력, 체크포인트별 사전학습 분할, 환자 구성과 라벨 정의 차이를 고려해 결과를 해석한다. 평가 범위는 동일한 전처리와 단계 가중치를 사용한 9종의 합성 손상이다. 보고한 ρ는 소견별 순위 일치도를 측정한다.

## 6.7 Conclusion

MIMIC Train의 손상 통계량과 Test 원본 마진을 결합해 마진 변화 분산과 판정 반전율의 소견별 순위를 예측했다. 두 평가 집합에서 조건부 마진 변화 분산은 실제 분산 상위 세 소견의 94.8148%와 82.2222%를 맞혔다. 판정이 자주 바뀌는 소견을 선별할 때는 조건부 판정 반전율이 가장 높은 상관을 보였다. 가중 AUROC 저하와 실제 저하량의 상관은 MIMIC 0.2637, NIH 0.0989로, 판별력 저하를 판단하려면 라벨에 기반한 별도 검증이 필요하다.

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
- **v4.4**에서는 단계별 Train 통계량에 각 Test 영상의 원본 마진을 결합했다. 조건부 마진 변화 분산, 조건부 판정 반전율, 가중 AUROC 저하로 예측 지표를 한정하고 두 평가 집합의 순위 일치도를 비교했다.

**본 실험 자료.** [Train 통계 추정](../code/utils/5_train_estimation.py)에서 구한 평균·공분산과 원본 Test 임베딩으로 세 예측을 계산했다. [MIMIC 관찰값](../code/main/outputs/mimic_test/observed.csv)과 [NIH 관찰값](../code/main/outputs/nih_test/observed.csv)을 평가 집합·모델·경로·소견으로 대응시키고 [순위 집계](../code/main/experiments/section53_prediction.py)와 [분류 평가](../code/main/experiments/section55_classification.py)의 기준을 적용했다. 세 예측과 표 3–5의 집계는 메모리에서 수행했다.

**파일럿 기록.** NIH Test에서 추정하고 MIMIC Test에서 평가한 기존 표 P1·P2와 상세 비교는 [v4.3의 내부 연구 기록](outline_v4.3.md#submission-plan-and-internal-records)에 수록했다.

# References

1. Radford et al. *Learning Transferable Visual Models From Natural Language Supervision.* ICML, 2021.
2. Liang et al. *Mind the Gap: Understanding the Modality Gap in Multi-modal Contrastive Representation Learning.* NeurIPS, 2022.
3. Chowers et al. *Is the Modality Gap a Bug or a Feature? A Robustness Perspective.* CVPR, 2026.
4. Bao et al. *Mint: A Simple Test-Time Adaptation of Vision-Language Models against Common Corruptions.* NeurIPS, 2025.
5. Hendrycks and Dietterich. *Benchmarking Neural Network Robustness to Common Corruptions and Perturbations.* ICLR, 2019.
6. Garg et al. *Leveraging Unlabeled Data to Predict Out-of-Distribution Performance.* ICLR, 2022.
7. Johnson et al. *MIMIC-CXR, a De-identified Publicly Available Database of Chest Radiographs with Free-text Reports.* Scientific Data, 2019.
8. Wang et al. *ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax Diseases.* CVPR, 2017.
9. Tiu et al. *Expert-level Detection of Pathologies from Unannotated Chest X-ray Images via Self-supervised Learning.* Nature Biomedical Engineering, 2022.
10. Boecking et al. *Making the Most of Text Semantics to Improve Biomedical Vision–Language Processing.* ECCV, 2022.
11. Bannur et al. *Learning to Exploit Temporal Structure for Biomedical Vision-Language Processing.* CVPR, 2023.
12. You et al. *CXR-CLIP: Toward Large Scale Chest X-ray Language-Image Pre-training.* MICCAI, 2023.
13. [On the Robustness of Medical Vision-Language Models: Are they Truly Generalizable?](https://arxiv.org/abs/2505.15425) (2025).
14. Wang et al. [Implicit Semantic Data Augmentation for Deep Networks](https://proceedings.neurips.cc/paper_files/paper/2019/hash/15f99f2165aa8c86c9dface16fefd281-Abstract.html). NeurIPS, 2019.
15. Lu et al. [Prompt Distribution Learning](https://openaccess.thecvf.com/content/CVPR2022/papers/Lu_Prompt_Distribution_Learning_CVPR_2022_paper.pdf). CVPR, 2022.
16. Baumann et al. [Post-hoc Probabilistic Vision-Language Models](https://aaltoml.github.io/BayesVLM/). ICLR, 2026.
17. [Will It Zero-Shot? Predicting Zero-Shot Classification Performance For Arbitrary Queries](https://arxiv.org/abs/2601.17535) (2026).
