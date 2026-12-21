# Predicting Corruption-Induced Margin Variability across Chest X-Ray Datasets via Displacement Covariance

## Abstract

흉부 X선 영상이 같은 손상을 받아도 모델의 판정 마진이 변하는 정도는 소견마다 다르다. 새 영상 집합에서 민감한 소견을 먼저 찾기 위해 손상 전후 임베딩 변위의 공분산을 이용한다. 의료 영상·언어 모델(VLM) 5개에 대해 MIMIC-CXR Train의 원본과 손상 영상을 짝지어 손상별로 평균 방향과 전체 분산의 변화를 추적하고, 모델당 9개의 변위 공분산 행렬을 추정한다. 각 행렬을 고정한 뒤 긍정·부정 프롬프트로 구한 소견별 결정경계 법선에 투영해 마진 변화 분산의 순위를 예측한다. MIMIC-CXR Test와 NIH ChestX-ray14 Test에서 전체 순위와 손상별 순위 변화가 관찰값과 얼마나 일치하는지 평가한다. 원본 마진 분산 및 손상 전체의 평균 공분산과 비교해 손상 유형을 구분한 효과를 살피고, 순위 예측이 판정 반전과 AUROC 저하를 얼마나 설명하는지 분석한다.

<!-- 본 실험 완료 후 내부·외부 분산 ρ, 대응 Δρ, Shift ρ 및 분류 결과를 삽입한다. -->

**Keywords** Chest X-ray · Vision-Language Models · Zero-Shot Classification · Displacement Covariance · Margin Variability

# 1. Introduction

동일한 의료 VLM에서 영상 손상에 대한 취약성은 질환마다 다르다. 또한 특정 질환이 Gaussian noise에서 높은 민감도를 보이더라도 해상도 감소에서의 상대적 순위는 달라질 수 있다.

모델당 영상 $N$장에 손상 9종을 적용하고 중간 19단계를 평가하면 $171N$개의 영상·조건 조합이 생긴다. MIMIC Train은 40,693,212개, MIMIC Test는 581,913개, NIH Test는 4,376,916개다. 원본·종점을 제외하고 캐시 재사용을 반영하기 전의 논리적 규모다. 한 번 구축한 손상 구조로 새 평가 집합의 순위를 먼저 추정하면 직접 측정할 조합을 좁힐 수 있다.

먼저 영상 집합의 평균 방향과 전체 분산이 손상에 따라 어떻게 달라지는지 묻는다. 특히 두 손상 경로가 비슷한 종점에 도달할 때 중간 과정도 유사한지 살핀다. 이어서 같은 변위 분포가 소견마다 다른 마진 분산을 만드는 이유를 설명하고, 한 영상 집합에서 예측한 순위가 다른 집합에서도 유지되는지 평가한다.

**Contributions**

1. MIMIC Train에서 9개 손상 경로의 집중도와 평균 방향을 추적하고, 같은 독립 기준을 공유하는 경로끼리 종점과 중간 과정을 비교한다.
2. 모델별로 추정한 손상 변위 공분산을 고정하고, 소견별 결정경계 법선에 투영해 마진 변화 분산의 순위를 구한다.
3. 두 평가 집합에서 소견별 순위와 손상에 따른 순위 변화의 예측력을 평가하고, 분류 강건성과의 관계를 검증한다.

# 2. Related Work

CLIP은 이미지와 텍스트를 공통 공간에 배치하고 텍스트 표현과의 유사도로 영상을 분류한다 [1]. Liang 등은 모달리티 간 간격의 형성을, Chowers 등은 이 간격의 방향과 모달리티 내부 변동의 직교성이 강건성과 맺는 관계를 분석했다 [2,3]. 여기서는 한 영상의 손상 전후 차이를 각 소견의 판별 방향에 투영한다.

ImageNet-C는 손상 유형과 강도에 따른 분류 성능을 비교한다 [5]. 의료 VLM에서도 촬영 잡음과 인공물에 대한 강건성을 여러 영상 양식에서 평가했다 [13]. Mint는 손상에 따른 클래스 간·내 분산의 감소를 분석하고 이를 테스트 시점 적응에 활용했다 [4]. 손상 후 영상들이 한곳에 모여도 각 영상의 출발점에 따라 이동량은 다르다. 이 차이를 측정하기 위해 동일 영상의 원본과 손상 임베딩을 짝짓는다.

ISDA는 클래스별 특징 공분산으로 의미적 변동을 모델링하고 [14], ProDA는 프롬프트에 따른 분류 가중치의 분포를 학습한다 [15]. BayesVLM은 투영층의 불확실성을 임베딩과 예측으로 전파한다 [16]. 본 연구에서 공분산을 구하는 대상은 동일 영상의 손상 전후 임베딩 차이다. 선형 투영 분산의 이차형식을 이용해, 한 영상 집합에서 얻은 소견별 순위가 다른 집합에서도 유지되는지 검증한다.

ATC는 레이블이 없는 목표 데이터의 신뢰도 분포를 활용해 정확도를 추정한다 [6]. Will It Zero-Shot?은 주어진 질의에 대한 VLM의 분류 성능을 예측한다 [17]. 본 연구는 평가 집합을 손상시키기 전에 모델과 손상 유형을 고정하고, 우선 검증할 소견의 상대 순위를 추정한다. 목표 집합에서 측정한 분류 성능은 사전 점수의 활용 범위를 평가하는 데 쓴다.

# 3. Method

**Figure 1.** MIMIC Train에서 동일 영상의 원본과 손상 임베딩을 짝지어 손상별 변위 공분산을 추정한다. 모델별 행렬 9개를 고정한 뒤 소견별 결정경계 법선에 투영해 사전 순위를 산출한다. 마지막으로 두 평가 집합에서 관찰한 순위와 비교한다.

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

각 경로에서 원본과 종점을 제외한 19개 중간 단계에 같은 가중치를 준다. 모델마다 9개 경로에 대응하는 행렬을 추정한다.

$$
M_a=\frac1{19}\sum_{k=1}^{19}\Sigma_{\Delta,a,k}.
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

결정경계는 $\tilde m_d(u)=0$이다. 원래 마진 $m_d=u^\top w_d/\tau$의 변화 분산은 $\|w_d\|^2\operatorname{Var}(\Delta\tilde m_d)/\tau^2$이다. 이후에는 법선 방향의 기여를 분석하기 위해 정규화한 마진을 쓴다.

## 3.4 Mean Corruption Trajectories and Decision Boundaries

평균 임베딩의 변화는 $d\mu_a=\gamma_a\,dR_a+R_a\,d\gamma_a$이다. 손상 경로 $a$를 고정하고 아래에서 경로 첨자를 생략한다. 원본 방향 $\gamma_0$을 기준으로 먼저 집중도를 바꾸고, 단계 $k$의 집중도에서 방향을 바꾸면 평균 마진 변화는 다음과 같이 분해된다.

$$
\Delta\bar m_{k,d}=(\mu_k-\mu_0)^\top h_d
=\underbrace{(R_k-R_0)\gamma_0^\top h_d}_{\text{Concentration}}
+\underbrace{R_k(\gamma_k-\gamma_0)^\top h_d}_{\text{Direction}}.
$$

인접한 두 방향의 호 길이를 $\ell_k=\arccos(\gamma_k^\top\gamma_{k+1})$, 출발 접선을 $t_k=\operatorname{unit}[(I-\gamma_k\gamma_k^\top)\gamma_{k+1}]$로 둔다. 경계와의 각도는 $\arcsin|t_k^\top h_d|$이다. 전체 20구간에서 길이 0인 구간을 제외하고 다음 보조 지표를 계산한다.

$$
S^{trajectory}_{a,d}=\sqrt{\frac{\sum_k\ell_k(t_k^\top h_d)^2}{\sum_k\ell_k}}.
$$

## 3.5 Zero-Shot Sensitivity Assessment via Displacement Covariance

### 3.5.1 Margin Sensitivity

소견 $d$의 정규화 마진 변화는 $\Delta\tilde m_{i,k,d}^a=(\Delta u_{i,k}^a)^\top h_d$이다. 주 지표는 이 값의 영상 간 분산이며, 보조 지표는 마진 변화의 RMS이다.

$$
\operatorname{Var}_i(\Delta\tilde m_{i,k,d}^a)=h_d^\top\Sigma_{\Delta,a,k}h_d,
\qquad D_{a,k,d}=\sqrt{\mathbb E_i[(\Delta\tilde m_{i,k,d}^a)^2]}.
$$

### 3.5.2 Disease-Specific Projection

$M_a$의 고유값과 단위 고유벡터를 $\lambda_{a,j},q_{a,j}$로 둔다. $\theta_{a,j,d}=\arccos|q_{a,j}^\top h_d|$로 정의하면 고유벡터의 부호 선택과 무관하게 다음 관계가 성립한다.

$$
\boxed{S_{a,d}=h_d^\top M_a h_d=\sum_j\lambda_{a,j}\cos^2\theta_{a,j,d}}.
$$

같은 영상 집합에서는 이 점수가 정규화 마진 변화의 단계별 분산 평균과 정확히 일치한다. 분산이 큰 축과 법선이 나란할수록 해당 축의 기여가 크다.

### 3.5.3 Reference and Corruption-Specific Variance

3.2절의 독립 종점 조건에서 기준 입력이 더하는 소견별 분산은 $0\le h_d^\top\Sigma_c h_d\le1-R_c^2$로 제한된다. 따라서 기준 입력이 한 방향에 집중될수록 종점 변위의 투영 분산은 원본의 투영 분산에 가까워진다.

$\bar M=\frac19\sum_a M_a$로 두면 손상 공통 성분과 유형별 추가 성분을 분리할 수 있다.

$$
S_{a,d}=h_d^\top\bar M h_d+h_d^\top(M_a-\bar M)h_d,\qquad
\frac19\sum_a h_d^\top(M_a-\bar M)h_d=0.
$$

두 번째 항의 부호는 평균 대비 증가와 감소를 나타낸다. 순위 중심화는 이 점수 분해와 별도로 수행한다.

### 3.5.4 Zero-Shot Transfer

MIMIC Train에서 질환 레이블과 독립적으로 구축한 행렬을 고정한다. 평가 집합 $Q$의 법선으로 $S_{a,d}^{M\to Q}=(h_d^Q)^\top M_a^M h_d^Q$를 계산한다. 동일 모델과 손상 프로토콜에서 추가 소견에는 텍스트 인코딩과 행렬 투영만 필요하다.

## 3.6 Prediction Flips and Classification Robustness

$\hat y=\mathbf1[\tilde m\ge0]$로 판정한다. 원본과 판정이 달라진 비율과 정답에서 오답으로 바뀐 비율은 각각 전체 영상 수로 나눈다. 원본과 손상 마진의 Pearson 상관을 $\rho_{a,k,d}$라 하면 중심화된 마진 벡터의 평균 변화각은 다음과 같다.

$$
S^{pair}_{a,d}=\frac1{19\pi}\sum_{k=1}^{19}\arccos(\rho_{a,k,d}).
$$

한쪽 분산이 0이면 해당 각도는 미정의다. 무작위 영상 쌍의 두 점수 차이가 중심 이변량 정규분포를 따르면 변화각을 $\pi$로 나눈 값은 순서 반전 확률이다. 단일 영상의 판정 반전은 임계값 통과로 측정한다.

양성·비양성 쌍의 점수 차이 $z_k$에 대해 $g(z)=\mathbf1[z>0]+\frac12\mathbf1[z=0]$, $A_{a,k,d}=\mathbb E[g(z_k)]$로 둔다. 단계별 AUROC 저하량은 손실에서 회복을 뺀 값이다.

$$
\Delta A_{a,k,d}=\mathbb E[(g(z_0)-g(z_k))_+]-\mathbb E[(g(z_k)-g(z_0))_+].
$$

$$
\Delta A_{a,d}=\frac1{19}\sum_{k=1}^{19}\Delta A_{a,k,d},\qquad
\Delta A^{rel}_{a,d}=100\,\Delta A_{a,d}/A_{0,d}\quad(A_{0,d}>0).
$$

# 4. Experimental Setup

## 4.1 Models and MIMIC-CXR Train

CheXzero [9], BioViL [10], BioViL-T [11], CXR-CLIP-R50과 CXR-CLIP-SwinT [12]를 사용한다. 다섯 모델은 영상과 텍스트 임베딩의 내적으로 소견을 판정하며 인코더, 입력 크기, 임베딩 차원이 다르다. BioViL-T에는 단일 영상을 입력한다. 모델별 구성은 Table 1A에 정리한다.

MIMIC-CXR [7]의 공식 Train에서 AP·PA 정면 영상 237,972장(63,169명, 213,365건의 검사)을 사용한다. 추정 단위는 영상이다. 영상마다 원본과 9개 경로의 손상 영상을 짝지으며, 각 모델에 같은 영상과 손상 조건을 적용한다.

## 4.2 Estimation on MIMIC Train

경로마다 원본($k=0$), 중간 단계($k=1,\ldots,19$), 종점($k=20$)에서 평균 임베딩과 집중도, 전체 분산을 구한다. 평균 방향은 인접한 단계 사이의 각도로 추적한다. 손상별 변위 공분산 $M_a$는 중간 19단계에서 추정하며, $\bar M$은 9개 행렬의 평균이다. 이 단계의 입력은 MIMIC Train의 원본 및 손상 영상 임베딩이다.

## 4.3 Independent Reference Inputs

독립 입력은 $1024\times1024$에서 생성한다. Gaussian은 평균 0.5와 분산 $1/12$의 정규분포를 [0,1]로 제한한다. Uniform은 균등분포, S&P는 Bernoulli(0.5), Grid는 주기 32에 축별 독립 균등 위상, Solid gray는 256개 밝기 중 균등 추출을 사용한다. 각 1,000장과 고정 White·Black 각 1장을 사용한다. 독립 입력 시드는 0이다.

각 손상 경로의 평균 방향을 독립 기준 방향과 비교한다. Downscaling과 Contrast 감소는 Solid gray를, Salt-and-pepper와 Contrast 증가는 S&P를 기준으로 공유한다. 두 쌍에서 실제 종점 사이의 각도와 중간 단계의 궤적을 각각 살핀다.

## 4.4 Evaluation Cohorts and Corruption Protocol

### 4.4.1 MIMIC-CXR Test and NIH ChestX-ray14 Test

MIMIC Train에서 모델별 행렬을 고정한 뒤 MIMIC Test에서 같은 출처의 새 영상에 대한 예측력을, NIH Test에서 외부 데이터셋으로의 전이 가능성을 평가한다. MIMIC Test는 Train과 같은 AP·PA 기준을 적용하며 두 집합의 환자 중복은 0명이다. MIMIC의 공식 검증 분할은 제외한다. NIH [8]는 공식 Test 목록을 사용하며 영상 ID를 원본 메타데이터의 Patient ID에 연결해 환자 수를 집계했다.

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

파일럿에서는 NIH Test 25,596장에서 추정한 12개 지표를 MIMIC Test 3,403장의 13개 소견에서 비교했다. 이 탐색 결과를 바탕으로 공분산 기반 방법과 평가 지표를 선정했다. 본 실험에서는 추정 출처를 MIMIC Train으로 고정하고 두 집합을 평가에 사용한다. 파일럿 수치는 내부 연구 기록에 별도로 둔다.

## 4.5 Findings and Prompt Ensemble

NIH의 Effusion을 Pleural Effusion에 대응시킨다. 공통 집합은 두 데이터셋에서 같은 7개 법선으로 다시 순위를 매긴다. NIH 고유 7개는 행렬 고정 후 적용하는 별도 프롬프트 집합이다. 신규성의 기준은 손상 구조 추정 시점이다.

| 구분 | 소견 | 개수 |
|---|---|---:|
| 공통 | Atelectasis, Cardiomegaly, Consolidation, Edema, Pleural Effusion, Pneumonia, Pneumothorax | 7 |
| MIMIC 전용 | Enlarged Cardiomediastinum, Fracture, Lung Lesion, Lung Opacity, Pleural Other, Support Devices | 6 |
| NIH 전용 | Infiltration, Mass, Nodule, Emphysema, Fibrosis, Pleural Thickening, Hernia | 7 |

소견별 긍정 10개와 부정 10개의 프롬프트를 사용하고 No Finding은 순위에서 제외한다. MIMIC 전체 13개, NIH 전체 14개, 두 데이터셋의 공통 소견 각각 7개, NIH 고유 7개를 별도로 평가한다. 무작위 Top-3 일치율은 각각 23.0769%, 21.4286%, 42.8571%다. 공통 소견에는 동일한 법선을 사용한다.

분류 평가에는 각 데이터셋의 소견 라벨을 사용한다. MIMIC-CXR은 CheXpert labeler의 값이 1인 경우를 양성으로, 불확실·미기재를 포함한 나머지를 비양성으로 묶는다. NIH는 공식 Finding Labels를 사용한다.

## 4.6 Evaluation Protocol

### 4.6.1 Pre-Corruption Scores

각 모델에서 MIMIC Train 통계와 소견별 프롬프트만으로 다음 네 점수를 계산한다. 두 평가 집합의 영상과 라벨은 관찰값을 구할 때 사용한다.

| 방법 | 정의 | 평가 목적 |
|---|---|---|
| Clean Margin | $\sqrt{\mathbb E_i[(u_i^\top h_d)^2]}$ | 원본 마진 크기 |
| Clean Variance | $h_d^\top\Sigma_I h_d$ | 원본 영상 분산 |
| Mean Covariance | $h_d^\top\bar M h_d$ | 공통 손상 구조 |
| **Displacement Variance** | $h_d^\top M_a h_d$ | 손상별 변위 구조 |

### 4.6.2 Observed Margin Sensitivity

MIMIC Test와 NIH Test를 각각 평가 집합 $Q$로 두고 동일 영상의 원본 마진을 손상 후 마진에서 뺀다. 주 평가 대상은 영상 간 마진 변화 분산이며, 보조 대상은 마진 변화 RMS다. 각 단계에서 분산과 RMS를 먼저 계산하고 중간 19단계의 값을 평균한다.

$$
V_{a,d}^Q=\frac1{19}\sum_{k=1}^{19}\operatorname{Var}_{i\sim Q}(\Delta\tilde m_{i,k,d}^a),
\qquad D_{a,d}^Q=\frac1{19}\sum_{k=1}^{19}D_{a,k,d}^Q.
$$

각 점수의 소견별 순위를 두 관찰 순위와 비교한다. 5.3절에서는 평균 경로의 접선과 결정경계 법선의 정렬을 나타내는 Trajectory 점수도 관찰 RMS와 비교한다.

### 4.6.3 Additional Information from Corruption Geometry

모든 방법은 같은 MIMIC Train 영상에서 계산한다. Clean Margin의 제곱은 Clean Variance와 원본 평균 마진의 제곱을 더한 값이다. 두 점수는 평균 성분 포함 여부가 다르다. Mean Covariance와 Displacement Variance는 같은 손상 영상과 단계를 사용한다.

Clean Variance 대비 실제 손상 데이터의 기여를 평가하고, Mean Covariance 대비 손상 종류 구분의 기여를 평가한다.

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
|\Delta R_{a,d}^{pred}-\Delta R_{a,d}^{obs}|
$$

고정 순위 방법은 $\Delta R^{pred}=0$을 적용하고 MAE로 비교한다.

소견 수를 $L$이라 두면 MIMIC과 NIH 전체에서 모델당 각각 117개와 126개의 순위 변화를 비교한다. 고정 순위의 상관은 미정의로 표기한다. MAE는 순위 단위로 보고한다.

### 4.6.6 Transfer across Datasets and Findings

두 집합에 공통인 7개 소견에는 같은 법선을 사용하고 각 집합에서 7개 소견의 순위를 새로 구한다. NIH 고유 7개는 고정한 행렬에 해당 프롬프트의 법선을 투영하고 이들끼리 순위를 매긴다.

### 4.6.7 Classification Robustness

모델과 소견별로 원본 AUROC 및 양성·비양성 영상 수를 한 번씩 집계한다. 4.6.2절에서 얻은 영상별 마진을 그대로 사용해 판정 반전율, 정답→오답 비율, AUROC 저하량과 상대 저하율을 계산한다. 각 손상에서 중간 19단계의 평균으로 분류 강건성을 평가한다.

### 4.6.8 Statistical Analysis

모델과 손상을 고정해 소견별 Spearman 상관을 계산한다. 모델마다 9개 상관의 중앙값을 구하고 5개 모델 중앙값을 대표값으로 보고한다. 전체 45조건의 중앙값은 연구 기록에 남긴다. Overlap@3은 두 상위 집합의 교집합 크기를 3으로 나눈 뒤 유효 조건 간 산술평균한다. Shift ρ와 MAE는 모델별로 계산한 뒤 중앙값으로 집계한다. 유효 조건 및 모델 수를 함께 기록한다.

각 집합의 45조건에서 모델과 손상 경로가 같은 두 방법의 상관을 짝짓는다. 각 짝에서 제안 방법의 ρ와 비교 방법의 ρ의 차이(제안 방법 − 비교 방법)를 계산하고, 유효한 차이의 중앙값을 Table 4A의 Δρ로 보고한다. 두 상관이 모두 정의된 짝만 승·무·패에 포함하며 반올림 전에 비교한다. 개별 양측 p값은 다중비교 보정 없이 탐색적으로 제시한다. 효과 크기, 비율과 p값은 소수점 넷째 자리까지 표기한다. 모델과 경로를 공유하는 45조건의 승수는 기술 통계로 해석한다.

# 5. Results

## 5.1 Embedding Geometry on MIMIC Train

**Figure 2C.** MIMIC Train의 원본과 손상 영상에서 얻은 통계로 9개 경로를 비교한다. 각 경로의 21단계에서 집중도 $R_{a,k}$와 전체 분산 $1-R_{a,k}^2$을 기록한다. 각 모델에서 원본 대비 전체 분산 변화 $R_{a,0}^2-R_{a,k}^2$를 구하고 단계마다 5개 모델의 중앙값을 표시한다. 양수는 원본보다 임베딩이 넓게 퍼진 경우, 음수는 더 집중된 경우를 뜻한다.

각 경로의 인접한 20개 구간에서 평균 방향이 이동한 각도를 구한다. Downscaling과 Contrast 감소, Salt-and-pepper와 Contrast 증가를 각각 짝지어 두 경로의 실제 종점 사이 각도를 구한다. 종점 간 각도는 모델과 경로 쌍마다 한 번씩 기록한다. 두 경로가 비슷한 방향에 도달할 때 중간 단계의 분산 변화도 유사한지 비교한다.

## 5.2 Mean Trajectories Relative to Independent References

**Figure 2A.** MIMIC Train 원본과 독립 기준 입력 7종의 집중도를 5개 모델의 중앙값으로 표시한다. 모델별로 기준 방향 7개 사이의 21개 각도를 기록한다. White와 Black의 집중도 1은 각각 고정된 단일 입력에서 얻은 값이다.

**Figure 2B.** 각 단계에서 MIMIC Train의 평균 방향 $\gamma_a(k)$와 해당 경로의 독립 기준 방향 $b_c$ 사이 각도를 구한다. 각도는 원래 임베딩 공간에서 계산하고 경로별로 5개 모델의 중앙값을 표시한다. 모델별로 원본과 독립 기준 방향 7개에 PCA를 적용하고, 같은 좌표계에 9개 경로의 평균 방향을 투영한다. 시각화에는 두 주성분의 좌표와 누적 설명분산 비율을 사용한다. 같은 기준을 공유하는 두 경로가 어느 단계에서 그 방향에 가까워지는지 비교한다.

## 5.3 Zero-Shot Prediction on MIMIC Test and NIH Test

### 5.3.1 Finding-Specific Predictions from Frozen Train Statistics

MIMIC Test의 13개 소견과 NIH Test의 14개 소견에 해당하는 프롬프트를 고정된 Train 통계에 적용한다. 두 소견 집합에서 각각 Clean Variance와 독립 종점을 가정한 Endpoint Variance $h_d^\top(\Sigma_I+\Sigma_c)h_d$의 순위를 비교한다. 독립 기준 7종을 경로 9개에 대응시키고, 모델과 경로를 조합한 45조건에 대해 평균 순위 상관과 순위가 동일한 조건 수 및 달라진 조건 수를 보고한다.

5.1절에서 비교한 두 경로 쌍에 대해 소견별 투영 분산 $h_d^\top M_a h_d$의 차이를 구한다. 차이는 Downscaling에서 Contrast 감소를, Salt-and-pepper에서 Contrast 증가를 뺀 값으로 기록한다. 3.4절의 식을 이용해 각 단계의 평균 마진 변화에 집중도 변화와 방향 이동이 각각 얼마나 기여하는지 구한다. 이 비교에는 Train 통계, 독립 기준 입력, 소견별 프롬프트를 사용한다.

### 5.3.2 Predicted and Observed Rankings

MIMIC Test와 NIH Test에서 영상별 손상 전후 마진을 직접 측정한다. 각 평가 집합에서 네 방법의 사전 순위를 관찰 분산 순위 및 관찰 RMS 순위와 각각 비교한다. 각 모델에서 손상 경로 36쌍의 관찰 순위 상관을 구하고, 유효한 상관의 중앙값과 유효 쌍의 수를 분산과 RMS 각각에 대해 기록한다.

보조 분석에서는 Trajectory 점수와 관찰 RMS 사이의 소견별 Spearman 상관을 구한다. 두 평가 집합에서 각각 45조건 중 상관이 양수인 조건 수와 유효 조건 수를 보고한다.

### Table 3. Prediction of margin sensitivity across datasets

표의 —는 본 실험 집계 대기 항목이다. 파일럿 결과는 내부 연구 기록에 별도로 제시한다.

**A. Spearman ρ**

| Method | MIMIC Var ρ | NIH Var ρ | MIMIC RMS ρ | NIH RMS ρ |
|---|---:|---:|---:|---:|
| Clean Margin | — | — | — | — |
| Clean Variance | — | — | — | — |
| Mean Covariance | — | — | — | — |
| Displacement Variance | — | — | — | — |

**B. Overlap@3 (%)**

| Method | MIMIC Var (%) | NIH Var (%) | MIMIC RMS (%) | NIH RMS (%) |
|---|---:|---:|---:|---:|
| Clean Margin | — | — | — | — |
| Clean Variance | — | — | — | — |
| Mean Covariance | — | — | — | — |
| Displacement Variance | — | — | — | — |

Table 3A는 전체 순위의 Spearman ρ를, Table 3B는 예측과 관찰의 상위 세 소견이 일치한 비율을 제시한다. 각 집합의 무작위 일치율과 45조건에서 일치한 소견의 총개수 및 유효 조건 수도 함께 보고한다.

## 5.4 Corruption-Specific Information and Generalization

### 5.4.1 Additional Information beyond Clean Variance

Clean Margin과 Clean Variance로 원본 평균 성분의 영향을 살핀다. 같은 모델과 손상에서 두 공분산 방법의 순위 상관을 각각 Clean Variance와 짝지어 비교한다.

### 5.4.2 Shared versus Corruption-Specific Covariance

같은 Train 영상에서 얻은 평균 행렬과 손상별 행렬을 사용해 각 평가 집합에서 순위 상관이 얼마나 달라지는지 계산한다. 상위 세 소견 중 하나 이상이 교체된 조건과 동일한 세 소견의 순서만 바뀐 조건을 구분한다. 전체 조건과 구성이 바뀐 조건에서 두 방법이 관찰 Top-3와 일치한 소견 수를 각각 합산한다.

### 5.4.3 Corruption-Specific Ranking Changes

**Figure 3A–B.** MIMIC Test(A)와 NIH Test(B)에서 각각 소견별 평균 순위를 제거한 뒤 예측과 관찰의 순위 변화를 비교한다. 각 모델의 Shift ρ와 MAE, 고정 순위 대비 MAE가 감소한 모델 수를 함께 기록한다.

### 5.4.4 Generalization to New Findings

두 집합의 공통 7개에서 프롬프트를 고정하고 영상 집합 변화에 따른 차이를 측정한다. 이어서 저장된 행렬에 NIH 고유 7개 법선을 적용하고 이 7개 안에서 다시 순위를 계산한다.

### Table 4. Additional information from corruption-specific covariance

**A. 마진 변화 분산의 조건별 비교**

| 비교 | MIMIC Δρ | NIH Δρ | MIMIC W/T/L | NIH W/T/L |
|---|---:|---:|---:|---:|
| Proposed vs Clean Variance | — | — | — | — |
| Proposed vs Mean Covariance | — | — | — | — |

**B. 순위 변화와 신규 소견 전이**

| 평가 집합 | 분산 ρ | Shift ρ | 유효 모델 수 | 고정 순위 MAE | 제안 방법 MAE |
|---|---:|---:|---:|---:|---:|
| MIMIC 전체 13 | — | — | — | — | — |
| NIH 전체 14 | — | — | — | — | — |
| MIMIC 공통 7 | — | — | — | — | — |
| NIH 공통 7 | — | — | — | — | — |
| NIH 고유 7 | — | — | — | — | — |

## 5.5 Prediction Flips and Classification Performance

MIMIC Test와 NIH Test에서 소견별 Clean AUROC와 양성·비양성 수를 먼저 제시한다. 네 사전 점수와 두 관찰 지표가 판정 반전율, 정답에서 오답으로 바뀐 비율, AUROC 저하량 및 상대 저하율과 각각 어떤 상관을 보이는지 비교한다. Pair와 판정 반전의 관계는 별도로 제시한다. 양성·비양성 영상 쌍의 정순위 손실과 회복은 분류 결과 CSV에 기록한다.

### Table 5. Association with classification robustness

**A. MIMIC Test**

| Method | Flip ρ | Correct→Wrong ρ | ΔAUROC ρ | Relative ΔAUROC ρ |
|---|---:|---:|---:|---:|
| Clean Margin | — | — | — | — |
| Clean Variance | — | — | — | — |
| Mean Covariance | — | — | — | — |
| Displacement Variance | — | — | — | — |
| Observed Variance | — | — | — | — |
| Observed RMS | — | — | — | — |

**B. NIH Test**

| Method | Flip ρ | Correct→Wrong ρ | ΔAUROC ρ | Relative ΔAUROC ρ |
|---|---:|---:|---:|---:|
| Clean Margin | — | — | — | — |
| Clean Variance | — | — | — | — |
| Mean Covariance | — | — | — | — |
| Displacement Variance | — | — | — | — |
| Observed Variance | — | — | — | — |
| Observed RMS | — | — | — | — |

# 6. Discussion and Conclusion

## 6.1 Concentration and Mean Trajectories

MIMIC Train의 전체 분산은 영상 임베딩이 평균 방향 주변에 얼마나 모이는지를 나타낸다. 두 경로의 종점 방향이 비슷하더라도 집중도가 변하는 시점과 평균 방향이 이동하는 과정은 다를 수 있다. Figure 2에서 단계별 분산 변화와 독립 기준까지의 각도를 함께 해석한다.

## 6.2 From Embedding Geometry to Finding Rankings

원본과 독립적인 손상 종점이 한 방향에 집중되면 각 영상의 변위는 거의 일정한 점에서 원본 임베딩을 뺀 값에 가까워진다. 이때 원본 분산은 종점 변위 분산의 자연스러운 기준이다. 중간 단계에서는 원본의 형태와 명암이 남아 있으므로 손상 영상과 원본의 교차공분산이 경로에 따라 달라질 수 있다.

두 질환 법선이 같은 변위 분포에 놓여도 분산이 큰 축과 정렬되는 정도가 다르면 마진 변화 분산이 달라진다. 각 고유방향의 기여는 해당 고유값과 법선에 대한 제곱 투영의 곱이다. 전체 분산이 큰 손상에서도 특정 소견의 법선에 직교하는 방향으로 변동이 집중되면 그 소견의 투영 분산은 작을 수 있다.

## 6.3 Shared and Corruption-Specific Sensitivity

여러 손상에서 공통으로 민감한 소견이 있으면 고정 순위만으로도 전체 상관이 높아질 수 있다. 같은 손상 데이터를 사용한 평균 행렬과 손상별 행렬의 짝지은 차이로 손상 유형 구분의 기여를 평가한다. Shift ρ는 상대적 움직임의 순서를, Shift MAE는 순위 이동 폭의 오차를 보여준다. 두 지표의 방향이 엇갈리는 모델과 Top-3 차이가 작은 조건도 함께 논의한다.

## 6.4 Transfer across Datasets and Findings

공통 7개 소견에서는 언어 표현을 고정한 채 데이터셋 변화의 영향을 본다. NIH 고유 7개는 행렬을 고정한 후 새로운 법선을 적용하는 절차를 검증한다. 이 범위에서 신규성은 공분산 구축 시 소견 지정 여부를 가리키며, 인코더의 사전학습 이력은 별도로 고려한다. 순위가 전이되는 조건에서는 배포 전 실제 손상 평가를 먼저 수행할 소견을 선정할 수 있다.

## 6.5 Margin Changes and Classification Robustness

공통 이동은 영상 사이의 점수 차이를 보존하면서도 임계값 근처의 판정을 바꿀 수 있다. 영상별 변동은 양성·비양성 쌍의 순서를 바꿀 수 있으며, AUROC 저하량은 손실과 회복의 차이에 의해 정해진다. 따라서 분산 순위, 판정 반전율, AUROC 저하를 각각 보고하고 정답→오답의 비율을 함께 해석한다.

## 6.6 Limitations

행렬을 처음 구축할 때는 모델별로 대응 영상과 모든 분석 단계의 인코딩 비용이 든다. 재사용 범위는 인코더, 전처리, 손상 생성 과정과 단계 가중치를 고정한 조건이다. 합성 손상에 관한 결론은 실험한 9개 경로로 한정한다. 두 평가 집합의 파일럿 사용 이력과 체크포인트별 사전학습 분할을 고려하고, 환자 구성과 촬영 방향, 반복 영상 수, 라벨 정의의 차이가 외부 평가에 미칠 영향을 논의한다.

## 6.7 Conclusion

MIMIC Train에서 손상 경로별로 평균 방향과 전체 분산의 변화를 추적하고, 원본과 손상 영상을 짝지어 모델별 변위 공분산 행렬 9개를 추정한다. 고정된 행렬에 소견별 결정경계 법선을 투영해 각 손상에 대한 마진 변화 분산의 순위를 예측한다.

MIMIC Test와 NIH Test에서 전체 순위, 손상별 순위 변화, 상위 세 소견의 일치도를 종합한다. 공통 소견과 NIH 고유 소견에서 순위가 전이되는 범위와 판정 반전·AUROC 저하와의 관계를 바탕으로, 새 영상 집합에서 우선 검증할 소견과 손상을 선정하는 데 이 점수를 어떻게 활용할 수 있는지 정리한다.

# Submission plan and internal records

**제출본 구성안.** LNCS 기준 본문 8쪽을 목표로 제목·초록 0.5쪽, 서론 0.9쪽, 관련 연구 0.5쪽, 방법 2.0쪽, 실험 1.3쪽, 결과 2.1쪽, 논의와 결론 0.7쪽으로 배분한다. 참고문헌은 최대 2쪽을 잠정 기준으로 두고 MICCAI 2027 최종 지침을 확인한다. 표는 8pt 이상 텍스트로 작성하고, 코드와 데이터 사용 정보를 익명 심사 요건에 맞춘다. 데이터 이용 조건과 소속기관의 윤리 심의 정보를 제출 전에 확인한다.

| 그림 | 구성 |
|---|---|
| Figure 1 | Train 행렬 추정, 변위 공분산의 고유방향 및 신규 소견 적용 |
| Figure 2 | 독립 입력 집중도, 실제 경로와 기준 방향의 각도, 단계별 원본 대비 분산 변화 |
| Figure 3 | MIMIC Test(A)와 NIH Test(B)의 손상별 예측 순위 변화와 관찰 순위 변화 |

**내부 연구 기록.** 아래 파일럿과 상세 비교는 제출 본문 분량에서 분리한다. 기존 S1–S10의 설계 및 체크포인트는 [v4.2](outline_v4.2.md)에 보존한다. v4.3의 분석 진입점은 `code/main/experiments/analysis.py`이고, 기존 캐시 생성 코드와 독립적으로 실행한다.

### Pilot Table P1. NIH Test → MIMIC-CXR Test

**파일럿 전용.** NIH Test 25,596장의 대응 임베딩을 MIMIC 13개 법선에 먼저 투영하고 MIMIC Test 3,403장에서 평가했다. 모델 5개와 경로 9개의 45조건, 총 585개 소견별 결과다. 투영 후 분산 계산은 동일 법선에 대한 행렬 이차형식과 같다. 본 실험에서는 전체 행렬 저장과 고정 이후의 신규 소견 적용을 별도로 검증한다.

자료는 [경로별 점수](../tmp/archives/main_v4/outputs/pilot/source/path_covariance_scores.csv), [원본·종점 분산](../tmp/archives/main_v4/outputs/pilot/source/covariance_scores.csv), [기존 순위](../tmp/archives/main_v4/outputs/pilot/source/mimic_test/rankings.csv), [관찰 결과](../tmp/archives/main_v4/outputs/pilot/source/mimic_test/observed.csv)를 모델·경로·소견으로 결합했다. 아래 상관은 4.6.8절 집계 규칙을 따른다.

| 방법 | 분산 ρ | RMS ρ | 반전 ρ | 정답→오답 ρ | AUROC 저하 ρ | 상대 저하 ρ |
|---|---:|---:|---:|---:|---:|---:|
| Clean Margin | 0.7637 | 0.3791 | -0.3242 | 0.1264 | 0.4451 | 0.3132 |
| Image Component | 0.6813 | 0.3022 | -0.2582 | 0.2418 | 0.4560 | 0.2857 |
| Reference Projection | 0.0385 | 0.2363 | -0.1648 | 0.0055 | 0.0110 | 0.0000 |
| Direct Displacement | 0.5769 | 0.5000 | 0.1099 | 0.0220 | 0.2802 | 0.1099 |
| Global Plane | 0.0055 | 0.2143 | -0.0604 | -0.1099 | -0.2582 | -0.2967 |
| Local Plane | 0.6209 | 0.4615 | 0.1264 | 0.0440 | 0.3297 | 0.1209 |
| Clean Variance | 0.7253 | 0.3901 | -0.2582 | 0.2418 | 0.4560 | 0.2198 |
| Endpoint Variance | 0.7253 | 0.3901 | -0.1484 | 0.2418 | 0.4560 | 0.2198 |
| Mean Covariance | 0.7912 | 0.4176 | -0.0220 | 0.1758 | 0.4231 | 0.2473 |
| Trajectory | 0.0769 | 0.4011 | 0.2088 | 0.0385 | 0.0385 | 0.0220 |
| Pair | -0.3462 | -0.0714 | 0.2967 | -0.1758 | -0.1484 | 0.0000 |
| Displacement Variance | 0.8297 | 0.5385 | -0.0110 | 0.0330 | 0.4176 | 0.3681 |

### Pilot Table P2. NIH Test → MIMIC-CXR Test

| 모델 | Shift ρ | 고정 순위 MAE | 제안 방법 MAE |
|---|---:|---:|---:|
| CheXzero | 0.6834 | 0.4957 | 0.4805 |
| BioViL | 0.5633 | 1.3371 | 1.0180 |
| BioViL-T | 0.5464 | 1.6961 | 1.4264 |
| R50 | 0.2621 | 0.7958 | 1.0085 |
| SwinT | 0.5767 | 1.2422 | 1.1814 |
| 중앙값 | 0.5633 | 1.2422 | 1.0180 |

### Pilot details. NIH Test → MIMIC-CXR Test

| 방법 | 분산 Top-3 (%) | RMS Top-3 (%) | 분산 Shift ρ | 유효 모델 | 분산 Shift MAE |
|---|---:|---:|---:|---:|---:|
| Clean Margin | 50.3704 | 36.2963 | — | 0/5 | 1.2422 |
| Image Component | 45.9259 | 30.3704 | — | 0/5 | 1.2422 |
| Reference Projection | 23.7037 | 26.6667 | -0.0607 | 5/5 | 2.7464 |
| Direct Displacement | 45.9259 | 41.4815 | -0.0013 | 5/5 | 2.0190 |
| Global Plane | 33.3333 | 36.2963 | -0.0437 | 5/5 | 2.2792 |
| Local Plane | 48.8889 | 42.9630 | 0.0069 | 5/5 | 1.9639 |
| Clean Variance | 55.5556 | 39.2593 | — | 0/5 | 1.2422 |
| Endpoint Variance | 56.2963 | 40.7407 | 0.0479 | 1/5 | 1.2422 |
| Mean Covariance | 63.7037 | 45.9259 | — | 0/5 | 1.2422 |
| Trajectory | 28.1481 | 48.1481 | 0.1774 | 5/5 | 2.6534 |
| Pair | 15.5556 | 22.2222 | 0.3481 | 5/5 | 1.9563 |
| Displacement Variance | 62.9630 | 45.9259 | 0.5633 | 5/5 | 1.0180 |

**S6.** Endpoint Variance는 $ h_d^\top(\Sigma_I+\Sigma_c) h_d$다. Clean Variance와의 평균 순위 상관은 0.9963이며 43/45조건의 순위가 동일했다. Endpoint Variance의 Shift ρ 0.0479는 BioViL 한 모델(1/5)에서만 정의됐다. Displacement Variance는 5/5개 모델에서 정의됐고 중앙값은 0.5633이었다. 고정 순위 대비 MAE는 4개 모델에서 감소했고 R50에서는 0.7958에서 1.0085로 증가했다.

**S7.** Displacement Variance의 분산 순위 상관은 Direct 및 Local과 비교해 각각 44승 0무 1패였다. RMS에서는 각각 23승 0무 22패와 22승 0무 23패였다. 주 평가 대상에 따른 차이를 함께 해석한다.

**S8.** 제안 방법의 분산 순위 상관은 Clean Variance 대비 39승 1무 5패, Mean Covariance 대비 34승 4무 7패였다. Mean Covariance 대비 RMS는 31승 3무 11패, AUROC 상대 저하는 29승 3무 13패였다. 분산 Top-3의 총 일치 수는 Mean Covariance 86/135, Displacement Variance 85/135로 한 건 차이였다. 45조건 중 15조건은 구성과 순서가 같았고 17조건은 순서만 달라졌다. 구성이 달라진 13조건에서 두 방법의 일치 수는 각각 23/39와 22/39였다. 전체 순위의 개선과 상위 세 소견의 일치도를 구분한다.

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
