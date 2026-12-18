# Corruption Geometry and Decision Boundaries: Predicting Zero-Shot Margin Sensitivity in Chest X-Ray Vision-Language Models

## Abstract

흉부 X선 Vision-Language Model에서 동일한 영상 손상은 질환에 따라 서로 다른 마진 변화를 일으킨다. 이러한 차이를 설명하고 실제 손상 평가에 앞서 질환별 민감도를 추정하기 위해 영상 손상이 임베딩 공간에서 형성하는 이동 방향에 주목한다.

먼저 원본 영상과 독립적으로 생성한 극한 입력을 이용하여 손상 유형별 임베딩의 집중도와 평균 방향을 추정한다. 이를 원본 영상 분포 및 개별 영상과 결합하여 Global Plane과 Local Plane을 정의한다. 이후 긍정·부정 Prompt Ensemble이 형성하는 질환별 결정경계와 손상 평면의 기하학적 관계를 분석하고, 실제 손상 경로의 비선형성을 평면 내부 및 외부 이동으로 분해한다.

MIMIC-CXR Train에서 의료 VLM 5개와 손상 경로 9개를 대상으로 손상 기하 구조를 분석한다. 원본 영상과 독립적인 손상 기준 방향을 이용하여 질환별 마진 민감도를 사전에 추정하고, 고정된 사전 점수를 MIMIC-CXR Test와 NIH ChestX-ray14 Test에서 검증한다.

사전 민감도와 실제 마진 변화의 순위 일치도, 단순한 기하학적 지표 대비 추가 정보, 원본 표본 수에 따른 안정성을 평가한다. 또한 사전에 추정한 마진 민감도가 실제 판정 반전과 분류 성능 저하에 갖는 관계를 분석한다.

**Keywords** Medical Vision-Language Models · Corruption Robustness · Zero-Shot Classification · Embedding Geometry · Decision Boundaries · Margin Sensitivity

---

# 1. Introduction

흉부 X선 영상에 Gaussian noise를 적용한다고 하자. 손상 강도가 증가하면서 폐렴의 판정 마진은 크게 변하는 반면 심비대의 판정 마진은 상대적으로 유지될 수 있다. 이번에는 동일한 영상의 해상도를 낮춰 보자. Gaussian noise에 민감했던 질환이 해상도 감소에서도 동일한 민감도를 보일까?

의료 VLM의 Zero-shot 분류에서는 하나의 영상 임베딩을 여러 질환의 텍스트 표현과 비교한다. 따라서 동일한 영상 손상이 발생하면 모든 질환은 하나의 임베딩 이동을 공유한다. 이때 각 질환의 긍정·부정 프롬프트는 서로 다른 결정경계를 형성한다.

질환을 고정하면 결정경계는 유지되며 손상 유형에 따라 영상 임베딩의 이동 방향과 크기가 달라진다.

이 두 관계를 함께 고려하면 영상 손상에 대한 질환별 민감도를 기하학적으로 설명할 수 있다.

대조학습으로 형성된 이미지와 텍스트 임베딩 사이의 Modality Gap은 두 모달리티의 전역적인 상대적 배치를 나타낸다. 기존 연구에서는 이러한 배치가 임베딩 교란에 대한 강건성과 어떤 관계를 갖는지 분석하였다. 또한 실제 영상 손상이 증가하면서 임베딩 분산이 감소하고 분류 성능이 저하되는 현상이 보고되었다.

여기서 한 가지 질문이 남는다.

**영상 손상에 의해 임베딩이 집중되는 방향은 손상 유형에 따라 어떻게 달라지는가?**

Gaussian과 Uniform은 서로 다른 픽셀 분포를 가지며, Salt-and-pepper는 무작위 이진 패턴을 형성한다. Grid는 주기적인 공간 구조를 가지고, 단색 영상은 모든 픽셀이 동일한 값을 공유한다.

이러한 입력 특성이 인코더를 통과한 이후에도 서로 다른 임베딩 방향을 형성한다면 손상 유형별로 예상 이동 방향을 정의할 수 있다.

예상 이동 방향을 독립적으로 추정할 수 있다면 실제 손상 영상을 생성하기 전에 해당 방향과 질환별 결정경계의 관계를 계산할 수 있다.

나아가 사전학습 데이터 출처의 원본 영상에서 추정한 기하학적 관계가 새로운 영상과 외부 데이터셋에서도 유지된다면, 모델 배포에 앞서 우선 검증할 질환과 손상 조합을 선정할 수 있다.

본 연구에서는 다음 세 가지 질문을 순서대로 다룬다.

### RQ1. Corruption-specific embedding directions

원본 영상과 독립적으로 생성한 손상 입력은 의료 VLM에서 유형별로 특정 임베딩 방향에 집중되는가?

### RQ2. Corruption geometry and decision boundaries

손상별 임베딩 이동 평면과 질환별 결정경계의 기하학적 관계는 실제 손상에 따른 마진 변화를 어떻게 설명하는가?

### RQ3. Pre-corruption sensitivity assessment

원본 영상과 독립적인 손상 기준 방향에서 추정한 질환별 마진 민감도가 새로운 영상과 외부 데이터셋의 실제 마진 변화, 판정 반전 및 분류 성능 저하를 얼마나 잘 예측하는가?

이를 위해 MIMIC Train에서 계산한 점수를 고정한 뒤 내부·외부 검증에서 우선 점검할 소견을 얼마나 잘 선별하는지 평가한다. 추정에 필요한 원본 영상 수를 바꾸어 이 선별 결과의 안정성도 확인한다.

## Contributions

1. **Corruption-specific embedding directions.** 독립적인 손상 입력이 형성하는 임베딩의 집중도와 방향 분리를 5개 의료 VLM에서 분석하고, 실제 손상 경로와 예상 수렴점의 관계를 규명한다.
2. **Geometric relationship between corruptions and decision boundaries.** 손상별 Global Plane과 Local Plane을 정의하고, 질환 법선의 직교각과 실제 이동의 평면 이탈을 이용하여 질환별 마진 변화를 설명한다.
3. **Pre-corruption sensitivity assessment.** 사전학습 데이터 출처의 원본 영상과 손상 기준 방향을 이용하여 질환별 민감도를 사전에 추정한다. 독립 표본 및 외부 데이터셋에서 예측의 신뢰성과 단순 기하학적 지표 대비 추가 정보를 평가하고, 실제 판정 반전 및 분류 성능 저하와의 관계를 검증한다.

---

# 2. Related Work

## 2.1 Modality Gap and Robustness

CLIP 계열 모델의 대조학습은 이미지와 텍스트를 공통 임베딩 공간에 정렬한다. 이 과정에서 두 모달리티의 임베딩 분포 사이에 일정한 간격이 형성되는 현상이 관찰된다.

Liang et al.은 이러한 Modality Gap의 형성 과정을 분석하였다. Chowers et al.은 Modality Gap의 방향과 모달리티 내부 변동 사이의 직교성이 임베딩 교란에 대한 강건성과 갖는 관계를 연구하였다.

Sato et al.은 Modality Gap을 감소시키는 과정에서 예측 결과가 특정 텍스트 프로토타입으로 집중되는 Prediction-Level Hubness를 분석하였다.

본 연구는 이러한 전역적인 모달리티 배치에서 출발하여 개별 영상 손상이 형성하는 이동 방향과 질환별 결정경계의 관계를 분석한다.

전역적인 모달리티 배치가 같아도 질환마다 긍정·부정 프롬프트의 차이가 다르다. 이 차이가 마진 변화에 미치는 영향을 분석하려면 먼저 영상 손상이 만드는 변위를 파악해야 한다.

## 2.2 Corruption-Induced Embedding Changes

ImageNet-C를 비롯한 영상 손상 벤치마크는 다양한 손상 조건에서 모델의 분류 성능 변화를 평가한다. 의료 영상에서도 영상 품질과 분포 변화에 따른 모델의 강건성이 중요한 평가 대상이다.

Mint는 영상 손상이 증가함에 따라 클래스 간 분산과 클래스 내부 분산이 감소하는 현상을 분석하고 이를 활용한 Test-Time Adaptation 방법을 제안하였다.

임베딩 분산의 감소는 손상된 영상들이 특정 영역에 집중되는 현상과 연결된다. 본 연구에서는 집중되는 방향이 손상 유형에 따라 어떻게 달라지는지 분석하고, 독립적인 극한 입력을 이용하여 해당 방향을 추정한다.

손상 입력들이 좁은 영역에 모이는 정도와 그 영역이 질환별 결정경계의 어느 쪽에 놓이는지는 서로 다른 정보를 제공한다. 두 정보를 연결하기 위해 손상 기준 방향과 질환 법선의 관계를 살펴본다.

## 2.3 Decision Boundary Geometry

Zero-shot 분류에서 텍스트 프롬프트는 임베딩 공간 내 분류 방향을 결정한다.

Out-of-Distribution Detection with Relative Angles는 임베딩과 결정경계의 상대적인 각도를 이용하여 분포 외 입력을 탐지한다.

본 연구는 긍정·부정 Prompt Ensemble의 차벡터로 질환별 결정경계를 정의하고, 해당 법선을 손상별 예상 이동 평면에 투영하여 마진 민감도를 분석한다.

실제 변위를 측정하면 마진 변화를 계산할 수 있다. 평가 비용을 줄이려면 손상 영상을 인코딩하기 전에 얻을 수 있는 정보가 질환별 민감도 순위를 얼마나 설명하는지 확인해야 한다.

## 2.4 Performance Assessment under Distribution Shifts

분포 변화에 따른 분류 성능 추정 연구에서는 모델 출력의 신뢰도와 예측 분포를 활용하여 새로운 데이터에서의 성능 저하를 평가한다.

본 연구에서는 평가 대상 영상에 실제 손상을 적용하기 전에 원본 영상 분포와 독립적인 손상 기준 방향에서 질환별 상대적 민감도를 추정한다.

---

본 연구의 평가 단위는 모델과 손상 경로가 주어졌을 때의 소견별 상대 순위다. 이 순위를 이용해 실제 손상 실험에서 먼저 검증할 소견을 선정한다.

# 3. Method

**Figure 1. Overview of corruption geometry and pre-corruption sensitivity assessment**

| Panel | 내용 |
|---|---|
| (a) | 단위 초구에서 원본 평균 방향, 개별 영상 및 손상 기준 방향 |
| (b) | Global Plane과 Local Plane의 구성 및 공통 축 |
| (c) | 질환별 결정경계 법선의 투영과 직교각 |
| (d) | 실제 비선형 손상 경로와 내부·외부 변위 분해 |
| (e) | MIMIC Train에서의 사전 점수 추정과 내부·외부 검증 |

## 3.1 From Modality Gap to Zero-Shot Decision Boundaries

같은 영상의 임베딩이 한 번 이동하면 모든 질환에 동일한 변위가 주어진다. 그런데 질환마다 마진 변화가 다른 이유는 무엇인가? 먼저 대조학습으로 형성된 영상과 텍스트의 전역적 배치를 살펴본 뒤, 각 질환의 판정을 결정하는 프롬프트 쌍으로 분석 범위를 좁힌다.

### 3.1.1 Contrastive Learning and Modality Gap

의료 VLM은 영상과 판독문 사이의 대조학습을 통해 대응하는 영상과 텍스트의 유사도를 높인다.

영상 인코더와 텍스트 인코더의 단위 임베딩을 다음과 같이 정의한다.

$$
u_i=\frac{f_I(X_i)}{\|f_I(X_i)\|},\qquad
t_j=\frac{f_T(T_j)}{\|f_T(T_j)\|}
$$

$$
u_i,t_j\in\mathbb S^{p-1}
$$

영상에서 텍스트로의 InfoNCE 손실은 다음과 같다.

$$
\mathcal L_{I\rightarrow T}
=-\frac1B\sum_i
\log\frac{\exp(u_i^\top t_i/\tau)}
{\sum_j\exp(u_i^\top t_j/\tau)}
$$

두 모달리티의 평균 임베딩을 이용하여 전역적인 Modality Gap을 표현할 수 있다.

$$
\mu_I=\mathbb E[u],\qquad\mu_T=\mathbb E[t]
$$

$$
g=\mu_I-\mu_T
$$

$$
G=\|g\|
$$

이 값은 영상과 텍스트 분포의 전역적인 상대적 배치를 나타낸다.

동일한 모델과 프롬프트 집합에서 각 질환은 이러한 배치를 공유한다. 질환별 마진 변화의 차이를 설명하기 위해서는 각 질환에 해당하는 텍스트 방향을 구체적으로 정의해야 한다.

### 3.1.2 Prompt Ensemble and Decision Boundaries

동일한 영상에 대한 질환별 판정은 긍정 프롬프트와 부정 프롬프트의 상대적인 유사도에 의해 결정된다.

질환 $d$의 긍정·부정 텍스트 평균을 다음과 같이 정의한다.

$$
\bar t_d^+=\frac1K\sum_{j=1}^{K}t_{d,j}^+
$$

$$
\bar t_d^-=\frac1K\sum_{j=1}^{K}t_{d,j}^-
$$

두 평균의 차벡터는 질환별 결정경계의 법선을 형성한다.

$$
\boxed{w_d=\bar t_d^+-\bar t_d^-}
$$

질환별 마진과 결정경계는 각각 다음과 같다.

$$
m_d(u)=u^\top w_d
$$

$$
\mathcal H_d=\{u:u^\top w_d=0\}
$$

질환별 차벡터의 크기를 제거하여 결정경계의 방향을 비교한다.

$$
\hat w_d=\frac{w_d}{\|w_d\|}
$$

$$
\boxed{\tilde m_d(u)=u^\top\hat w_d}
$$

정규화 마진은 임베딩에서 결정경계까지의 부호 있는 유클리드 거리다.

영상이 $u$에서 $u'$로 이동하면 정규화 마진의 변화는

$$
\boxed{\Delta\tilde m_d=(u'-u)^\top\hat w_d}
$$

가 된다.

따라서 동일한 임베딩 이동에서도 질환 법선과의 상대적인 방향에 따라 마진 변화량이 달라진다.

변위가 결정경계와 평행하면 해당 질환의 마진은 유지된다. 같은 길이의 변위라도 법선 방향에 가까울수록 마진 변화의 절댓값은 커진다. 질환 법선은 프롬프트에서 미리 구할 수 있다. 남은 과제는 실제 손상 영상을 만들기 전에 임베딩이 향할 영역을 추정하는 것이다.

## 3.2 Corruption-Specific Reference Directions

### 3.2.1 Independent Reference Inputs

실제 손상에 따른 임베딩 이동을 사전에 평가하려면 손상 유형별로 예상 이동 방향을 추정해야 한다.

이를 위해 원본 영상과 독립적으로 생성할 수 있는 극한 입력을 사용한다.

예를 들어 원본 $X$와 독립적으로 생성한 Gaussian 입력 $G$를 혼합하면

$$
X_\lambda=(1-\lambda)X+\lambda G,\qquad \lim_{\lambda\to1}X_\lambda=G.
$$

최종 입력의 분포는 원본 영상과 무관하다. 따라서 별도로 생성한 Gaussian 영상들을 인코딩해 종점의 분포를 추정할 수 있다. 이때 평균 방향은 분포의 중심을, 평균 벡터의 길이는 개별 표현이 그 방향에 모이는 정도를 나타낸다.

손상 기준 유형 $c$의 독립 입력을 $Z_{j,c}$라고 할 때

$$
z_{j,c}=\frac{f_I(Z_{j,c})}{\|f_I(Z_{j,c})\|}
$$

이다.

각 기준 입력의 평균 임베딩과 단위 방향을 다음과 같이 정의한다.

$$
\mu_c=\frac1{N_c}\sum_jz_{j,c}
$$

$$
\boxed{b_c=\frac{\mu_c}{\|\mu_c\|}}
$$

$b_c$는 해당 모델이 독립적인 손상 입력에 대해 형성하는 평균 방향이다.

### 3.2.2 Concentration and Directional Separation

독립 입력의 평균 방향이 안정적인 기준점으로 사용되려면 서로 다른 표본들이 얼마나 집중되는지 확인해야 한다.

$$
R_c=\|\mu_c\|
$$

단위 임베딩에서는 다음 관계가 성립한다.

$$
\frac1{N_c}\sum_j\|z_{j,c}-\mu_c\|^2=1-R_c^2
$$

평균 벡터의 길이가 1에 가까울수록 임베딩 분산이 작아진다.

개별 표본과 평균 방향 사이의 각도는

$$
\theta_{j,c}=\arccos(z_{j,c}^\top b_c)
$$

이다.

손상 기준 방향 사이의 분리는 다음과 같이 측정한다.

$$
\boxed{\theta_{c,c'}=\arccos(b_c^\top b_{c'})}
$$

집중도는 동일한 손상 분포 내부의 변동을 나타내고, 방향각은 서로 다른 손상 분포의 상대적인 위치를 나타낸다.

### 3.2.3 Expected Convergence Directions

실제 손상 경로 $a$의 극한 입력이 갖는 픽셀 분포 및 공간 구조를 바탕으로 예상 수렴 방향 $b_{c(a)}$를 지정한다.

실제 손상 단계별 평균 임베딩은

$$
\mu_{a,k}=\frac1N\sum_i u_{i,k}^{a}
$$

이다.

단계별 평균 방향과 예상 수렴점 사이의 각도를 계산한다.

$$
\theta_{a,k}=\arccos\left(\frac{\mu_{a,k}^\top b_{c(a)}}{\|\mu_{a,k}\|}\right)
$$

최종 단계에서는

$$
\boxed{\theta_a^{\mathrm{end}}=\theta_{a,T}}
$$

를 이용하여 독립적으로 추정한 기준 방향과 실제 종점의 일치도를 측정한다.

Gaussian, Uniform, Salt-and-pepper, Grid, 밝기 증가·감소의 극한 입력은 대응하는 독립 기준 입력과 생성 분포가 같다. Downscaling과 Contrast 감소의 종점에는 영상별 밝기가 남고, Contrast 증가의 종점에는 원본의 공간 구조가 남는다. 이 세 경로에는 각각의 극한 입력을 근사하는 기준을 사용하고 실제 종점과의 각도로 근사의 정도를 평가한다. 같은 기준 방향을 공유하더라도 각 영상의 출발 위치는 다르다.

## 3.3 Global and Local Corruption Planes

### 3.3.1 Global Plane

동일한 손상에서 여러 영상은 공통적인 이동 방향을 가질 수 있다.

MIMIC Train의 원본 영상 평균 방향을

$$
\mu_M=\frac1{N_M}\sum_i u_i^M
$$

$$
r_M=\frac{\mu_M}{\|\mu_M\|}
$$

로 정의한다.

원본 평균 방향과 손상 기준 방향이 형성하는 평면을 Global Plane으로 정의한다.

$$
\boxed{P_c^G=\operatorname{span}(r_M,b_c)}
$$

두 방향이 선형 독립일 때 Global Plane은 원점을 지나는 2차원 부분공간이다.

단위 초구와의 교집합은 대원을 형성한다.

$$
\mathcal C_c^G=P_c^G\cap\mathbb S^{p-1}
$$

원본 평균 방향과 예상 수렴점을 연결하는 최단 측지선은 해당 대원에 포함된다.

Global Plane은 모델과 손상 기준에 따라 결정되는 공통적인 이동 구조를 나타낸다.

공통 평면은 원본 분포의 중심 방향을 대표한다. 개별 영상이 이 평면에서 벗어나 있으면 그 영상에서 기준점으로 향하는 변위도 평면 밖의 성분을 갖는다. 원본 평균과 기준점을 잇는 축을 유지하면서 개별 출발점을 포함하도록 평면을 구성한다.

### 3.3.2 Local Plane

개별 원본 영상은 평균 방향과 서로 다른 위치에 존재한다. 개별 영상에서 동일한 예상 수렴점으로 이동하는 경우에도 영상별 변위는 달라진다.

원본 영상, 원본 평균, 손상 기준 방향을 함께 포함하는 표본별 평면을 구성한다.

$$
\boxed{P_{i,c}^{L}=\operatorname{span}(u_i^M-\mu_M,b_c-\mu_M)}
$$

실제 세 점을 지나는 아핀 평면은

$$
\mathcal A_{i,c}^{L}=\mu_M+P_{i,c}^{L}
$$

이다.

Global Plane과 Local Plane은 다음 방향을 공유한다.

$$
b_c-\mu_M
$$

개별 원본 영상에서 예상 수렴점까지의 현도 Local Plane의 방향 공간에 포함된다.

$$
b_c-u_i^M\in P_{i,c}^{L}
$$

아핀 평면과 단위 초구의 교집합은 일반적으로 소원을 형성한다.

$$
\mathcal C_{i,c}^{L}=\mathcal A_{i,c}^{L}\cap\mathbb S^{p-1}
$$

Local Plane은 개별 영상의 위치를 반영하면서 원본 분포와 독립적인 손상 기준 방향을 연결한다.

두 점 $u_i^M,b_c$는 아핀 평면 $\mathcal A_{i,c}^{L}$에 놓이고 두 점의 차이는 방향 부분공간 $P_{i,c}^{L}$에 속한다. 질환 법선은 이 방향 부분공간에 투영한다. 초구 위에서 실제 경로가 이 소원을 얼마나 따르는지는 단계별 변위로 평가한다.

### 3.3.3 Nonlinear Corruption Trajectories

손상 강도에 따른 임베딩 이동은 영상 인코더의 비선형 변환에 의해 결정된다.

단계별 실제 변위를 다음과 같이 정의한다.

$$
\Delta u_{i,k}^{a}=u_{i,k}^{a}-u_i
$$

이 변위는 단위 초구 위 두 임베딩을 잇는 현이다.

실제 변위를 사전에 정의한 평면 내부와 외부 성분으로 분해한다.

$$
\Delta u_\parallel=\Pi_P\Delta u
$$

$$
\Delta u_\perp=(I-\Pi_P)\Delta u
$$

$$
\boxed{\Delta u=\Delta u_\parallel+\Delta u_\perp}
$$

평면 내부 이동 에너지 비율은 단계별로 다음과 같이 계산한다.

$$
E_{a,k}^{P}=\frac{\sum_i\|\Delta u_{i,k,\parallel}^{a}\|^2}{\sum_i\|\Delta u_{i,k}^{a}\|^2}
$$

예상 종점까지의 방향과 실제 중간 이동 경로의 일치 정도를 구분하여 평가한다.

## 3.4 Orthogonality and Margin Sensitivity

### 3.4.1 Disease-Specific Orthogonality

손상 평면 내부의 이동은 질환별 결정경계에 어떤 영향을 미치는가?

질환 법선을 손상 평면에 투영하여 단위 변위에 대한 최대 마진 민감도를 측정한다.

$$
\phi_{c,d}^{G}=\arccos\|\Pi_{P_c^G}\hat w_d\|
$$

$$
\boxed{\phi_{i,c,d}^{L}=\arccos\|\Pi_{P_{i,c}^{L}}\hat w_d\|}
$$

평면 내부 이동에 의한 마진 변화는

$$
|\Delta\tilde m_\parallel|\leq\|\Delta u_\parallel\|\cos\phi
$$

를 만족한다.

평면 내부의 모든 단위 변위에 대해

$$
\boxed{\max_{\substack{v\in P\\\|v\|=1}}|v^\top\hat w_d|=\cos\phi}
$$

가 성립한다.

따라서 $\cos\phi$는 평면 내부 단위 변위당 가능한 최대 정규화 마진 변화량이다.

| 직교각 | 법선과 손상 평면의 관계 | 최대 민감도 |
|---|---|---|
| $0^\circ$ | 법선이 평면 내부에 위치 | 1 |
| $45^\circ$ | 법선이 부분적으로 투영 | 0.7071 |
| $90^\circ$ | 법선과 평면이 직교 | 0 |

실제 평면 내부 변위와 투영된 법선 사이의 각도를 $\omega$라고 하면

$$
\Delta\tilde m_\parallel=\|\Delta u_\parallel\|\cos\phi\cos\omega
$$

이다.

동일한 평면에서 동일한 거리만큼 이동하더라도 실제 이동 방향에 따라 마진 변화량이 달라진다.

### 3.4.2 Off-Plane Motion and Margin Changes

실제 손상 경로에서는 평면 외부 성분도 마진 변화에 기여한다.

$$
\Delta\tilde m_d=\Delta u_\parallel^\top\hat w_d+\Delta u_\perp^\top\hat w_d
$$

실제 변위와 손상 평면 사이의 이탈각을 다음과 같이 정의한다.

$$
\boxed{\eta=\operatorname{atan2}(\|\Delta u_\perp\|,\|\Delta u_\parallel\|)}
$$

그러면 전체 마진 변화의 상한은

$$
\begin{aligned}
|\Delta\tilde m_d|
&\leq\|\Delta u_\parallel\|\cos\phi+\|\Delta u_\perp\|\sin\phi\\
&=\|\Delta u\|\cos(\phi-\eta)
\end{aligned}
$$

로 정리된다.

$$
\boxed{|\Delta\tilde m_d|\leq\|\Delta u\|\cos(\phi-\eta)\leq\|\Delta u\|}
$$

| 요소 | 의미 | 계산 시점 |
|---|---|---|
| $\phi$ | 질환 법선과 손상 평면의 직교각 | 손상 전 |
| $\eta$ | 실제 변위의 평면 이탈각 | 손상 후 |
| $\omega$ | 평면 내부 이동과 투영된 법선의 정렬 | 손상 후 |
| $\|\Delta u\|$ | 실제 임베딩 변위 크기 | 손상 후 |

이동량과 이탈각이 고정되면 상한은 $\phi=\eta$에서 최대가 된다.

$\eta=0$이면 같은 이동량에서 직교각이 커질수록 상한은 감소한다. $\eta>0$이면 상한은 $\phi$가 $\eta$에 가까워질수록 커진다. 실제 마진 변화는 평면 안팎의 각 변위가 질환 법선과 정렬되는 정도와 두 기여의 부호에 따라 달라진다.

실제 이동량과 이탈각은 손상 영상을 인코딩한 후에 관찰된다. 반면 예상 평면과 질환 법선 사이의 직교각은 원본 영상과 독립 기준 입력, 프롬프트만으로 구할 수 있다. 이 정보만으로 실제 손상에 민감한 소견의 상대 순위를 얼마나 정확하게 추정할 수 있을까?

## 3.5 Pre-Corruption Sensitivity Assessment

### 3.5.1 Estimating Disease Sensitivity Before Corruption

모델과 손상 경로가 늘어나면 각 영상에 여러 강도의 손상을 적용해 반복 인코딩하는 비용도 커진다. 우선 검증할 소견을 선정하기 위해 다음 정보를 사용한다.

- MIMIC Train 원본 영상 임베딩
- 원본 평균 임베딩
- 독립적인 손상 기준 방향
- 질환별 Prompt Ensemble 차벡터

이를 이용하여 손상별 질환 민감도를 추정한다.

Global Plane 점수는

$$
S_{c,d}^{G}=\cos\phi_{c,d}^{G}
$$

이다.

Local Plane 점수는 영상별 최대 민감도의 RMS로 정의한다.

$$
\boxed{S_{c,d}^{L,M}=\sqrt{\frac1{N_M}\sum_i\|\Pi_{P_{i,c}^{L}}\hat w_d\|^2}}
$$

평면 내부에서 가능한 단위 변위당 최대 마진 변화가 여러 영상에서 클수록 점수가 커진다. 관찰 단계에서 영상별 마진 변화의 크기를 RMS로 요약하므로 사전 단계에서도 영상별 최대 민감도를 같은 방식으로 집계한다. 실제 이동량과 방향은 별도로 관찰하며, 이 점수로 예측하는 대상은 질환별 상대 순위다.

원본 분포만으로도 여러 손상에서 공통적으로 민감한 소견을 찾을 수 있다면, 손상별 기준 방향은 순위 추정에 얼마나 기여하는가?

### 3.5.2 Image and Corruption-Specific Components

원본 분포에 공통된 성분과 기준 방향을 선택하면서 추가되는 성분을 구분하기 위해 영상별 투영의 제곱 길이를 살펴본다.

Local Plane의 두 기저를 직교정규화한다.

$$
e_i=\frac{u_i^M-\mu_M}{\|u_i^M-\mu_M\|}
$$

$$
g_{i,c}=\frac{(I-e_ie_i^\top)(b_c-\mu_M)}
{\|(I-e_ie_i^\top)(b_c-\mu_M)\|}
$$

직교 투영의 제곱 길이를 두 성분으로 분해할 수 있다.

$$
\boxed{(S_{c,d}^{L,M})^2=A_d+B_{c,d}}
$$

$$
A_d=\frac1{N_M}\sum_i(e_i^\top\hat w_d)^2
$$

$$
B_{c,d}=\frac1{N_M}\sum_i(g_{i,c}^\top\hat w_d)^2
$$

| 성분 | 의미 |
|---|---|
| $A_d$ | 원본 영상 분포와 질환 법선의 관계에 의해 결정되는 공통 성분 |
| $B_{c,d}$ | 원본 영상의 위치와 손상 기준 방향에 따라 달라지는 성분 |

Image Component는 $\sqrt{A_d}$를 이용하여 질환 순위를 산출한다.

$A_d$는 같은 원본 집합에서 모든 기준에 공통이다. $B_{c,d}$에는 기준 방향과 함께 원본 평균과 영상별 위치도 반영된다. 따라서 두 번째 기저의 기여는 Local Plane과 Image Component의 차이로, 해당 손상에 맞는 기준을 선택한 효과는 평면 구성법을 유지한 채 기준만 바꾸어 평가한다.

### 3.5.3 Transfer to Independent and External Datasets

같은 원본 영상을 추정과 검증에 모두 사용하면 두 계산이 영상별 특성을 공유한다. 새로운 영상에 대한 예측력을 확인하기 위해 추정용 영상과 관찰용 영상을 분리한다.

MIMIC Train에서 추정한 손상 평면을 이용하여 두 평가 데이터셋의 질환별 사전 점수를 계산한다.

MIMIC 평가용 점수는

$$
S_{c,d}^{M\rightarrow M}=\sqrt{\frac1{N_M}\sum_i\|\Pi_{P_{i,c}^{L,M}}\hat w_d^M\|^2}
$$

NIH 평가용 점수는

$$
S_{c,d}^{M\rightarrow N}=\sqrt{\frac1{N_M}\sum_i\|\Pi_{P_{i,c}^{L,M}}\hat w_d^N\|^2}
$$

이다.

두 평가에서는 동일한 MIMIC Train 원본 분포와 손상 기준 방향을 공유한다. 평가 대상에 따라 해당 소견 집합의 질환 법선을 적용한다.

공통 프롬프트를 사용하는 7개 소견은 동일 모델에서 동일한 사전 점수를 갖는다.

두 평가에서 고정하는 정보는 MIMIC Train의 원본 분포와 모델별 기준 방향이다. MIMIC 13개와 NIH 14개 소견에 각각 해당 법선을 적용해 평가용 점수를 미리 산출한다. 공통 7개 소견은 점수가 같아도 순위를 매기는 후보 집합에 따라 순위가 달라질 수 있다. 두 데이터셋에서 이 7개만 다시 순위화한 결과도 함께 비교한다.

### 3.5.4 Observed Margin Sensitivity

사전 점수의 검증 기준으로 실제 손상 과정에서 마진이 얼마나 변하는지 측정한다. 특히 같은 기준 방향을 공유하는 두 경로의 차이를 포착하려면 중간 단계의 이동을 반영해야 한다.

평가 데이터셋을 $Q$라고 할 때 손상 단계별 관찰 마진 민감도를 정의한다.

$$
D_{a,k,d}^{Q}=\sqrt{\frac1{N_Q}\sum_i\left[(u_{i,k}^{Q,a}-u_i^Q)^\top\hat w_d^Q\right]^2}
$$

중간 손상 단계 전체의 평균은

$$
\boxed{D_{a,d}^{Q}=\frac1{T-1}\sum_{k=1}^{T-1}D_{a,k,d}^{Q}}
$$

이다.

원본과 극한 입력 사이의 중간 19단계를 동일하게 가중하여 손상 경로 전반의 마진 민감도를 측정한다.

마진이 증가한 영상과 감소한 영상이 서로 상쇄되지 않도록 각 단계에서 영상별 변화량의 RMS를 먼저 구한다. 이후 중간 19단계에 같은 가중치를 부여한다. 예상 종점이 같은 두 손상도 중간에 다른 방향으로 이동하면 서로 다른 관찰 민감도를 가질 수 있다.

### 3.5.5 Ranking Agreement

사전 점수는 평면 내부의 단위 변위당 최대 민감도를 요약하고, 관찰 민감도는 실제 이동량과 방향까지 반영한다. 두 값의 크기를 직접 맞추기보다 각 손상에서 어떤 소견이 더 민감한지 비교한다.

질환별 사전 점수와 관찰 민감도 사이의 상대적 순위 일치도를 측정한다.

$$
\rho_a^Q=\operatorname{Spearman}_d(S_{c(a),d}^{M\rightarrow Q},D_{a,d}^{Q})
$$

가장 민감한 세 질환의 일치율도 함께 평가한다.

$$
\operatorname{Overlap@3}=\frac{|\operatorname{Top3}(S)\cap\operatorname{Top3}(D)|}{3}
$$

Spearman 상관은 전체 소견의 상대 순서를 평가한다. Overlap@3은 먼저 검증하도록 선정한 세 소견 중 실제로 가장 민감한 세 소견에 포함된 비율이다. 이 순위가 실제 판정의 변화와도 연결되는지 확인하려면 원본 마진이 결정경계에서 얼마나 떨어져 있는지 고려해야 한다.

## 3.6 Prediction Flips and Classification Performance

원본 마진이 0에 가까운 영상은 작은 이동으로도 판정이 바뀔 수 있다. 반대로 마진이 크게 변해도 같은 부호를 유지할 수 있다. 이 차이를 살펴보기 위해 고정된 경계에서의 판정과 영상 간 상대적인 점수 순서를 각각 평가한다.

### 3.6.1 Prediction Flips

질환별 Zero-shot 판정은 정규화 마진의 부호를 이용하여 결정한다.

$$
\hat y_{i,d}=\mathbf1[\tilde m_{i,d}\geq0]
$$

단계별 판정 반전율은

$$
F_{a,k,d}=\frac1N\sum_i\mathbf1[\hat y_{i,d}^{a,k}\neq\hat y_{i,d}^{0}]
$$

이다.

전체 중간 단계의 판정 반전율을 다음과 같이 정의한다.

$$
F_{a,d}=\frac1{T-1}\sum_{k=1}^{T-1}F_{a,k,d}
$$

판정 반전은 초기 마진의 크기와 마진 변화의 방향에 의해 결정된다.

전체 반전에는 정답에서 오답으로 바뀌는 경우와 반대의 경우가 함께 포함된다. 따라서 전체 영상 중 원본에서 맞고 손상 후 틀린 영상의 비율을 별도로 구하고, 전체 반전율과 같은 중간 19단계에서 평균한다.

### 3.6.2 Classification Performance Degradation

원본 영상의 질환별 AUROC를

$$
A_d^0=\operatorname{AUROC}(y_d,\tilde m_d^0)
$$

로 정의한다.

손상에 따른 질환별 AUROC 저하는

$$
\boxed{\Delta A_{a,d}=\frac1{T-1}\sum_{k=1}^{T-1}(A_d^0-A_{a,k,d})}
$$

로 측정한다.

양성 영상과 음성 영상을 한 장씩 추출하고 해당 소견의 점수를 각각 $m^+,m^-$라 하면

$$
\mathrm{AUROC}=\Pr(m^+>m^-)+\tfrac12\Pr(m^+=m^-).
$$

모든 영상의 마진에 같은 값을 더하면 일부 판정이 바뀌어도 두 점수의 차이는 유지된다. 영상별 이동량이 다를 때는 양성·음성 쌍의 순서가 바뀔 수 있다. $\Delta A$는 이러한 판별력 변화의 방향을 보존하며 음수는 AUROC 상승을 뜻한다.

### 3.6.3 Relationship between Margin Changes and Classification

단계별 마진 변화량의 제곱 평균은 다음과 같이 분해된다.

$$
D_{a,k,d}^2=\left(\mathbb E_i[\Delta\tilde m_{i,d}]\right)^2+
\operatorname{Var}_i(\Delta\tilde m_{i,d})
$$

첫 번째 항은 전체 영상의 평균 이동을 제곱한 값이고 두 번째 항은 이 평균 주변의 영상별 변동이다. 이 분해는 단계별 RMS의 제곱에 적용한다.

영상별 변동이 크더라도 양성·음성 쌍의 순서가 유지되면 AUROC는 일정하다. 판정 반전율을 해석할 때는 각 영상의 초기 마진과 이동 방향을 함께 고려한다.

이러한 차이를 고려하여 마진 민감도, 판정 반전율 및 AUROC 저하의 관계를 각각 평가한다.

---

# 4. Experiments

## 4.1 Model Selection

손상 방향의 집중과 질환별 민감도의 관계가 특정 영상 인코더에 얼마나 의존하는지 확인하기 위해 사전학습 방식과 인코더 구성이 다른 모델을 비교한다.

흉부 X선과 판독문의 전역 표현을 InfoNCE 기반 대조학습으로 정렬한 의료 VLM 5개를 사용한다.

| Model | Image encoder | Text encoder | Dimension | Input |
|---|---|---|---:|---:|
| CheXzero | ViT-B/32 | CLIP Transformer | 512 | 224 |
| BioViL | ResNet-50 | CXR-BERT | 128 | 480 |
| BioViL-T | ResNet-50 + Transformer | CXR-BERT | 128 | 448 |
| CXR-CLIP-R50 | ResNet-50 | BioClinicalBERT | 512 | 224 |
| CXR-CLIP-SwinT | Swin-Tiny | BioClinicalBERT | 512 | 224 |

### 모델 선정 근거

- 모든 모델이 MIMIC-CXR을 영상-텍스트 사전학습에 활용한다.
- 동일한 Prompt Ensemble 기반 Zero-shot 판정 구조를 적용할 수 있다.
- CNN과 Transformer 기반 영상 인코더를 포함한다.
- BioViL과 BioViL-T를 통해 동일 계열 모델의 표현 차이를 비교한다.
- CXR-CLIP 두 모델을 통해 같은 학습 프레임워크에서 영상 인코더에 따른 차이를 분석한다.

### 사용 체크포인트

| Model | Checkpoint |
|---|---|
| CheXzero | `best_64_0.0001_original_35000_0.864.pt` |
| BioViL | `biovil_image_resnet50_proj_size_128.pt` |
| BioViL-T | `biovil_t_image_model_proj_size_128.pt` |
| CXR-CLIP-R50 | `r50_m.tar` |
| CXR-CLIP-SwinT | `swint_m.tar` |

BioViL-T에는 단일 영상을 입력한다. CXR-CLIP은 MIMIC-CXR 단독 영상-텍스트 사전학습 체크포인트를 사용한다.

### 사전학습 데이터 분할

| Model | 사전학습 분할 |
|---|---|
| CheXzero | MIMIC-CXR 전체 규모를 학습 데이터로 보고 |
| BioViL | 자체 Train·Validation·Held-out 구성 |
| BioViL-T | 자체 Train·Validation·Held-out 구성 |
| CXR-CLIP-R50 | MIMIC 공식 Train |
| CXR-CLIP-SwinT | MIMIC 공식 Train |

MIMIC Train과 Test의 분리는 본 연구의 사전 평가용 표본과 관찰 평가용 표본의 독립성을 확보한다. 모델 사전학습 단계의 영상 중복 가능성은 체크포인트별로 구분하여 해석한다.

## 4.2 Datasets and Evaluation Protocol

추정 영상과 평가 영상을 분리해 동일 출처의 새 영상에서 예측력을 측정하고, 외부 데이터셋으로 평가 대상을 넓혀 영상 분포가 달라질 때의 전이 가능성을 평가한다.

### 4.2.1 Dataset Configuration

MIMIC-CXR을 주 실험 데이터셋으로, NIH ChestX-ray14를 외부 데이터셋으로 사용한다.

| Dataset | Patients | Studies | Images | 역할 |
|---|---:|---:|---:|---|
| MIMIC Train | 63,169 | 213,365 | 237,972 | 기하 구조 분석 및 사전 추정 |
| MIMIC Test | 289 | 3,041 | 3,403 | 내부 검증 |
| NIH Test | — | — | 25,596 | 외부 검증 |

MIMIC은 AP·PA 정면 영상을 사용한다. Train과 Test 사이의 환자 중복은 0명이다.

데이터셋 통계는 사전 집계한 메타데이터를 기준으로 작성한다.

### 4.2.2 Dataset Roles

| 평가 항목 | MIMIC Train | MIMIC Test | NIH Test |
|---|:---:|:---:|:---:|
| 원본 영상 임베딩 | O | O | O |
| 실제 손상 9종 | O | O | O |
| 원본 기준 평균 추정 | O | | |
| Global·Local 평면 추정 | O | | |
| 직교각 | O | | |
| 손상 경로 및 이탈각 | O | | |
| 내부·외부 마진 분해 | O | | |
| 사전 민감도 계산 | O | | |
| 관찰 민감도 계산 | O | O | O |
| 판정 반전율 | | O | O |
| AUROC 저하 | | O | O |

MIMIC Train에서 독립적인 두 분석을 수행한다.

- **기하 구조 분석**에서는 원본 영상과 실제 손상 임베딩을 이용하여 이동 경로와 마진 변화를 분석한다.
- **사전 평가**에서는 원본 영상, 독립 손상 기준 방향 및 질환 법선으로 민감도 점수를 산출한다.

평가 방법과 사전 점수를 고정한 뒤 MIMIC Test와 NIH Test의 관찰 결과를 비교한다.

## 4.3 Findings and Prompt Ensemble

한 모델에서 추정한 손상 평면에 평가 대상별 법선을 적용한다. 각 데이터셋이 제공하는 소견의 범위를 유지하면서 공통 소견에서는 프롬프트 차이의 영향을 통제한다.

### 4.3.1 Finding Selection

각 데이터셋에서 제공하는 소견 집합을 사용한다.

| 구분 | 소견 | 개수 |
|---|---|---:|
| 공통 | Atelectasis, Cardiomegaly, Consolidation, Edema, Pleural Effusion, Pneumonia, Pneumothorax | 7 |
| MIMIC 전용 | Enlarged Cardiomediastinum, Fracture, Lung Lesion, Lung Opacity, Pleural Other, Support Devices | 6 |
| NIH 전용 | Infiltration, Mass, Nodule, Emphysema, Fibrosis, Pleural Thickening, Hernia | 7 |

### 4.3.2 Prompt Configuration

| 항목 | MIMIC | NIH |
|---|---:|---:|
| 평가 소견 | 13 | 14 |
| 소견별 긍정 프롬프트 | 10 | 10 |
| 소견별 부정 프롬프트 | 10 | 10 |
| 평가용 프롬프트 | 260 | 280 |
| 결정경계 법선 | 13 | 14 |
| Overlap@3 Chance | 23.0769% | 21.4286% |

No Finding은 별도로 보존하고 주 분석에는 각 데이터셋의 13개 및 14개 소견을 사용한다.

공통 7개 소견에는 동일한 긍정·부정 프롬프트를 사용한다.

### 4.3.3 Label Processing

MIMIC-CXR의 평가 라벨은 CheXpert labeler 결과를 이용한다. 현재 캐시 생성 코드의 `eq(1)` 규칙에 따라 값이 1인 항목을 양성으로, 나머지를 비양성으로 이진화한다. 불확실 및 미기재 항목이 비양성에 포함되는 점을 성능 평가 기준에 명시한다.

NIH는 공식 Finding Labels를 이용한다.

각 데이터셋의 라벨 체계에 포함된 소견을 대상으로 분류 성능을 측정한다.

## 4.4 Independent Corruption Reference Inputs

개별 환자 영상에 손상을 적용하기 전에 기준 방향을 추정할 수 있도록 영상 내용과 독립적으로 아래 입력을 생성한다.

**Table 1. Independent corruption reference inputs**

| 분류 | 기준 입력 | 생성식 | 표본 수 |
|---|---|---|---:|
| 연속 노이즈 | Gaussian | $\operatorname{clip}(\mathcal N(0.5,1/12),0,1)$ | 1,000 |
| 연속 노이즈 | Uniform | $\mathcal U(0,1)$ | 1,000 |
| 이진 영상 | Salt-and-pepper | $\operatorname{Bernoulli}(0.5)$ | 1,000 |
| 주기적 영상 | Grid | $P(x,y)$ | 1,000 |
| 단색 영상 | Solid gray | $c\mathbf1,\ c\sim U\{0,\ldots,255\}/255$ | 1,000 |
| 단색 영상 | White | $\mathbf1$ | 1 |
| 단색 영상 | Black | $\mathbf0$ | 1 |

Grid는 다음과 같이 생성한다.

$$
P(x,y)=\frac12+\frac14\left[\cos\left(\frac{2\pi x}{32}+\psi_x\right)+\cos\left(\frac{2\pi y}{32}+\psi_y\right)\right]
$$

$$
\psi_x,\psi_y\overset{\mathrm{iid}}{\sim}\mathcal U(0,2\pi)
$$

- 생성 해상도 1024×1024
- 기준 입력 Seed 0
- 모델별 동일 입력 공유
- 모델별 입력 해상도로 Lanczos 변환
- 전역 Projection 및 L2 정규화
- 모델별 기준 방향을 두 데이터셋에서 공유

## 4.5 Corruption Paths and Severity Levels

같은 극한 입력을 근사하는 손상도 중간 과정이 다를 수 있다. 각 경로의 생성식과 대응 기준을 함께 제시해 종점의 일치도와 경로의 차이를 구분한다.

**Table 2. Corruption paths and expected convergence directions**

| 분류 | 손상 | 생성식 | 극한 입력 | 예상 수렴점 |
|---|---|---|---|---|
| 연속 노이즈 | Gaussian | $(1-\lambda)X+\lambda G$ | Gaussian noise | Gaussian |
| 연속 노이즈 | Uniform | $(1-\lambda)X+\lambda U$ | Uniform noise | Uniform |
| 이진 영상 | Salt-and-pepper | $(1-M_\lambda)X+M_\lambda B$ | 무작위 이진 영상 | S&P |
| 이진 영상 | Contrast 증가 | $C(\alpha(X-\bar X)+\bar X)$ | 원본 구조 기반 흑백 패턴 | S&P |
| 주기적 영상 | Grid | $(1-\lambda)X+\lambda P$ | 주기적 격자 | Grid |
| 단색 영상 | Downscaling | $R_S(R_s(X))$ | 영상별 축소 밝기 단색 | Solid gray |
| 단색 영상 | Contrast 감소 | $(1-\lambda)(X-\bar X)+\bar X$ | 영상별 평균 밝기 단색 | Solid gray |
| 단색 영상 | Brightness 증가 | $C(X+\lambda)$ | White | White |
| 단색 영상 | Brightness 감소 | $C(X-\lambda)$ | Black | Black |

$C$는 픽셀값을 $[0,1]$ 범위로 제한하는 함수다. $R_s$는 해상도 $s\times s$로의 Lanczos 변환이며 $S$는 모델별 입력 해상도다.

Salt-and-pepper에서는 독립적으로 생성한 균등 난수 영상 $A$를 이용한다.

$$
M_\lambda=\mathbf1[A<\lambda]
$$

손상 단계는 다음과 같이 설정한다.

$$
T=20,\qquad k=0,\ldots,T
$$

$$
\lambda_k=\frac{k}{20}
$$

Contrast 증가에서는

$$
\alpha_k=\frac{20}{20-k}
$$

를 사용하며 최종 단계에서는 $\alpha\rightarrow\infty$의 극한값을 적용한다. 평균 밝기와 동일한 픽셀은 해당 밝기를 유지한다.

Downscaling은 다음 해상도를 사용한다.

$$
\begin{aligned}
s_k\in\{&
1024,768,640,512,480,448,384,\\
&320,256,224,192,160,128,96,64,\\
&32,16,8,4,2,1\}
\end{aligned}
$$

평가 손상 Seed는 1로 설정한다. 영상별 난수와 위상은 손상 강도 및 모델 사이에 공유한다.

## 4.6 Evaluation Protocol

### 4.6.1 Corruption Geometry

예상 평면이 실제 손상 변위를 얼마나 포함하는지, 평면 밖 이동이 마진 변화에 얼마나 기여하는지를 별도로 평가한다.

MIMIC Train에서 다음 지표를 측정한다.

- 원본 및 손상 입력의 집중도
- 손상 기준 방향 간 각도
- 예상 수렴점과 실제 종점 간 각도
- Global·Local 평면의 직교각
- 평면 내부 이동 에너지 비율
- 실제 이동 경로의 이탈각
- 내부·외부·전체 정규화 마진 RMS

PCA는 원본 평균 방향과 7개 기준 방향을 단위화하여 구성한 8개 벡터에 적용한다.

모든 정량적 각도는 원래 고차원 임베딩 공간에서 계산한다.

변위가 0인 영상은 이탈각 평균에서 제외하고 마진 변화에는 0으로 포함한다. 전체 변위가 0인 단계는 에너지 비율과 이탈각의 단계별 집계에서 제외한다.

### 4.6.2 Comparison of Pre-Corruption Assessment Methods

원본에서의 경계 거리, 예상 종점, 두 지점 사이의 마진 차이만으로 얻는 순위와 평면 전체의 민감도로 얻는 순위를 비교한다.

6개 방법의 사전 평가 점수를 MIMIC Train에서 계산한다.

**Table 3. Pre-corruption assessment methods**

| Method | Score | 사용하는 정보 |
|---|---|---|
| Clean Margin | $\operatorname{RMS}_i((u_i^M)^\top\hat w_d)$ | 원본 결정경계 거리 |
| Image Component | $\sqrt{A_d}$ | 원본 영상 분포의 공통 성분 |
| Reference Projection | $\lvert b_c^\top\hat w_d\rvert$ | 예상 수렴점의 결정경계 거리 |
| Direct Displacement | $\operatorname{RMS}_i((b_c-u_i^M)^\top\hat w_d)$ | 예상 종점 도달 시 마진 변화 |
| Global Plane | $\cos\phi_{c,d}^{G}$ | 공통 손상 평면 |
| Local Plane | $\sqrt{A_d+B_{c,d}}$ | 영상별 손상 평면 |

각 방법에서 동일한 질환별 Prompt Ensemble을 적용한다.

### 4.6.3 Reference Direction Comparison

두 번째 기저를 추가하는 효과와 손상에 맞는 방향을 선택하는 효과를 분리하기 위해 Local Plane의 구성법을 고정하고 기준 방향만 바꾼다.

| Method | 정의 |
|---|---|
| Gaussian Only | 모든 손상에 Gaussian 기준 방향 적용 |
| Mismatched | 대응하는 기준을 제외한 나머지 6개 기준의 평가 결과 평균 |
| Random | 무작위 단위 방향 100개에 대한 평가 결과 평균 |
| Matched | 손상별 예상 수렴 방향 적용 |

Random 방향은 다음과 같이 생성한다.

$$
z\sim\mathcal N(0,I_p)
$$

$$
b_{\mathrm{rand}}=\frac{z}{\|z\|}
$$

동일한 모델에서는 같은 난수 방향 집합을 두 평가 데이터셋과 9개 손상 경로에 적용한다.

### 4.6.4 Sensitivity Rankings across Corruption Paths

여러 손상에서 같은 소견이 반복적으로 상위에 오르면 고정된 순위도 좋은 성적을 얻을 수 있다. 먼저 관찰 순위가 손상 사이에서 얼마나 일치하는지 측정한다.

각 모델과 데이터셋에서 손상 유형에 따라 관찰된 질환별 민감도 순위가 얼마나 달라지는지 평가한다.

$$
\rho_{a,a'}^D=\operatorname{Spearman}_d(D_{a,d},D_{a',d})
$$

9개 손상 경로에서 서로 다른 두 경로를 선택한 36개 조합을 비교한다.

동일한 기준 방향을 공유하는 다음 두 조합을 별도로 분석한다.

- Salt-and-pepper 및 Contrast 증가
- Downscaling 및 Contrast 감소

### 4.6.5 Prediction of Corruption-Specific Ranking Changes

전체 순위의 일치도가 높더라도 특정 손상에서 한 소견이 평소보다 위로 이동하는지 예측하는 능력은 별도로 확인해야 한다.

질환별 공통 민감도와 손상 유형에 따른 상대적 순위 변화를 구분한다.

관찰된 질환별 평균 순위를 제거한다.

$$
\Delta R_{a,d}^{\mathrm{obs}}=R_{a,d}^{\mathrm{obs}}-\frac1{9}\sum_{a'}R_{a',d}^{\mathrm{obs}}
$$

사전 평가 순위에도 동일한 변환을 적용한다.

$$
\Delta R_{a,d}^{\mathrm{pred}}=R_{a,d}^{\mathrm{pred}}-\frac1{9}\sum_{a'}R_{a',d}^{\mathrm{pred}}
$$

순위 변화 예측의 일치도를 다음 두 지표로 평가한다.

$$
\rho_{\mathrm{shift}}=\operatorname{Spearman}_{a,d}(\Delta R_{a,d}^{\mathrm{pred}},\Delta R_{a,d}^{\mathrm{obs}})
$$

$$
\operatorname{MAE}_{\mathrm{shift}}=\frac1{9L}\sum_{a,d}|\Delta R_{a,d}^{\mathrm{pred}}-\Delta R_{a,d}^{\mathrm{obs}}|
$$

$L$은 평가 데이터셋의 소견 수다.

손상별 고정 순위를 제공하는 Clean Margin과 Image Component는 순위 변화량이 0이므로 MAE를 이용하여 비교한다.

### 4.6.6 Sample Efficiency and Stability

신규 모델에 사전 평가를 적용할 때 필요한 원본 영상 수를 추정한다. 반복 촬영이 많은 환자의 영향을 줄이기 위해 환자를 먼저 선택한다.

MIMIC Train에서 원본 영상의 표본 규모를 변경하여 사전 평가의 안정성을 측정한다.

| 원본 영상 수 | 반복 횟수 |
|---:|---:|
| 10 | 100 |
| 50 | 100 |
| 100 | 100 |
| 500 | 100 |
| 1,000 | 100 |
| 5,000 | 100 |
| 10,000 | 100 |
| 전체 | 1 |

반복별로 환자를 추출하고 해당 환자의 정면 영상 한 장을 선택한다. 전체 집합 결과와 함께 환자별 한 장을 적용한 기준 결과도 구분하여 표본 구성의 영향을 확인한다.

각 표본에서 원본 평균, Global Plane, Local Plane 및 사전 점수를 다시 계산한다.

MIMIC Test와 NIH Test의 관찰 민감도를 고정하고 사전 평가 결과의 평균과 변동을 측정한다.

### 4.6.7 Association with Classification Robustness

우선 검증 대상으로 선정한 소견에서 경계 통과와 판별력 저하도 자주 관찰되는지 평가한다. 관찰 마진과의 관계를 함께 계산해 사전 추정 단계와 분류 지표 사이의 차이를 구분한다.

다음 관계를 MIMIC Test와 NIH Test에서 평가한다.

| 비교 | 평가 목적 |
|---|---|
| $S\leftrightarrow D$ | 실제 마진 변화 예측 |
| $S\leftrightarrow F$ | 실제 판정 반전 예측 |
| $S\leftrightarrow\Delta A$ | 실제 분류 성능 저하 예측 |
| $D\leftrightarrow F$ | 관찰 마진 변화와 판정 반전의 관계 |
| $D\leftrightarrow\Delta A$ | 관찰 마진 변화와 분류 성능 저하의 관계 |

판정 반전은 전체 반전율과 정답에서 오답으로 변화하는 비율을 구분하여 측정한다.

### 4.6.8 Statistical Analysis

두 평가 집합의 소견 수와 우연 일치율이 다르므로 결과를 데이터셋별로 집계한다. 같은 모델과 손상에서 얻은 방법별 결과를 짝지어 비교한다.

각 모델·손상 조건에서 질환별 Spearman 상관계수와 Overlap@3을 계산한다.

- MIMIC Test는 13개 소견
- NIH Test는 14개 질환
- 모델별 9개 손상 경로
- 데이터셋별 45개 모델·손상 조건

Spearman 상관은 조건별 중앙값, Overlap@3은 산술평균으로 집계한다.

방법 간 비교에서는 동일한 모델·손상 조건에서의 차이와 승·동률·패 횟수를 함께 제시한다.

개별 조건의 양측 p값은 탐색적 보조 통계량으로 제공한다.

표본 수에 따른 변동은 4.6.6의 Train 표본 추출 반복에서 측정한다. 각 반복에서 평가 영상과 관찰 민감도는 고정한다.

AUROC는 양성과 음성이 모두 존재하는 소견에서 산출하며, 소견별 유효 표본 수를 함께 제시한다.

---

# 5. Results

## 5.1 Corruption-Specific Embedding Directions

독립 입력은 유형별로 한 방향에 집중되며, 서로 다른 유형의 평균 방향은 얼마나 분리되는가?

### 5.1.1 Concentration of Independent Corruption Inputs

원본 영상과 독립 손상 입력의 집중도를 비교한다.

**Figure 2. Concentration and angular separation of corruption references**

| Panel | 내용 |
|---|---|
| (a) | MIMIC Train 원본과 독립 손상 입력의 집중도 |
| (b) | 주요 손상 기준 방향 조합의 모델별 각도 |

| Model | MIMIC | Gaussian | Uniform | S&P | Grid | Gray |
|---|---:|---:|---:|---:|---:|---:|
| CheXzero | | | | | | |
| BioViL | | | | | | |
| BioViL-T | | | | | | |
| CXR-CLIP-R50 | | | | | | |
| CXR-CLIP-SwinT | | | | | | |

### 5.1.2 Directional Separation

손상 분포 내부의 집중도와 서로 다른 손상 기준 방향의 분리 정도를 비교한다.

- Gaussian과 Uniform의 방향 유사성
- 무작위 이진 입력과 연속 노이즈의 방향 차이
- Grid와 공간적으로 독립적인 노이즈의 방향 차이
- 단색 입력의 밝기에 따른 방향 변화
- 모델별 방향 분리의 차이

유형 내 각도 분포와 유형 간 방향각을 함께 보면 입력이 집중되면서도 다른 유형과 유사한 방향을 갖는 경우를 구분할 수 있다. 다음으로 이 기준이 실제 영상의 손상 종점을 얼마나 잘 근사하는지 확인한다.

## 5.2 Corruption Trajectories and Expected Endpoints

실제 평균 임베딩은 예상 수렴점에 얼마나 가까워지며, 같은 기준을 공유하는 두 경로는 중간 단계에서도 유사한가?

### 5.2.1 Actual Corruption Trajectories

MIMIC Train의 실제 손상에 따른 평균 임베딩 이동을 시각화한다.

**Figure 3. Corruption trajectories and expected endpoints**

| Panel | 내용 |
|---|---|
| (a) | CheXzero 손상 경로 PCA |
| (b) | BioViL-T 손상 경로 PCA |
| (c) | 전체 5개 모델의 실제 종점과 예상 수렴점 사이의 각도 |
| (d) | 동일한 예상 수렴점을 공유하는 손상 경로 |

### 5.2.2 Endpoint Agreement

| 극한 입력의 특성 | 손상 | 예상 수렴점 | 실제 종점 각도 범위 |
|---|---|---|---:|
| 독립 기준과 동일 분포 | Gaussian | Gaussian | |
| | Uniform | Uniform | |
| | S&P | S&P | |
| | Grid | Grid | |
| | Brightness 증가 | White | |
| | Brightness 감소 | Black | |
| 원본 밝기 유지 | Downscaling | Gray | |
| | Contrast 감소 | Gray | |
| 원본 공간 구조 유지 | Contrast 증가 | S&P | |

### 5.2.3 Paths Sharing the Same Reference

동일한 기준 방향을 공유하는 두 손상 경로의 실제 종점 및 중간 이동을 비교한다.

$$
\theta_{a,a'}^{\mathrm{end}}=\arccos\left(\frac{\mu_{a,T}^\top\mu_{a',T}}{\|\mu_{a,T}\|\|\mu_{a',T}\|}\right)
$$

| Model | S&P–C+ | Down–C− |
|---|---:|---:|
| CheXzero | | |
| BioViL | | |
| BioViL-T | | |
| CXR-CLIP-R50 | | |
| CXR-CLIP-SwinT | | |

종점 각도와 중간 단계의 차이를 나란히 비교한다. 평균 경로에서 드러나지 않는 개별 영상의 이동은 각 영상의 변위를 평면 안팎으로 분해해 살펴본다.

## 5.3 Corruption Geometry and Margin Changes

질환 법선의 직교각은 관찰 마진 변화와 어떤 관계를 보이며, 평면 이탈이 큰 경로에서는 이 관계가 어떻게 달라지는가?

### 5.3.1 Global and Local Planes

MIMIC Train에서 손상 기준별 Global·Local 평면에 대한 실제 이동의 일치 정도를 비교한다.

### 5.3.2 In-Plane and Off-Plane Motion

**Figure 4. Corruption geometry and margin contributions**

| Panel | 내용 |
|---|---|
| (a) | Global·Local 내부 에너지 비율 |
| (b) | Global·Local 평균 이탈각 |
| (c) | 직교각과 관찰 민감도의 관계 |
| (d) | Global 내부·외부·전체 마진 RMS |
| (e) | Local 내부·외부·전체 마진 RMS |

| 손상 | Global Energy | Local Energy | Global η | Local η |
|---|---:|---:|---:|---:|
| Gaussian | | | | |
| Uniform | | | | |
| S&P | | | | |
| Grid | | | | |
| Downscaling | | | | |
| Contrast 증가 | | | | |
| Contrast 감소 | | | | |
| Brightness 증가 | | | | |
| Brightness 감소 | | | | |

### 5.3.3 Association between Orthogonality and Margin Changes

각 모델과 손상에서 질환별 평균 직교각과 실제 마진 변화의 순위 상관을 평가한다.

$$
\rho_{a}^{\phi}=\operatorname{Spearman}_d(\bar\phi_{c(a),d},D_{a,d})
$$

| Plane | Median ρ | Negative ρ | Positive ρ |
|---|---:|---:|---:|
| Global | | | |
| Local | | | |

상관이 약하거나 부호가 달라지는 조건에서는 이탈각과 내부·외부 마진 기여를 함께 확인한다. 이어서 이런 경로별 차이가 실제로 민감한 소견의 순서를 얼마나 바꾸는지 평가한다.

## 5.4 Disease Sensitivity across Corruption Paths

손상에 따라 민감한 소견의 순위가 얼마나 바뀌며, 각 소견의 평균 순위에서 벗어나는 변화까지 예측할 수 있는가?

### 5.4.1 Observed Ranking Consistency

MIMIC Test와 NIH Test에서 36개 손상 경로 조합의 관찰 민감도 순위 상관을 비교한다.

**Table 4. Cross-corruption agreement of observed margin sensitivity**

| Model | MIMIC Median ρ | NIH Median ρ | MIMIC S&P–C+ | NIH S&P–C+ | MIMIC Down–C− | NIH Down–C− |
|---|---:|---:|---:|---:|---:|---:|
| CheXzero | | | | | | |
| BioViL | | | | | | |
| BioViL-T | | | | | | |
| CXR-CLIP-R50 | | | | | | |
| CXR-CLIP-SwinT | | | | | | |

### 5.4.2 Estimated and Observed Disease Rankings

**Figure 5. Estimated and observed disease sensitivity rankings**

| Panel | 내용 |
|---|---|
| (a) | MIMIC Train에서 추정한 MIMIC 13개 소견 순위 |
| (b) | MIMIC Test에서 관찰한 실제 순위 |
| (c) | MIMIC Train에서 추정한 NIH 14개 질환 순위 |
| (d) | NIH Test에서 관찰한 실제 순위 |

행은 질환, 열은 손상 유형, 각 셀은 질환별 민감도 순위를 나타낸다. 상위 세 질환을 강조한다.

### 5.4.3 Corruption-Specific Ranking Changes

| Method | MIMIC Shift ρ ↑ | MIMIC MAE ↓ | NIH Shift ρ ↑ | NIH MAE ↓ |
|---|---:|---:|---:|---:|
| Clean Margin | — | | — | |
| Image Component | — | | — | |
| Reference Projection | | | | |
| Direct Displacement | | | | |
| Global Plane | | | | |
| Local Plane | | | | |

전체 순위의 일치도와 평균 순위를 제거한 뒤의 오차를 구분한다. 순위 변화가 0인 기준과의 MAE 차이는 손상별 추정이 고정 순위보다 유용한 조건을 보여준다. 다음 절에서는 그 차이에 기여하는 기하 정보를 비교한다.

## 5.5 Pre-Corruption Assessment and Generalization

MIMIC Train에서 추정한 점수는 내부·외부 평가에서 얼마나 유효하며, 평면과 기준 방향 선택은 각각 어떤 정보를 더하는가?

### 5.5.1 Comparison with Alternative Geometric Measures

MIMIC Train에서 계산한 6개 방법의 사전 점수를 MIMIC Test와 NIH Test에서 검증한다.

**Table 5. Internal and external validation of pre-corruption assessment**

| Method | MIMIC Test ρ ↑ | MIMIC Top-3 ↑ | NIH Test ρ ↑ | NIH Top-3 ↑ |
|---|---:|---:|---:|---:|
| Clean Margin | | | | |
| Image Component | | | | |
| Reference Projection | | | | |
| Direct Displacement | | | | |
| Global Plane | | | | |
| **Local Plane** | | | | |
| Chance | 0.0000 | 23.0769% | 0.0000 | 21.4286% |

다음 네 가지 비교를 중심으로 해석한다.

| 비교 | 확인하는 정보 |
|---|---|
| Local vs Clean Margin | 초기 마진 대비 기하학적 정보 |
| Local vs Image Component | 두 번째 기저의 추가 기여 |
| Local vs Direct Displacement | 예상 종점 변위와 평면 투영의 차이 |
| Local vs Global | 개별 영상 위치의 추가 기여 |

### 5.5.2 Effect of Corruption-Specific Reference Directions

**Table 6. Effect of reference direction selection**

| Method | MIMIC Test ρ ↑ | MIMIC Top-3 ↑ | NIH Test ρ ↑ | NIH Top-3 ↑ |
|---|---:|---:|---:|---:|
| Gaussian Only | | | | |
| Mismatched | | | | |
| Random | | | | |
| Matched | | | | |

### 5.5.3 Generalization across Models and Datasets

모델별 사전 평가 결과를 비교한다.

| Model | MIMIC Test ρ | NIH Test ρ | MIMIC Top-3 | NIH Top-3 |
|---|---:|---:|---:|---:|
| CheXzero | | | | |
| BioViL | | | | |
| BioViL-T | | | | |
| CXR-CLIP-R50 | | | | |
| CXR-CLIP-SwinT | | | | |

공통 7개 소견에 대해서도 동일한 질환 집합을 사용한 결과를 보조자료에 제시하여 데이터셋 변화와 평가 소견 구성의 영향을 구분한다.

전체 소견 결과와 공통 7개 소견 결과를 함께 해석한다. 공통 집합에서는 양쪽의 사전 순위가 같으므로 관찰 순위의 차이를 직접 비교할 수 있다. 이어서 추정용 원본의 규모가 결과에 미치는 영향을 살펴본다.

## 5.6 Reliability and Sample Efficiency

원본 영상 수를 줄이면 사전 순위의 일치도와 반복 간 변동이 어떻게 달라지는가?

사전 평가에 필요한 원본 영상의 규모와 표본 추출에 따른 민감도 순위의 안정성을 분석한다.

**Figure 6. Sample efficiency of pre-corruption sensitivity assessment**

| Panel | 내용 |
|---|---|
| (a) | 원본 표본 수에 따른 MIMIC Test Spearman ρ |
| (b) | 원본 표본 수에 따른 NIH Test Spearman ρ |
| (c) | 원본 표본 수에 따른 MIMIC Test Overlap@3 |
| (d) | 원본 표본 수에 따른 NIH Test Overlap@3 |

| N | MIMIC ρ | MIMIC Top-3 | NIH ρ | NIH Top-3 |
|---:|---:|---:|---:|---:|
| 10 | | | | |
| 50 | | | | |
| 100 | | | | |
| 500 | | | | |
| 1,000 | | | | |
| 5,000 | | | | |
| 10,000 | | | | |
| Full | | | | |

전체 표본을 사용한 결과를 기준으로 표본 규모가 감소할 때 발생하는 순위 일치도 변화와 반복 간 변동을 함께 제시한다.

환자당 한 장을 사용한 기준과 전체 영상 기준을 구분해 표본 수와 반복 촬영의 영향을 살펴본다. 이어서 순위가 실제 판정 변화와 판별력 저하에도 연결되는지 평가한다.

## 5.7 Prediction Flips and Classification Performance

마진 변화가 큰 소견은 판정이 더 자주 바뀌고 AUROC도 더 크게 감소하는가?

### 5.7.1 Clean Zero-Shot Classification

**Table 7. Zero-shot classification performance**

| Model | MIMIC Test AUROC | NIH Test AUROC |
|---|---:|---:|
| CheXzero | | |
| BioViL | | |
| BioViL-T | | |
| CXR-CLIP-R50 | | |
| CXR-CLIP-SwinT | | |

질환별 AUROC와 양성·음성 표본 수는 보조자료에 제시한다.

### 5.7.2 Prediction Flips

사전 민감도와 실제 마진 변화가 판정 반전율에 갖는 관계를 분석한다.

초기 마진 크기, 손상에 따른 이동 방향 및 결정경계 통과 여부를 함께 고려한다.

### 5.7.3 Classification Performance Degradation

**Table 8. Association between margin sensitivity and classification robustness**

| Comparison | MIMIC Test ρ | NIH Test ρ |
|---|---:|---:|
| Estimated sensitivity ↔ Observed margin change | | |
| Estimated sensitivity ↔ Prediction flips | | |
| Estimated sensitivity ↔ AUROC degradation | | |
| Observed margin change ↔ Prediction flips | | |
| Observed margin change ↔ AUROC degradation | | |

추가적으로 6개 사전 평가 방법의 판정 반전율 및 AUROC 저하에 대한 순위 일치도를 비교한다.

| Method | MIMIC Flip ρ | NIH Flip ρ | MIMIC ΔAUROC ρ | NIH ΔAUROC ρ |
|---|---:|---:|---:|---:|
| Clean Margin | | | | |
| Image Component | | | | |
| Reference Projection | | | | |
| Direct Displacement | | | | |
| Global Plane | | | | |
| Local Plane | | | | |

전체 반전과 정답에서 오답으로의 반전을 구분하고, 같은 조건에서 마진 변화와 AUROC 저하의 순위가 일치하는지 살펴본다. 이 비교를 바탕으로 사전 순위를 실제 검증 대상 선정에 사용할 수 있는 범위를 논의한다.

---

# 6. Discussion and Conclusion

## 6.1 From Embedding Concentration to Corruption Geometry

독립 입력의 집중도는 한 유형을 평균 방향으로 요약하기에 얼마나 적합한지 보여준다. 다른 유형과의 구별 가능성은 방향 사이의 각도로, 실제 종점에 대한 적용 가능성은 종점 오차로 판단한다. White와 Black은 각각 하나의 고정 입력이므로 반복 생성한 확률적 입력과 구분해 해석한다.

- 원본 영상과 독립 손상 입력의 집중도 차이
- Gaussian과 Uniform의 기하학적 유사성
- 픽셀 분포와 공간 구조에 따른 방향 분리
- 모델별 표현 구조의 차이
- 원본 정보가 극한 입력에 남는 손상 경로의 특성

## 6.2 From Corruption Geometry to Margin Sensitivity

종점이 가까운 두 경로에서 민감도 순위가 달라진다면, 중간 단계의 변위가 법선 방향으로 얼마나 투영되는지 다음 세 요소로 나누어 해석한다.

1. 질환 법선과 손상 평면의 직교각
2. 실제 임베딩 이동의 크기 및 평면 내부 정렬
3. 평면 외부 이동과 마진 성분의 상쇄

특히 Downscaling과 Contrast 감소에서는 영상별 밝기가 남는다는 공통점과 공간 정보가 사라지는 과정의 차이를 함께 고려한다. Salt-and-pepper와 Contrast 증가에서는 이진화된 픽셀의 공간 배치가 원본에 의존하는 정도를 비교한다.

## 6.3 Additional Information from Corruption-Specific Geometry

Clean Margin은 원본에서의 경계 거리를, Image Component는 평균 주변의 방향 분포를 반영한다. 두 방법의 순위는 손상에 따라 바뀌지 않는다. 따라서 이들의 전체 순위 일치도와 Local Plane의 손상별 순위 변화 오차를 함께 해석해야 한다.

Local Plane의 두 성분을 바탕으로 원본 영상의 공통 정보와 손상 기준 방향의 기여를 구분한다.

$$
(S_{c,d}^{L})^2=A_d+B_{c,d}
$$

Random 기준에서도 첫 번째 성분은 유지된다.

또한 무작위 단위 방향 $b_r$에 대해

$$
\mathbb E[b_r]=0
$$

이므로

$$
\mathbb E_{b_r}[(I-e_ie_i^\top)(b_r-\mu_M)]=-(I-e_ie_i^\top)\mu_M
$$

가 성립한다.

Random에도 원본 영상과 평균 임베딩에 대한 정보가 포함된다.

Image Component, Direct Displacement, Matched 및 Random의 비교를 통해 평면의 구성과 손상 기준 방향 선택이 제공하는 추가 정보를 해석한다.

## 6.4 Generalization and Practical Implications

MIMIC Test에서는 새 환자 영상에 대한 예측력을 평가한다. NIH 전체 평가에서는 영상 분포와 소견 집합이 함께 달라진다. 공통 7개 소견을 고정한 보조 분석에서는 소견 구성 차이를 줄일 수 있지만 촬영 조건과 레이블 생성 방식의 차이는 남는다.

- 원본 영상 집합의 변화에 대한 안정성
- 외부 영상 분포로의 전이 가능성
- 평가 대상 질환 프롬프트 변경에 대한 적용 가능성
- 소량의 원본 표본을 이용한 사전 평가
- 모델 배포 전 우선 검증할 질환과 손상 조합 선정

원본 영상 수를 $N_S$, 독립 기준 입력 수를 $N_R$, 실제 평가 영상 수를 $N_Q$, 손상 경로 수를 $A$라고 하면 사전 평가에 필요한 이미지 인코딩 횟수는

$$
C_{\mathrm{pre}}=N_S+N_R
$$

이다.

실제 중간 단계의 손상 평가에 필요한 인코딩 횟수는

$$
C_{\mathrm{observed}}=N_QA(T-1)
$$

이다.

기준 임베딩의 재사용 여부와 원본 표본 규모를 고려하여 사전 평가의 연산 효율을 비교한다.

## 6.5 Margin Sensitivity and Classification Robustness

결정경계 근처의 영상에서는 작은 마진 변화도 판정을 바꿀 수 있다. 반면 공통 방향으로 큰 이동이 발생해도 양성·음성 영상의 점수 순서는 유지될 수 있다. 이 두 경우를 구분해 다음 지표들의 관계를 해석한다.

| 평가 대상 | 결정 요소 |
|---|---|
| 마진 민감도 | 임베딩 이동량과 질환 법선에 대한 정렬 |
| 판정 반전 | 초기 마진 및 마진 변화의 부호와 크기 |
| AUROC 저하 | 양성·음성 영상 간 상대적인 점수 순서 변화 |

기하학적 민감도가 실제 분류 강건성의 각 측면에 제공하는 정보를 실험 결과에 따라 해석한다.

## 6.6 Limitations

Train 표본 반복은 사전 점수가 원본 선택에 얼마나 민감한지를 평가한다. 고정된 Test 환자 구성에서 얻은 결과를 해석할 때는 환자 수와 환자별 반복 촬영 빈도를 함께 고려한다.

- 극한 입력의 특성을 정의하고 독립 기준 방향을 구성할 수 있는 손상 유형의 범위
- 비선형 손상 경로와 기준 평면 사이의 차이
- 모델별 영상 전처리 및 사전학습 데이터 분할 차이
- MIMIC Test의 제한된 환자 수와 반복 촬영 영상의 영향
- 모델별 MIMIC 사전학습 표본과 평가 영상의 중복 가능성
- MIMIC과 NIH의 라벨 생성 방식 및 평가 소견 구성 차이
- 기존 NIH 분석 이력을 고려한 외부 데이터셋 전이 결과의 해석
- 합성 손상과 실제 임상 영상 품질 저하 사이의 차이

## 6.7 Conclusion

본 연구는 의료 VLM에서 영상 손상에 따른 임베딩 이동을 손상 자체의 방향성과 질환별 결정경계의 기하학적 관계를 통해 분석한다.

독립적인 손상 입력에서 추정한 기준 방향을 이용하여 Global Plane과 Local Plane을 구성하고, 질환 법선의 직교각과 실제 손상 경로의 이탈을 통해 마진 변화를 설명한다.

MIMIC-CXR Train의 원본 영상과 Prompt Ensemble에서 질환별 민감도를 사전에 추정하고, 독립적인 내부 평가 영상과 외부 데이터셋에서 실제 마진 변화, 판정 반전 및 분류 성능 저하와의 관계를 검증한다.

평가 자원이 제한된 상황에서는 각 손상에서 사전 순위가 높은 소견을 먼저 선정하고, 실제 손상 영상에서 마진 변화와 판정 반전, AUROC 저하를 차례로 확인할 수 있다. 이때 상위 세 소견의 일치율과 표본 규모별 변동은 우선순위를 정할 때 참고할 근거가 된다.

---

# References

1. Radford et al. *Learning Transferable Visual Models From Natural Language Supervision.* ICML, 2021.
2. Liang et al. *Mind the Gap: Understanding the Modality Gap in Multi-modal Contrastive Representation Learning.* NeurIPS, 2022.
3. Chowers et al. *Is the Modality Gap a Bug or a Feature? A Robustness Perspective.* CVPR, 2026.
4. Bao et al. *Mint: A Simple Test-Time Adaptation of Vision-Language Models against Common Corruptions.* NeurIPS, 2025.
5. Sato et al. *When Modality Gap Reduction Fails: Prediction-Level Hubness in CLIP.* EMNLP, 2026.
6. Demirel et al. *Out-of-Distribution Detection with Relative Angles.* NeurIPS, 2025.
7. Hendrycks and Dietterich. *Benchmarking Neural Network Robustness to Common Corruptions and Perturbations.* ICLR, 2019.
8. Garg et al. *Leveraging Unlabeled Data to Predict Out-of-Distribution Performance.* ICLR, 2022.
9. Johnson et al. *MIMIC-CXR, a De-identified Publicly Available Database of Chest Radiographs with Free-text Reports.* Scientific Data, 2019.
10. Wang et al. *ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax Diseases.* CVPR, 2017.
11. Tiu et al. *Expert-level Detection of Pathologies from Unannotated Chest X-ray Images via Self-supervised Learning.* Nature Biomedical Engineering, 2022.
12. Boecking et al. *Making the Most of Text Semantics to Improve Biomedical Vision–Language Processing.* ECCV, 2022.
13. Bannur et al. *Learning to Exploit Temporal Structure for Biomedical Vision-Language Processing.* CVPR, 2023.
14. You et al. *CXR-CLIP: Toward Large Scale Chest X-ray Language-Image Pre-training.* MICCAI, 2023.
