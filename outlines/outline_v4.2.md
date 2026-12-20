# Predicting Zero-Shot Margin Sensitivity across Chest X-Ray Datasets via Corruption Displacement Covariance

## Abstract

흉부 X선 Vision-Language Model에서 동일한 영상 손상도 질환에 따라 서로 다른 마진 변화를 일으킨다. 새로운 영상 집합에서 이러한 차이를 직접 측정하려면 다양한 손상 조건에서 반복적인 영상 인코딩이 필요하다.

본 연구에서는 영상 손상이 형성하는 임베딩 변위의 분포에 주목한다. 손상에 따른 마진 변화를 전체 영상에 공통적인 평균 이동과 영상별 변동으로 분해하고, 질환별 마진 변화 분산이 손상 변위 공분산과 질환별 결정경계 법선의 이차형식으로 표현됨을 보인다.

의료 VLM 5개와 영상 손상 9종을 대상으로 MIMIC-CXR Train에서 질환 레이블과 독립적으로 손상별 변위 공분산을 추정한다. 고정된 공분산에 긍정·부정 Prompt Ensemble 차벡터를 적용하여 MIMIC-CXR Test와 NIH ChestX-ray14 Test의 질환별 마진 민감도 순위를 사전에 추정한다.

원본 영상 분산과 손상 전체의 평균 공분산을 비교 기준으로 사용하여 손상별 추가 정보를 평가한다. 또한 질환별 공통 순위를 제거한 상대적 순위 변화, 표본 규모에 따른 안정성, 판정 반전 및 AUROC 저하와의 관계를 분석한다.

**Keywords** Chest X-ray · Vision-Language Models · Zero-Shot Classification · Displacement Covariance · Margin Sensitivity

# 1. Introduction

동일한 의료 VLM에서 영상 손상에 대한 취약성은 질환마다 다르다. 또한 특정 질환이 Gaussian noise에서 높은 민감도를 보이더라도 해상도 감소에서의 상대적 순위는 달라질 수 있다.

새로운 영상 집합에서 이러한 차이를 확인하려면 영상 수, 손상 유형, 손상 강도에 비례하는 반복적인 인코딩이 필요하다.

InfoNCE 기반 의료 VLM에서는 영상과 텍스트가 공통 임베딩 공간에 표현된다. 영상 손상은 이미지 임베딩의 위치와 분포를 변화시키고, 고정된 Prompt Ensemble은 각 질환의 판별 방향을 제공한다.

특정 모델에서 손상에 따른 임베딩 변위 구조가 서로 다른 영상 집합에서도 유사하게 나타난다면, 한 영상 집합에서 추정한 손상 구조를 새로운 영상 집합의 질환별 민감도 평가에 활용할 수 있다.

손상별 변위 공분산을 질환과 독립적으로 추정하고 질환별 텍스트 차벡터에 투영한다. 이후 내부·외부 데이터셋에서 실제 마진 변화 순위와 비교한다.

### Research Questions

- **RQ1.** 영상 손상은 평균 임베딩의 이동과 영상별 변위 분포를 어떻게 형성하는가?
- **RQ2.** 동일한 손상 변위 공분산이 질환별 결정경계에 따라 서로 다른 마진 변화 분산을 형성하는가?
- **RQ3.** 질환과 독립적으로 추정한 손상 구조가 새로운 영상 집합과 질환에서 민감도 순위 및 손상별 순위 변화를 예측하는가?

## Contributions

### Contribution 1. Corruption-specific embedding geometry

독립적인 손상 입력의 집중도와 방향 분리를 분석하고, 실제 영상 손상에 따른 평균 임베딩의 이동과 영상별 변위 분포를 규명한다.

### Contribution 2. Disease-independent displacement covariance

손상에 따른 마진 변화를 공통 이동과 영상별 변동으로 분해한다. 질환과 독립적으로 추정한 손상 변위 공분산과 질환별 결정경계의 관계를 이용하여 마진 변화 분산을 정량화한다.

### Contribution 3. Transferable zero-shot sensitivity assessment

한 영상 집합에서 추정한 손상별 공분산을 새로운 영상 집합과 질환 프롬프트에 적용한다. 질환별 민감도 순위와 손상 유형에 따른 상대적 순위 변화의 전이 가능성을 검증하고 분류 강건성과의 관계를 평가한다.

# 2. Related Work

## 2.1 Contrastive Learning and Embedding Geometry

CLIP은 이미지와 텍스트를 공통 공간에 배치하고 텍스트 표현과의 유사도로 영상을 분류한다 [1]. Liang 등은 모달리티 간 간격의 형성을, Chowers 등은 이 간격의 방향과 모달리티 내부 변동의 직교성이 강건성과 맺는 관계를 분석했다 [2,3]. 여기서는 한 영상의 손상 전후 차이를 각 소견의 판별 방향에 투영한다.

## 2.2 Corruption Robustness of Vision-Language Models

ImageNet-C는 손상 유형과 강도에 따른 분류 성능을 비교한다 [5]. 의료 VLM에서도 촬영 잡음과 인공물에 대한 강건성을 여러 영상 양식에서 평가했다 [13]. Mint는 손상에 따른 클래스 간·내 분산의 감소를 분석하고 이를 테스트 시점 적응에 활용했다 [4]. 손상 후 영상들이 한곳에 모여도 각 영상의 출발점에 따라 이동량은 다르다. 이 차이를 측정하기 위해 동일 영상의 원본과 손상 임베딩을 짝짓는다.

## 2.3 Covariance and Decision Boundaries

ISDA는 클래스별 특징 공분산으로 의미적 변동을 모델링하고 [14], ProDA는 프롬프트에 따른 분류 가중치의 분포를 학습한다 [15]. BayesVLM은 투영층의 불확실성을 임베딩과 예측으로 전파한다 [16]. 본 연구에서 공분산을 구하는 대상은 동일 영상의 손상 전후 임베딩 차이다. 선형 투영 분산의 이차형식을 이용해, 한 영상 집합에서 얻은 소견별 순위가 다른 집합에서도 유지되는지 검증한다.

## 2.4 Zero-Shot Performance Assessment

ATC는 레이블이 없는 목표 데이터의 신뢰도 분포를 활용해 정확도를 추정한다 [6]. Will It Zero-Shot?은 주어진 질의에 대한 VLM의 분류 성능을 예측한다 [17]. 본 연구는 평가 집합을 손상시키기 전에 모델과 손상 유형을 고정하고, 우선 검증할 소견의 상대 순위를 추정한다. 목표 집합에서 측정한 분류 성능은 사전 점수의 활용 범위를 평가하는 데 쓴다.

# 3. Method

**Figure 1.** 왼쪽에는 MIMIC-CXR Train 원본과 대응 손상 영상으로 모델별 행렬 9개를 추정하는 과정을, 오른쪽에는 고정한 행렬과 새 프롬프트로 순위를 계산하는 과정을 배치한다. 검증 영상의 손상 결과는 점수 고정 후 관찰 순위를 계산하는 경로에만 연결한다.

한 모델을 고정하고 모델 첨자를 생략한다. $i,d,a,k,c$는 각각 영상, 소견, 손상 경로, 단계, 독립 기준 입력 종류를 나타낸다. 모든 경험적 기대값은 영상에 동일 가중치를 부여하며 공분산의 분모는 $N$이다.

## 3.1 From InfoNCE to Zero-Shot Decision Boundaries

### 3.1.1 Contrastive Learning and Shared Embedding Space

정규화된 이미지와 텍스트 임베딩을 정의한다.

$$
u_i=\frac{f_I(X_i)}{\|f_I(X_i)\|},
\qquad
t_j=\frac{f_T(T_j)}{\|f_T(T_j)\|}
$$

$$
u_i,t_j\in\mathbb S^{p-1}
$$

배치 크기 $B$, 온도 $\tau>0$에서 $s_{ij}=u_i^\top t_j/\tau$라 두면 양방향 InfoNCE는 다음과 같다.

$$
\mathcal L=-\frac{1}{2B}\sum_{i=1}^{B}
\left[\log\frac{e^{s_{ii}}}{\sum_j e^{s_{ij}}}
+\log\frac{e^{s_{ii}}}{\sum_j e^{s_{ji}}}\right].
$$

대조학습은 두 모달리티의 방향을 비교할 수 있는 공간을 제공한다. 이후의 분산 분해는 고정된 선형 판별 점수의 성질에서 나온다.

### 3.1.2 Prompt Ensemble and Decision Boundaries

동일한 영상 이동이 질환마다 서로 다른 점수 변화를 만드는 이유를 설명한다.

$$
w_d=\frac1K\sum_{j=1}^{K}(t_{d,j}^{+}-t_{d,j}^{-})
$$

$$
\hat w_d=\frac{w_d}{\|w_d\|}
$$

$$
m_d(u)=\frac1\tau u^\top w_d
$$

$$
\tilde m_d(u)=u^\top\hat w_d
$$

$$
\mathcal H_d=
\{u\in\mathbb S^{p-1}:u^\top\hat w_d=0\}
$$

양의 척도 $\|w_d\|/\tau$는 부호와 소견 내 영상 순서를 보존하며 분산에는 제곱으로 작용한다.

$$
\operatorname{Var}(\Delta m_d)
=
\frac{\|w_d\|^2}{\tau^2}
\operatorname{Var}(\Delta\tilde m_d)
$$

이후 모든 기하학적 민감도 분석에는 정규화 마진을 사용한다.

## 3.2 Corruption-Specific Embedding Geometry

### 3.2.1 Independent Corruption Inputs

원본과 독립적으로 생성한 기준 입력을 인코딩하고 정규화한 벡터를 $z_{i,c}$라 둔다. White와 Black은 각각 하나의 결정적 입력이다.

| 입력 | 표본 수 |
|---|---:|
| Gaussian | 1,000 |
| Uniform | 1,000 |
| Salt-and-pepper | 1,000 |
| Grid | 1,000 |
| Solid gray | 1,000 |
| White | 1 |
| Black | 1 |

### 3.2.2 Concentration and Directional Separation

$$
\mu_c=\frac1{N_c}\sum_i z_{i,c}
$$

$$
R_c=\|\mu_c\|,
\qquad
b_c=\frac{\mu_c}{\|\mu_c\|}
$$

$$
\theta_{c,c'}=\arccos(b_c^\top b_{c'})
$$

### 3.2.3 Corruption Trajectories

$$
u_{i,k}^{a}=
\operatorname{unit}(f_I(C_{a,k}(X_i)))
$$

$$
\mu_{a,k}=\mathbb E_i[u_{i,k}^{a}]
$$

$$
\gamma_a(k)=\frac{\mu_{a,k}}{\|\mu_{a,k}\|}
$$

각 경로는 원본 $k=0$에서 종점 $T=20$까지 관찰한다. 9개 경로는 7개 기준 방향을 공유한다. 종점 일치도는 $\arccos(\gamma_a(T)^\top b_{c(a)})$로 평가한다.

### 3.2.4 Embedding Variance Collapse

$R_{a,k}=\|\mu_{a,k}\|$, $\Sigma_{a,k}=\operatorname{Cov}_i(u_{i,k}^a)$라 두면 단위 벡터의 제곱 노름이 1이므로 다음 항등식이 성립한다.

$$
\boxed{
\operatorname{tr}(\Sigma_{a,k})
=1-\|\mu_{a,k}\|^2
}
$$

독립적으로 복원 추출한 두 영상 사이의 평균 제곱거리도 함께 정의한다.

$$
\mathbb E_{i,j}
\|u_{i,k}^{a}-u_{j,k}^{a}\|^2
=
2(1-R_{a,k}^2)
$$

표본 공분산은 모든 항등식에서 $1/N$ 기준으로 통일한다.

## 3.3 Mean Corruption Trajectories and Decision Boundaries

### 3.3.1 Mean Direction and Concentration

손상에 따른 평균 임베딩 변화를 집중도와 방향 변화로 분리한다.

$$
\mu_a(s)=R_a(s)\gamma_a(s)
$$

$$
\boxed{
d\mu_a=\gamma_a\,dR_a+R_a\,d\gamma_a
}
$$

집중도 변화와 평균 방향의 이동이 각각 평균 마진에 영향을 준다.

### 3.3.2 Trajectory–Boundary Alignment

$$
t_{a,k}
=
\frac{
\gamma_a(k+1)
-(\gamma_a(k)^\top\gamma_a(k+1))\gamma_a(k)
}{
\|\gamma_a(k+1)
-(\gamma_a(k)^\top\gamma_a(k+1))\gamma_a(k)\|
}
$$

$$
\beta_{a,k,d}=
\arcsin|t_{a,k}^\top\hat w_d|
$$

$$
\ell_{a,k}
=
\arccos(\gamma_a(k)^\top\gamma_a(k+1))
$$

$$
\boxed{
S_{a,d}^{trajectory}
=
\sqrt{
\frac{\sum_k\ell_{a,k}(t_{a,k}^\top\hat w_d)^2}
{\sum_k\ell_{a,k}}
}
}
$$

각 구간의 출발점에서 다음 점을 향하는 짧은 구면호의 단위 접선을 사용한다. $\beta=0^\circ$이면 접선이 경계와 평행하고 $90^\circ$이면 법선과 나란하다. 호 길이 가중치는 방향별 이동 거리를 반영한다.

전체 20개 구간을 사용하며, 호 길이가 0인 구간은 제외한다.

이 점수는 평균 **방향**의 움직임을 측정한다. 실제 평균 마진의 변화에는 $\gamma_a^\top\hat w_d\,dR_a$도 기여한다. 전체 호 길이가 0이면 점수를 결측으로 처리한다.

## 3.4 Decomposition of Corruption-Induced Margin Changes

모든 영상에 공통적인 이동과 개별 영상의 이동 차이를 분리한다.

### 3.4.1 Embedding Displacement

$$
\Delta u_{i,k}^{a}
=
u_{i,k}^{a}-u_i
$$

$$
\Delta\mu_{a,k}
=\mathbb E_i[\Delta u_{i,k}^{a}]
$$

$$
\delta_{i,k}^{a}
=
\Delta u_{i,k}^{a}-\Delta\mu_{a,k}
$$

### 3.4.2 Common and Image-Specific Margin Changes

$$
\Delta\tilde m_{i,k,d}^{a}
=
\Delta u_{i,k}^{a\top}\hat w_d
$$

$$
\Delta\tilde m_{i,k,d}^{a}
=
\Delta\mu_{a,k}^{\top}\hat w_d
+
\delta_{i,k}^{a\top}\hat w_d
$$

### 3.4.3 Margin RMS Decomposition

단계별 RMS를 $D_{a,k,d}=\sqrt{\mathbb E_i[(\Delta\tilde m_{i,k,d}^a)^2]}$로 둔다. $\mathbb E_i[\delta_{i,k}^a]=0$이므로 제곱을 전개할 때 교차항이 사라진다.

$$
\Sigma_{\Delta,a,k}
=
\mathbb E_i[
\delta_{i,k}^{a}\delta_{i,k}^{a\top}
]
$$

$$
\boxed{
D_{a,k,d}^2
=
\underbrace{
(\Delta\mu_{a,k}^\top\hat w_d)^2
}_{\text{공통 이동}}
+
\underbrace{
\hat w_d^\top\Sigma_{\Delta,a,k}\hat w_d
}_{\text{영상별 변화 분산}}
}
$$

| 성분 | 의미 |
|---|---|
| 공통 이동 | 평균 마진 변화의 제곱 |
| 영상별 변화 분산 | 동일한 손상에 대한 영상별 반응 차이 |
| 두 항의 합 | 단계별 마진 변화 RMS의 제곱 |

## 3.5 Zero-Shot Sensitivity Assessment via Displacement Covariance

### 3.5.1 Disease-Independent Displacement Covariance

각 모델에서 손상별 공분산을 추정한다.

$$
\boxed{
M_a=
\frac1{19}\sum_{k=1}^{19}
\Sigma_{\Delta,a,k}
}
$$

모델별로 9개 행렬을 저장하고, 손상 종류와 인코더가 같은 모든 평가 집합에서 재사용한다.

$$
\mathcal M_m=
\{M_{m,1},\ldots,M_{m,9}\}
$$

공분산 추정에는 원본 영상과 대응 손상 영상만 사용한다.

### 3.5.2 Disease-Specific Sensitivity

새로운 질환의 긍정·부정 프롬프트로 결정경계 법선을 생성한다.

$$
\boxed{
S_{a,d}^{var}
=
\hat w_d^\top M_a\hat w_d
}
$$

이 점수는 해당 영상 집합에서의 단계별 마진 변화 분산 평균과 정확히 일치한다.

$$
S_{a,d}^{var}
=
\frac1{19}\sum_{k=1}^{19}
\operatorname{Var}_i
(\Delta\tilde m_{i,k,d}^{a})
$$

### 3.5.3 Angular Interpretation of Displacement Covariance

$M_a$는 양의 준정부호 대칭행렬이다. 직교 고유벡터 $q_{a,j}$와 고유값 $\lambda_{a,j}\ge 0$을 사용하면 다음과 같다.

$$
M_a=Q_a\Lambda_aQ_a^\top
$$

$$
M_a=\sum_{j=1}^{p}\lambda_{a,j}q_{a,j}q_{a,j}^\top
$$

따라서

$$
\boxed{
S_{a,d}^{var}
=
\sum_{j=1}^{p}
\lambda_{a,j}
\cos^2\theta_{a,j,d}
}
$$

$$
\theta_{a,j,d}
=
\arccos(q_{a,j}^\top\hat w_d)
$$

손상 변동이 큰 방향과 질환 법선이 정렬될수록 마진 변화 분산이 커지고, 직교할수록 해당 방향의 기여가 감소한다.

고유벡터의 부호가 바뀌어도 제곱 투영은 같다. 고유값이 같은 방향들은 해당 고유공간의 기여를 합산한다.

### 3.5.4 Relationship with Embedding Variance Collapse

원본 공분산을 $\Sigma_I$, 대응 영상의 교차공분산을 $\Sigma_{a,k;0}=\operatorname{Cov}_i(u_{i,k}^a,u_i)$로 쓴다. $\sigma_{0,d},\sigma_{a,k,d}$는 정규화 마진의 표준편차이고 $\rho_{a,k,d}$는 두 마진의 Pearson 상관이다. 한쪽 분산이 0이면 교차공분산을 직접 사용한다.

$$
\Sigma_{\Delta,a,k}
=
\Sigma_{a,k}+\Sigma_I
-\Sigma_{a,k;0}-\Sigma_{a,k;0}^\top
$$

질환 방향에 투영하면

$$
\boxed{
V_{a,k,d}
=
\sigma_{0,d}^2+\sigma_{a,k,d}^2
-2\rho_{a,k,d}\sigma_{0,d}\sigma_{a,k,d}
}
$$

이다.

종점이 원본과 독립이고 그 분포의 공분산이 $\Sigma_c$이면 모집단에서

$$
\Sigma_{\Delta,a,T}
=
\Sigma_I+\Sigma_c
$$

가 성립한다.

독립 노이즈 임베딩이 높은 집중도를 보일 경우

$$
\Sigma_{\Delta,a,T}\approx\Sigma_I
$$

이다.

독립 종점에서 임의의 단위 법선에 대해 추가 분산은 $0\le\hat w_d^\top\Sigma_c\hat w_d\le1-R_c^2$로 제한된다. 원본 정보를 보존하는 Downscaling과 두 Contrast 경로에서는 종점의 교차항을 별도로 확인한다. 중간 단계에서는 실제 대응 영상으로 교차항을 반영한다.

### 3.5.5 Shared and Corruption-Specific Components

모든 손상에 대한 평균 공분산을 정의한다.

$$
\bar M=\frac19\sum_{a=1}^{9}M_a
$$

$$
M_a=\bar M+(M_a-\bar M)
$$

$$
\boxed{
S_{a,d}^{var}
=
\underbrace{\hat w_d^\top\bar M\hat w_d}
_{\text{공통 손상 민감도}}
+
\underbrace{\hat w_d^\top(M_a-\bar M)\hat w_d}
_{\text{손상별 추가 성분}}
}
$$

이를 통해 동일한 손상 데이터에서 공통적으로 나타나는 취약성과 손상 유형에 따라 달라지는 취약성을 분리한다.

두 번째 항은 양수와 음수를 모두 가질 수 있다.

원본과 비교할 때는 $B_a=M_a-\Sigma_I$로 두어 $S_{a,d}^{var}=\hat w_d^\top\Sigma_I\hat w_d+\hat w_d^\top B_a\hat w_d$로 쓴다. $B_a$와 $M_a-\bar M$은 각각 원본과 평균 손상을 기준으로 한 차이 행렬이다. 점수 차이와 4.6.5절의 순위 변화는 각각 계산한다.

### 3.5.6 Transfer to New Datasets and Findings

MIMIC Train에서 추정한 행렬을 고정한다.

$$
\boxed{
S_{a,d}^{M\rightarrow Q}
=
\hat w_d^{Q\top}M_a^M\hat w_d^Q
}
$$

| 대상 | 적용 정보 |
|---|---|
| MIMIC Test | 고정된 공분산 + MIMIC 13개 소견 |
| NIH Test | 고정된 공분산 + NIH 14개 질환 |
| 공통 소견 | 고정된 공분산 + 공통 7개 법선 |
| NIH 고유 질환 | 고정된 공분산 + 신규 7개 법선 |

평가 대상에서 사전 점수를 계산할 때 필요한 정보는 이미 구축한 손상 행렬과 텍스트 프롬프트다.

### 3.5.7 Observed Margin Sensitivity

주 평가 대상은 마진 변화 분산으로 정의한다.

$$
\boxed{
V_{a,d}^{Q}
=
\frac1{19}\sum_{k=1}^{19}
\operatorname{Var}_{i\sim Q}
(\Delta\tilde m_{i,k,d}^{a})
}
$$

보조 평가 대상은 기존 마진 RMS다.

$$
\boxed{
D_{a,d}^{Q}
=
\frac1{19}\sum_{k=1}^{19}
\sqrt{
\mathbb E_{i\sim Q}
[(\Delta\tilde m_{i,k,d}^{a})^2]
}
}
$$

$V^Q$는 영상별 반응의 이질성을 측정한다. $D^Q$는 공통 이동까지 포함하며, 각 단계에서 제곱근을 먼저 취한 뒤 평균한다. 같은 집합에서 성립하는 3.5.2절의 항등식과 달리, 서로 다른 집합 간 순위 일치는 실험으로 검증한다.

## 3.6 Prediction Flips and Classification Robustness

### 3.6.1 Prediction Flips

$\hat y=\mathbf 1[\tilde m\ge 0]$로 판정한다.

$$
F_{a,k,d}
=
\Pr_i(\hat y_{i,k,d}^{a}\neq\hat y_{i,0,d})
$$

$$
F_{a,k,d}^{C\rightarrow W}
=
\Pr_i(
\hat y_{i,0,d}=y_{i,d},
\hat y_{i,k,d}^{a}\neq y_{i,d}
)
$$

정답→오답의 분모는 전체 영상 수로 유지한다.

### 3.6.2 Angular Change of Centered Margin Distributions

$$
\Phi_{a,k,d}
=
\arccos\left(
\operatorname{Corr}_i
(\tilde m_{i,0,d},\tilde m_{i,k,d}^{a})
\right)
$$

$$
S_{a,d}^{pair}
=
\frac1{19\pi}
\sum_{k=1}^{19}\Phi_{a,k,d}
$$

$\Phi$는 영상별 마진을 중심화한 두 벡터의 각도다. 양쪽 분산이 양수일 때 정의되며 각 영상 쌍의 거리는 그대로 반영된다. 무작위 영상 쌍의 손상 전후 점수 차이가 중심 이변량 정규분포를 따르면 순서 반전 확률은 $\Phi/\pi$다. 한 영상의 마진이 0을 가로지르는 사건은 3.6.1절에서 별도로 센다.

### 3.6.3 AUROC Degradation

원본 AUROC가 양수일 때 상대 저하율을 백분율로 제시한다.

$$
\Delta A_{a,d}
=
A_{0,d}-\frac1{19}\sum_{k=1}^{19}A_{a,k,d}
$$

$$
\Delta A_{a,d}^{rel}
=
\frac{\Delta A_{a,d}}{A_{0,d}}\times100
$$

### 3.6.4 Pairwise Ordering and Recovery

양성·음성 영상 쌍의 점수 차이를 $z_k$로 두고 동점에는 절반의 가중치를 준다.

$$
g(z)=
\mathbf1[z>0]+\frac12\mathbf1[z=0]
$$

$$
A_d=
\mathbb E_{i^+,j^-}
[g(m_d(u_i^+)-m_d(u_j^-))]
$$

$$
A_{0,d}-A_{a,k,d}
=\mathbb E[(g(z_0)-g(z_k))_+]-\mathbb E[(g(z_k)-g(z_0))_+].
$$

첫 항은 정순위 손실, 둘째 항은 회복이다. 동점에 들어가거나 동점에서 벗어나는 전환은 각각 0.5만큼 기여한다. 전체 영상의 마진 변화 분산이 같아도 초기 점수 차이와 양성·음성의 상대 이동에 따라 AUROC 저하가 달라질 수 있다.

# 4. Experiments

## 4.1 Model Selection

체크포인트는 CheXzero [9], BioViL [10], BioViL-T [11], CXR-CLIP [12]을 사용한다.

공통적인 이미지·텍스트 내적 기반 판정 구조를 유지하면서 영상 인코더, 텍스트 인코더 및 임베딩 차원이 달라지는 조건에서 손상 변위 공분산의 전이 가능성을 평가한다.

**Table 1. Models and datasets**

**A. Model architecture**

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

**B. Dataset splits [7,8]**

| Dataset | Patients | Studies | Images | 역할 |
|---|---:|---:|---:|---|
| MIMIC Train | 63,169 | 213,365 | 237,972 | 기하 구조 분석 및 사전 추정 |
| MIMIC Test | 289 | 3,041 | 3,403 | 내부 검증 |
| NIH Test | — | — | 25,596 | 외부 검증 |

MIMIC은 AP·PA 정면 영상을 사용한다. Train과 Test 사이의 환자 중복은 0명이다.

데이터셋 통계는 사전 집계한 메타데이터를 기준으로 작성한다.

### 4.2.2 Dataset Roles

| 항목 | MIMIC Train | MIMIC Test | NIH Test |
|---|---:|---:|---:|
| 영상 수 | 237,972 | 3,403 | 25,596 |
| 원본 임베딩 | O | O | O |
| 실제 손상 9종 | O | O | O |
| 평균 손상 경로 추정 | O | | |
| 변위 공분산 추정 | O | | |
| 교차공분산 추정 | O | | |
| 사전 점수 계산 | O | | |
| 실제 마진 변화 분산 | O | O | O |
| 실제 마진 RMS | O | O | O |
| 판정 반전율 | | O | O |
| AUROC | | O | O |

원본과 손상 영상을 짝지어 MIMIC Train에서 통계량을 먼저 구축한다. MIMIC Test 및 NIH Test에서 실제 손상 반응을 관찰하기 전에 사전 점수와 순위를 고정한다. 이 절차에서 Valid 분할은 사용하지 않는다.

## 4.3 Findings and Prompt Ensemble

| 평가 집합 | 소견 수 | 목적 |
|---|---:|---|
| MIMIC Test | 13 | 내부 일반화 |
| NIH Test | 14 | 외부 일반화 |
| 공통 소견 | 7 | 데이터셋 변화의 영향 |
| NIH 고유 질환 | 7 | 새로운 질환 프롬프트 적용 |

### 4.3.1 Finding Selection

NIH의 Effusion을 Pleural Effusion에 대응시킨다. 공통 집합은 두 데이터셋에서 같은 7개 법선으로 다시 순위를 매긴다. NIH 고유 7개는 행렬 고정 후 적용하는 별도 프롬프트 집합이다. 신규성의 기준은 손상 구조 추정 시점이다.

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

각 7개 부분집합의 무작위 Overlap@3 기대값은 42.8571%다. 손상 구조 추정과 마진 변화 관찰에는 질환 라벨이 필요 없고, 정답→오답과 AUROC에는 해당 데이터셋의 라벨을 사용한다.

## 4.4 Independent Corruption Reference Inputs

개별 환자 영상에 손상을 적용하기 전에 기준 방향을 추정할 수 있도록 영상 내용과 독립적으로 아래 입력을 생성한다.

1. 독립 입력의 집중도 및 방향 분리 분석
2. 실제 손상 경로의 예상 수렴 방향 검증
3. Endpoint Variance와 Clean Variance의 관계 검증

| 분류 | 기준 입력 | 생성식 | 표본 수 |
|---|---|---|---:|
| 연속 노이즈 | Gaussian | $\operatorname{clip}(\mathcal N(0.5,1/12),0,1)$ | 1,000 |
| 연속 노이즈 | Uniform | $\mathcal U(0,1)$ | 1,000 |
| 이진 영상 | Salt-and-pepper | $\operatorname{Bernoulli}(0.5)$ | 1,000 |
| 주기적 영상 | Grid | $P(x,y)=\frac12+\frac14\left[\cos\left(\frac{2\pi x}{32}+\psi_x\right)+\cos\left(\frac{2\pi y}{32}+\psi_y\right)\right]$ | 1,000 |
| 단색 영상 | Solid gray | $c\mathbf1,\ c\sim U\{0,\ldots,255\}/255$ | 1,000 |
| 단색 영상 | White | $\mathbf1$ | 1 |
| 단색 영상 | Black | $\mathbf0$ | 1 |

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
| 주기적 영상 | Grid | $(1-\lambda)X+\lambda[\frac12+\frac14(\cos(2\pi x/32+\psi_x)+\cos(2\pi y/32+\psi_y))]$ | 주기적 격자 | Grid |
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
\alpha_k=\frac{20}{20-k},\quad 0\le k<20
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

| 극한 입력 특성 | 손상 |
|---|---|
| 원본과 독립적인 확률 분포 | Gaussian, Uniform, S&P, Grid |
| 고정된 단일 입력 | Brightness 증가·감소 |
| 영상별 밝기 정보 유지 | Downscaling, Contrast 감소 |
| 원본 공간 구조 유지 | Contrast 증가 |

원본과 종점의 교차공분산을 0으로 두는 가정은 독립 확률 입력 및 고정 단일 입력에만 적용한다.

## 4.6 Evaluation Protocol

### 4.6.1 Corruption Geometry

모델별로 독립 입력의 집중도와 방향각, 단계별 평균 방향·전체 분산, 실제 종점과 예상 방향의 각도를 측정한다. Trajectory와 마진 RMS의 관계는 5.2절에서 분석한다. 같은 기준을 공유하는 두 경로의 종점과 변위 공분산을 각각 비교한다.

### 4.6.2 Comparison of Pre-Corruption Assessment Methods

| 방법 | 정의 | 평가 목적 |
|---|---|---|
| Clean Margin | $\sqrt{\mathbb E_i[(u_i^\top\hat w_d)^2]}$ | 원본 마진 크기 |
| Clean Variance | $\hat w_d^\top\Sigma_I\hat w_d$ | 원본 영상 분산 |
| Mean Covariance | $\hat w_d^\top\bar M\hat w_d$ | 공통 손상 구조 |
| **Displacement Variance** | $\hat w_d^\top M_a\hat w_d$ | 손상별 변위 구조 |

### 4.6.3 Additional Information from Corruption Geometry

모든 방법은 같은 MIMIC Train 영상에서 계산한다. Clean Margin의 제곱은 Clean Variance와 원본 평균 마진의 제곱을 더한 값이다. 두 점수는 평균 성분 포함 여부가 다르다. Mean Covariance와 Displacement Variance는 같은 손상 영상과 단계를 사용한다.

| 비교 | 연구 질문 |
|---|---|
| Clean Margin vs Clean Variance | 평균 마진 성분이 얼마나 영향을 주는가? |
| Clean Variance vs Mean Covariance | 손상 경로 전체에서 얻는 정보는 무엇인가? |
| Clean Variance vs Displacement Variance | 실제 손상 경로가 얼마나 추가적인 정보를 제공하는가? |
| **Mean Covariance vs Displacement Variance** | **손상 유형을 구분하는 것이 유용한가?** |

### 4.6.4 Sensitivity Rankings across Corruption Paths

각 모델에서 9개 경로의 관찰 분산 순위를 두 경로씩 짝지어 총 36개 상관을 구한다. 단계별 RMS를 평균한 순위에도 같은 절차를 적용한다.

### 4.6.5 Prediction of Corruption-Specific Ranking Changes

각 모델과 평가 소견 집합에서 점수가 큰 소견에 1위를 부여하고 동점은 평균 순위로 처리한다. 사전 순위와 관찰 순위 각각에서 소견별 9개 경로 평균을 뺀다.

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

### 4.6.6 Sample Efficiency and Stability

각 반복에서 환자를 비복원 추출하고 환자별 영상 한 장을 선택한다. 같은 인덱스의 원본과 9종 손상 영상을 함께 추출해 공분산을 다시 구한다. 모든 소견과 방법에 같은 표본을 사용한다.

| 환자 수 | 반복 횟수 |
|---:|---:|
| 10 | 100 |
| 50 | 100 |
| 100 | 100 |
| 500 | 100 |
| 1,000 | 100 |
| 5,000 | 100 |
| 10,000 | 100 |
| 전체 환자별 1장 | 1 |
| 전체 영상 | 1 |

### 4.6.7 Association with Classification Robustness

모델·경로별로 사전 점수, 관찰 분산 및 RMS와 분류 지표 사이의 질환별 상관을 구한다. 판정 반전율과 정답→오답 비율은 중간 19단계의 산술평균을 사용한다.

| 평가 대상 | 목적 |
|---|---|
| 마진 변화 분산 | 주 평가 대상 |
| 마진 RMS | 평균 이동을 포함하는 전체 변화 |
| 판정 반전율 | 결정경계 통과 |
| 정답→오답 반전율 | 판정 악화 |
| AUROC 저하량 | 절대 판별력 변화 |
| AUROC 상대 저하율 | 초기 성능 대비 변화 |

### 4.6.8 Statistical Analysis

데이터셋과 평가 집합별로 독립적으로 집계한다. 소견별 관찰값을 $Y$로 두고 다음 순서로 계산한다.

$$
\rho_{m,a}
=
\operatorname{Spearman}_d(S_{m,a,d},Y_{m,a,d})
$$

$$
\rho_m=\operatorname{median}_a\rho_{m,a}
$$

$$
\boxed{
\rho_{\mathrm{overall}}
=\operatorname{median}_m\rho_m
}
$$

- 방법 간 비교는 동일 조건의 차이 중앙값과 승·무·패 병기
- Top-3는 전체 조건의 산술평균
- Shift ρ와 Shift MAE는 모델별 계산 후 중앙값
- 상관계수 계산이 가능한 유효 조건 수 병기
- 전체 45개 조건의 중앙값은 보조자료로 제공
- 개별 p값은 탐색적 보조 통계량으로 유지

$$
\operatorname{Overlap@3}=\frac{|\mathrm{Top}_3(S)\cap\mathrm{Top}_3(Y)|}{3}.
$$

각 집합의 45조건을 대상으로 동일 조건에서 두 방법의 상관 차이를 먼저 계산한다. 상관이 정의되는 짝만 승·무·패에 포함하며 반올림 전에 비교한다. 개별 양측 p값은 다중비교 보정 없이 탐색적으로 제시한다. 효과 크기, 비율과 p값은 소수점 넷째 자리까지 표기한다. 모델과 경로를 공유하는 45조건의 승수는 기술 통계로 해석한다.

# 5. Results

본 실험은 MIMIC Train에서 추정한 점수를 사용한다. 표의 —는 집계 대기 항목이다. 반대 방향인 NIH Test → MIMIC Test 파일럿 수치는 부록에 별도로 표시한다.

## 5.1 Corruption-Specific Embedding Geometry

**Figure 2A–B.** 모델별 원본과 독립 입력의 집중도 $R$ 및 기준 방향 7개 사이의 21개 각도를 제시한다. 고정된 White와 Black의 집중도 1은 단일 입력에서 얻은 값으로 구분한다. 실제 21단계에서 $1-R_{a,k}^2$와 원본 대비 변화를 함께 표시해 분산이 감소하는 구간과 다시 증가하는 구간을 확인한다. 독립 종점의 분산이 작은 경로에서는 Clean Variance와 Endpoint Variance의 순위를 대조한다(S6).

## 5.2 Corruption Trajectories and Decision Boundaries

**Figure 2C–D.** 모델별로 평균 임베딩 경로와 예상 방향을 같은 좌표계에 표시하고 종점 각도는 원래 임베딩 공간에서 구한다. Downscaling과 Contrast 감소, Salt-and-pepper와 Contrast 증가를 각각 짝지어 종점 각도와 소견별 투영 분산 차이를 보고한다.

각 단계에서 평균 마진에 기여하는 집중도 변화와 방향 이동을 구분한다. Trajectory 점수와 관찰 RMS 사이의 소견별 상관과 양의 상관 조건 수로 접선 정렬의 설명 범위를 평가한다.

## 5.3 Decomposition of Margin Changes

**Figure 3.** 같은 손상을 받은 영상들의 변위를 공통 이동과 중심화된 잔차로 분리한다. 두 소견의 법선을 같은 공분산 타원체 위에 그려 고유값이 큰 방향과 법선의 정렬이 투영 분산에 미치는 영향을 보여준다.

단계별로 평균 마진 변화의 제곱과 영상별 변화 분산을 누적 표시하고, 직접 측정한 RMS의 제곱과 두 항의 합을 대조한다. 평균 이동이 비슷한 두 소견도 잔차가 법선 방향으로 퍼지는 정도에 따라 순위가 달라질 수 있다.

## 5.4 Zero-Shot Prediction of Margin Sensitivity

MIMIC Test 13개와 NIH Test 14개 소견에 대해 각 방법의 사전 순위와 관찰 순위를 비교한다. 주 평가 대상은 단계별 마진 변화 분산의 평균이고 보조 대상은 단계별 RMS의 평균이다.

### Table 3. Prediction of margin sensitivity across datasets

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

전체 순위와 우선 검증할 상위 3개 소견의 일치도를 구분한다. 각 집합의 무작위 일치율과 45조건 전체의 일치 개수도 보고한다.

## 5.5 Corruption-Specific Information and Generalization

### 5.5.1 Additional Information beyond Clean Variance

Clean Margin과 Clean Variance로 원본 평균 성분의 영향을 살핀다. 두 공분산 방법이 원본 분산에 비해 얼마나 개선되는지 같은 모델·손상에서 짝지어 비교한다.

### 5.5.2 Shared versus Corruption-Specific Covariance

동일한 Train 영상을 사용한 두 방법에서 평균 행렬을 해당 경로의 행렬로 교체했을 때의 상관 차이를 계산한다. 두 방법에서 Top-3가 달라진 조건과 실제 일치 수를 함께 제시한다.

### 5.5.3 Corruption-Specific Ranking Changes

**Figure 4A–B.** 소견별 평균 순위를 제거한 뒤 예측과 관찰의 순위 변화를 비교한다. 각 모델의 Shift ρ와 MAE, 고정 순위 대비 MAE 감소 모델 수를 함께 기록한다.

### 5.5.4 Generalization to New Findings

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

## 5.6 Reliability and Sample Efficiency

**Figure 4C–D.** 환자 수별 반복 추정치의 중앙값과 사분위 범위를 표시한다. 전체 Train에서 얻은 순위와의 일치도, 두 평가 집합의 관찰 순위와의 상관 및 Top-3를 각각 보고한다. 전체 환자별 한 장과 전체 영상 결과를 함께 두어 반복 촬영의 영향을 확인한다.

공분산 구축 시 영상 인코딩 시간과 행렬 계산 시간, 신규 소견 추가 시 텍스트 인코딩 시간과 투영 시간을 구분한다. float32 밀집 행렬 9개를 저장할 때 모델당 128차원은 0.5625 MiB, 512차원은 9.0000 MiB가 필요하다.

## 5.7 Prediction Flips and Classification Performance

소견별 Clean AUROC와 양성·비양성 수를 먼저 제시한다. 각 사전 점수와 분류 지표의 상관을 보고하고 관찰 분산 및 RMS에 대해서도 같은 비교를 수행한다. Pair와 판정 반전의 관계는 별도로 제시하며, 양성·비양성 영상 쌍의 정순위 손실과 회복은 S9에 제시한다.

### Table 5. Association with classification robustness

**A. MIMIC Test**

| Method | Flip ρ | Correct→Wrong ρ | ΔAUROC ρ | Relative ΔAUROC ρ |
|---|---:|---:|---:|---:|
| Clean Margin | — | — | — | — |
| Clean Variance | — | — | — | — |
| Mean Covariance | — | — | — | — |
| Displacement Variance | — | — | — | — |

**B. NIH Test**

| Method | Flip ρ | Correct→Wrong ρ | ΔAUROC ρ | Relative ΔAUROC ρ |
|---|---:|---:|---:|---:|
| Clean Margin | — | — | — | — |
| Clean Variance | — | — | — | — |
| Mean Covariance | — | — | — | — |
| Displacement Variance | — | — | — | — |

# 6. Discussion and Conclusion

## 6.1 Concentration and Displacement Covariance

원본과 독립적인 손상 종점이 한 방향에 집중되면 종점에서 관찰하는 변위는 원본 임베딩을 거의 일정한 점에서 뺀 값에 가까워진다. 이때 원본 분산은 종점 변위 분산의 자연스러운 기준이다. 중간 단계에는 원본의 형태와 명암이 남아 있으므로 원본과 손상 영상의 교차공분산이 경로에 따라 달라질 수 있다. 이 차이를 확인하기 위해 종점 일치도와 중간 단계 순위 전이를 분리해 해석한다.

## 6.2 Covariance Eigenvectors and Decision Boundaries

두 질환 법선이 같은 변위 분포에 놓여도 분산이 큰 축과 정렬되는 정도가 다르면 마진 변화 분산이 달라진다. 각 고유방향의 기여는 해당 고유값과 법선에 대한 제곱 투영의 곱이다. 전체 분산이 큰 손상에서도 특정 소견의 법선에 직교하는 방향으로 변동이 집중되면 그 소견의 투영 분산은 작을 수 있다.

## 6.3 Shared and Corruption-Specific Sensitivity

여러 손상에서 공통으로 민감한 소견이 있으면 고정 순위만으로도 전체 상관이 높아질 수 있다. 같은 손상 데이터를 사용한 평균 행렬과 손상별 행렬의 짝지은 차이로 손상 유형 구분의 기여를 평가한다. Shift ρ는 상대적 움직임의 순서를, Shift MAE는 순위 이동 폭의 오차를 보여준다. 두 지표의 방향이 엇갈리는 모델과 Top-3 차이가 작은 조건도 함께 논의한다.

## 6.4 Transfer across Datasets and Findings

공통 7개 소견에서는 언어 표현을 고정한 채 데이터셋 변화의 영향을 본다. NIH 고유 7개는 행렬을 고정한 후 새로운 법선을 적용하는 절차를 검증한다. 이 범위에서 신규성은 공분산 구축 시 소견 지정 여부를 가리키며, 인코더의 사전학습 이력은 별도로 고려한다. 순위가 전이되는 조건에서는 배포 전 실제 손상 평가를 먼저 수행할 소견을 선정할 수 있다.

## 6.5 Margin Changes and Classification Robustness

공통 이동은 영상 사이의 점수 차이를 보존하면서도 임계값 근처의 판정을 바꿀 수 있다. 영상별 변동은 양성·비양성 쌍의 순서를 바꿀 수 있으며, AUROC 저하량은 손실과 회복의 차이에 의해 정해진다. 따라서 분산 순위, 판정 반전율, AUROC 저하를 각각 보고하고 정답→오답의 비율을 함께 해석한다.

## 6.6 Limitations

행렬을 처음 구축할 때는 모델별로 대응 영상과 모든 분석 단계의 인코딩 비용이 든다. 재사용 범위는 인코더, 전처리, 손상 생성 과정과 단계 가중치를 고정한 조건이다. 환자 구성과 촬영 방향, 반복 영상 수, 레이블 정의의 차이가 외부 평가에 미치는 영향을 고려한다. 합성 손상에서 얻은 결론의 범위는 실험한 9종 경로로 한정한다. 환자별 표본 분석과 체크포인트별 사전학습 분할을 함께 제시한다.

## 6.7 Conclusion

본 연구는 의료 VLM에서 영상 손상이 형성하는 임베딩 변화를 평균 이동과 영상별 변동으로 분해하고, 손상별 변위 공분산과 질환별 결정경계의 관계를 분석한다.

모델별로 추정한 손상 변위 공분산은 긍정·부정 Prompt Ensemble에서 얻은 임의의 질환 법선과 결합할 수 있다. 이를 이용하여 새로운 영상 집합에서 질환별 마진 변화 분산과 손상 유형에 따른 상대적 순위 변화를 사전에 평가한다.

손상 구조의 데이터셋 간 전이 가능성과 추정에 필요한 표본 규모를 평가함으로써 새로운 영상 집합과 질환에 대한 강건성 검증의 우선순위 선정에 활용할 수 있는 범위를 제시한다.

## Figure and Table Plan

| 번호 | 내용 | 대응 섹션 |
|---|---|---|
| Figure 1 | 연구 파이프라인, 공분산 추정 및 신규 질환 적용 | Method |
| Figure 2 | 독립 노이즈 집중, 실제 손상 경로 및 분산 붕괴 | 5.1–5.2 |
| Figure 3 | 공통 이동·영상별 변위 분해 및 공분산 고유방향과 질환 법선 | 5.3 |
| Figure 4 | 내부·외부 질환별 순위 변화 및 표본 안정성 | 5.4–5.6 |

| 번호 | 내용 |
|---|---|
| Table 1 | 모델 및 데이터셋 구성 |
| Table 2 | 손상 생성식과 예상 수렴점 |
| Table 3 | 4개 방법의 마진 변화 분산 및 RMS 예측 |
| Table 4 | 손상별 추가 정보 및 일반화 |
| Table 5 | 판정 반전과 AUROC 저하 |

## Supplementary Material

| 번호 | 내용 |
|---|---|
| S1 | 전체 프롬프트와 레이블 처리 |
| S2 | 독립 입력 집중도 및 전체 방향각 |
| S3 | 5개 모델의 실제 손상 경로 |
| S4 | Global·Local Plane과 직교각 유도 |
| S5 | 전체 12개 지표 비교 |
| S6 | Clean Variance와 Endpoint Variance 비교 |
| S7 | Direct·Local·Displacement Variance 조건별 비교 |
| S8 | 전체 조건별 상관계수 및 Top-3 |
| S9 | 이미지 쌍의 순서 반전·회복 분석 |
| S10 | 표본 수별 상세 안정성 |

### S4. Plane geometry

원본 평균을 $\mu_I$, 평균 방향을 $r_I$라 둔다. Global Plane은 $\operatorname{span}(r_I,b_c)$이고 Local Plane은 $\mu_I+\operatorname{span}(u_i-\mu_I,b_c-\mu_I)$이다. 비퇴화한 두 평면과 단위 초구의 교집합은 각각 대원과 일반적으로 소원이다. 각 평면의 방향 부분공간을 $P$라 하면 단위 변위의 최대 절대 마진 변화는 다음과 같다.

$$
\max_{v\in P,\ \|v\|=1}|v^\top\hat w_d|
=\|\Pi_P\hat w_d\|=\cos\phi.
$$

투영과 코시–슈바르츠 부등식으로 상한을 얻고 투영 방향에서 등호가 성립한다. Local 점수는 영상별 상한의 RMS다. Direct Displacement는 예상 종점의 마진에서 출발 마진을 뺀 값의 RMS로 정의한다.

### S5–S8. Pilot results · NIH Test → MIMIC Test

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

**S6.** Endpoint Variance는 $\hat w_d^\top(\Sigma_I+\Sigma_c)\hat w_d$다. Clean Variance와의 평균 순위 상관은 0.9963이며 43/45조건의 순위가 동일했다. Endpoint Variance의 Shift ρ 0.0479는 BioViL 한 모델(1/5)에서만 정의됐다. Displacement Variance는 5/5개 모델에서 정의됐고 중앙값은 0.5633이었다. 고정 순위 대비 MAE는 4개 모델에서 감소했고 R50에서는 0.7958에서 1.0085로 증가했다.

**S7.** Displacement Variance의 분산 순위 상관은 Direct 및 Local과 비교해 각각 44승 0무 1패였다. RMS에서는 각각 23승 0무 22패와 22승 0무 23패였다. 주 평가 대상에 따른 차이를 함께 해석한다.

**S8.** 제안 방법의 분산 순위 상관은 Clean Variance 대비 39승 1무 5패, Mean Covariance 대비 34승 4무 7패였다. Mean Covariance 대비 RMS는 31승 3무 11패, AUROC 상대 저하는 29승 3무 13패였다. 분산 Top-3의 총 일치 수는 Mean Covariance 86/135, Displacement Variance 85/135로 한 건 차이였다. 전체 순위의 개선과 상위 세 소견의 일치도를 구분한다.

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
