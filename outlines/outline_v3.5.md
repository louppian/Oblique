# Corruption Geometry and Decision Boundaries: Assessing Zero-Shot Sensitivity in Chest X-Ray Vision-Language Models

## Abstract

흉부 X선 Vision-Language Model에서 동일한 영상 손상도 질환에 따라 서로 다른 판정 변화를 일으킨다. 이러한 차이를 이해하고 실제 손상 평가에 앞서 질환별 민감도를 측정하기 위해, 본 연구에서는 영상 손상이 임베딩 공간에서 형성하는 이동 방향에 주목한다.

먼저 원본 영상과 독립적으로 생성한 극한 입력을 이용하여 손상 유형별 임베딩의 집중도와 평균 방향을 추정한다. 이를 원본 이미지 분포 및 개별 영상과 결합하여 Global Plane과 Local Plane을 정의한다. 이후 긍정·부정 Prompt Ensemble이 형성하는 질환별 결정경계와 손상 평면 사이의 직교각을 이용하여 손상에 대한 마진 민감도를 분석한다. 실제 손상 경로의 비선형성은 평면 내부와 외부의 이동으로 분해하고, 직교각과 이탈각이 마진 변화에 미치는 관계를 유도한다.

마지막으로 손상 전 원본 영상과 독립적인 손상 기준 방향에서 계산한 기하학적 지표를 이용하여 질환별 손상 민감도의 상대적 순위를 평가한다. NIH ChestX-ray14에서 5개 의료 VLM과 9개 손상 경로를 평가했다. 14개 질환에 대한 Local Plane 점수와 관찰 민감도의 Spearman 상관 중앙값은 0.7011, 상위 3개 질환의 평균 일치율은 48.8889%였다. Contrast 증가와 감소에서 평면 이탈각이 가장 크고 순위 상관이 가장 낮았다.

**Keywords** Medical Vision-Language Models · Corruption Robustness · Zero-Shot Classification · Embedding Geometry · Decision Boundaries

---

# 1. Introduction

흉부 X선 한 장에 Gaussian noise를 적용한다고 하자. 손상 강도가 증가하면서 폐렴의 판정 점수는 크게 변하는 반면, 심비대의 판정 점수는 상대적으로 유지될 수 있다. 이번에는 동일한 영상의 해상도를 낮춰 보자. 앞서 Gaussian noise에 민감했던 질환이 해상도 감소에서도 동일한 민감도를 보일까?

같은 영상에서 판정이 유지된 질환도 마진이 변하는 정도는 서로 다를 수 있다. 본 연구에서는 판정이 뒤집히기 전부터 관찰할 수 있는 질환별 마진 변화에 주목한다.

의료 VLM의 Zero-shot 분류에서는 하나의 영상 임베딩을 여러 질환의 텍스트 표현과 비교한다. 따라서 동일한 영상 손상이 발생하면 모든 질환은 하나의 임베딩 이동을 공유한다. 이때 달라지는 것은 각 질환의 긍정·부정 프롬프트가 형성하는 결정경계의 방향이다.

반대로 질환을 고정하면 결정경계가 유지되는 동안 손상 종류에 따라 영상의 이동 방향이 달라질 수 있다.

이 두 관계를 함께 고려하면 영상 손상에 대한 질환별 민감도를 기하학적으로 설명할 수 있다.

대조학습으로 형성된 이미지와 텍스트 임베딩 사이의 Modality Gap은 두 모달리티의 상대적인 배치를 나타낸다. 기존 연구에서는 이러한 간격이 임베딩 교란에 대한 강건성과 어떤 관계를 갖는지 분석하였다. 또한 실제 영상 손상이 증가하면서 임베딩 분산이 감소하고 분류 성능이 저하되는 현상이 보고되었다.

여기서 한 가지 질문이 남는다.

**영상의 정보가 손실되면서 임베딩이 집중된다면, 그 임베딩은 어느 방향으로 집중되는가?**

Gaussian noise와 Uniform noise는 픽셀의 확률분포가 다르지만 공간적으로 독립적인 값을 갖는다. 반면 단색 영상에서는 모든 픽셀이 동일한 값을 공유하고, Grid에서는 주기적인 공간 구조가 유지된다.

이러한 차이가 인코더를 통과한 이후에도 서로 다른 임베딩 방향으로 나타난다면 손상 유형별로 영상의 예상 이동 방향을 정의할 수 있다.

예상 이동 방향을 미리 추정할 수 있다면 해당 방향과 질환별 결정경계의 관계를 실제 손상 이전에 평가하는 것도 가능해진다.

본 연구에서는 다음 세 가지 질문을 순서대로 다룬다.

1. **손상 방향성**  
   원본 영상과 독립적으로 생성한 손상 입력은 의료 VLM에서 유형별로 특정 임베딩 방향에 집중되는가?

2. **손상과 결정경계의 관계**  
   손상별 이동 평면과 질환별 결정경계의 기하학적 관계는 실제 영상 손상에 따른 마진 변화를 어떻게 설명하는가?

3. **손상 민감도의 사전 평가**  
   실제 손상 영상을 생성하기 전에 원본 영상과 손상 기준 방향만으로 질환별 민감도의 상대적 순위를 평가할 수 있는가?

## Contributions

- **Corruption-specific embedding directions.** 원본 영상과 독립적인 입력으로 손상 유형별 수렴 방향을 추정하고, 5개 의료 VLM에서 방향의 집중도와 상대적 배치를 분석한다.
- **Geometric relationship between corruptions and decision boundaries.** 손상별 Global·Local 평면을 정의하고, 질환 법선의 직교각과 실제 경로의 이탈각을 통해 마진 민감도를 설명한다.
- **Pre-corruption sensitivity assessment.** 고정된 의료 VLM에서 원본 영상과 손상 기준 방향을 이용하여 실제 손상에 따른 질환별 마진 민감도의 상대적 순위를 사전에 평가한다.

---

# 2. Related Work

## 2.1 Modality Gap and Robustness

대조학습 기반 VLM에서는 이미지와 텍스트 임베딩이 공통 공간에 투영되면서도 모달리티별로 구분된 분포를 형성한다. Liang et al.은 이러한 현상을 Modality Gap으로 설명하였다.

Chowers et al.은 Modality Gap 벡터와 각 모달리티의 아핀 부분공간 사이의 직교성을 분석하고, 이러한 구조가 임베딩 교란에 대한 강건성에 미치는 영향을 이론적으로 설명하였다.

Sato et al.은 Modality Gap을 보정하는 과정에서 클래스별 결정 마진이 서로 다르게 변화하며, 일부 텍스트 프로토타입으로 예측이 집중되는 Prediction-Level Hubness 현상을 분석하였다.

이러한 연구들은 모달리티의 평균적인 배치와 실제 판정 사이의 관계를 이해하는 근거를 제공한다. 본 연구에서는 여기에 실제 영상 손상이 형성하는 이동 방향과 개별 영상의 위치를 추가하여 질환별 민감도를 분석한다.

## 2.2 Corruption-Induced Embedding Changes

Bao et al.은 영상 손상이 증가하면서 클래스 내부 분산과 클래스 간 분산이 함께 감소하는 Embedding Variance Collapse를 관찰하였다. 또한 클래스 간 분산과 분류 정확도의 관계를 바탕으로 Test-Time Adaptation 방법인 Mint를 제안하였다.

분산의 감소는 서로 다른 영상의 표현이 얼마나 가까워지는지 나타낸다. 이때 분포가 집중되는 위치에 따라 각 질환의 텍스트 표현과 이루는 관계도 달라질 수 있다.

본 연구는 독립적인 극한 입력을 이용해 손상별 평균 방향을 추정하고, 동일한 수준의 집중도에서도 서로 다른 방향이 형성되는지 분석한다.

## 2.3 Decision Boundary Geometry in Zero-Shot Classification

Demirel et al.은 ID Feature의 평균을 기준으로 입력 Feature와 결정경계 위의 투영점 사이의 상대각을 정의하고 OOD 탐지에 활용하였다.

의료 VLM의 Zero-shot 분류에서는 긍정·부정 텍스트 표현의 차이를 이용하여 모델을 고정한 상태에서 각 질환의 결정경계를 구성할 수 있다.

본 연구에서는 이 결정경계의 법선을 손상별 이동 평면에 투영한다. 이를 통해 특정 손상의 영향을 크게 받는 질환과 상대적으로 작은 영향을 받는 질환을 구분하고자 한다.

기존 연구는 모달리티의 배치와 교란 강건성, 실제 영상 손상에 따른 분산 감소, 결정경계에 대한 입력의 위치를 각각 다뤘다. 이 세 관점을 연결하려면 손상에 따라 영상이 어디로 이동하며 그 이동이 각 질환의 법선에 얼마나 투영되는지 살펴봐야 한다. 본 연구에서는 독립 입력으로 예상 이동 평면을 먼저 구성하고 실제 손상 경로를 이용해 그 설명력을 평가한다.

# 3. Method

**Figure 1. Overview of corruption geometry**

![Figure 1](../code/main_v3/figure/v3.5_figure1.png)

(A) 단위 초구를 3차원에서 예시했다. Global 평면과 초구의 교선은 대원(파란색), 표본별 아핀 평면과 초구의 교선은 일반적으로 소원(녹색)이다. 검은 파선은 두 평면의 공통 축이고 주황색 점선은 $u_i$와 $b_c$를 잇는 현이다. (B) 단위 질환 법선의 평면 투영 길이는 $\cos\phi_d$다. (C) 왼쪽의 파란 점은 손상 단계별 단위 임베딩의 투영 예시다. 현재 단계까지의 변위 $\Delta u$와 예상 수렴점까지의 현을 구분했다. 오른쪽은 같은 변위를 평면 안팎으로 분해한 도식이다. (D) 실제 손상 경로를 관찰하기 전에 영상별 투영 길이의 RMS로 질환 순위를 구한다.

## 3.1 From Modality Gap to Zero-Shot Decision Boundaries

### 3.1.1 Modality Gap and Contrastive Learning

하나의 모델에서 원본 이미지와 텍스트의 평균 간격은 고정되어 있다. 그러나 동일한 영상의 Zero-shot 판정은 질환에 따라 서로 다르게 변화한다.

이 차이를 이해하기 위해 먼저 대조학습에서 영상과 텍스트의 상대적인 위치가 어떻게 사용되는지 살펴본다.

단위 이미지 임베딩과 텍스트 임베딩을 각각 $u_i,t_j$라고 하자.

$$
u_i=\frac{f_I(X_i)}{\|f_I(X_i)\|},
\qquad
t_j=\frac{f_T(T_j)}{\|f_T(T_j)\|}
$$

각 모달리티의 평균과 Modality Gap은 다음과 같다.

$$
\mu_I=\frac1N\sum_i u_i,
\qquad
\mu_T=\frac1M\sum_j t_j
$$

$$
G=\|\mu_I-\mu_T\|
$$

평균 길이를 $R_I=\|\mu_I\|,\ R_T=\|\mu_T\|$, 두 평균 방향 사이의 각도를 $\theta_{IT}$라 두면 코사인 법칙에 의해

$$
G^2=(R_I-R_T)^2+2R_IR_T(1-\cos\theta_{IT}).
$$

첫 항은 두 분포의 집중도 차이를 나타내며, 둘째 항은 집중도에 따라 가중된 방향 차이를 나타낸다. 손상 후에도 같은 분해를 적용하면 이미지 임베딩의 집중도가 비슷한 두 손상이 평균 방향에 따라 서로 다른 간격을 형성할 수 있다. 한편 고정된 영상·텍스트 집합에서 $G$는 모든 질환이 공유하는 하나의 값이다. 질환별 판정이 달라지는 이유를 살펴보기 위해 텍스트 후보 간 점수 차이를 고려한다.

InfoNCE에서 영상 $i$에 대응하는 텍스트를 찾는 손실은 다음과 같이 표현할 수 있다.

$$
\begin{aligned}
\mathcal L_i^{I\rightarrow T}
&=
-\log
\frac{\exp(u_i^\top t_i/\tau)}
{\sum_j\exp(u_i^\top t_j/\tau)}
\\
&=
\log\sum_j
\exp\left(
\frac{u_i^\top(t_j-t_i)}{\tau}
\right).
\end{aligned}
$$

영상이 여러 텍스트 후보를 구분하는 과정에서 각 후보의 상대적인 위치는 텍스트 차벡터에 대한 영상의 투영으로 표현된다.

이러한 상대적인 유사도 비교는 Zero-shot 질환 판정에서도 동일하게 사용된다.

### 3.1.2 Prompt Ensemble and Decision Boundaries

하나의 질환을 여러 문장으로 표현하면 개별 프롬프트의 표현에 따라 유사도가 달라질 수 있다.

긍정과 부정 문장의 점수 차이를 평균하여 질환별 판정 방향을 구성한다.

프롬프트 쌍의 수를 $K=10$, 손상 종점의 단계 번호를 $T=20$으로 둔다. 질환 $d$에 대한 긍정·부정 프롬프트의 단위 임베딩을 $t_{d,\ell}^{+},t_{d,\ell}^{-}$라고 하자.

$$
w_d=
\frac1K\sum_{\ell=1}^{K}
\left(t_{d,\ell}^{+}-t_{d,\ell}^{-}\right)
$$

질환별 판정 마진은

$$
m_d(u_i)=u_i^\top w_d
$$

이며 결정경계는

$$
\mathcal H_d=
\{u:u^\top w_d=0\}
$$

로 주어진다.

여기서 $w_d$는 결정경계의 법선이다. 마진이 양수이면 긍정으로 판정한다.

모든 텍스트 임베딩에 동일한 평행이동 $s$를 적용하면 재정규화 전 좌표에서 다음 관계가 성립한다.

$$
(t_{d,\ell}^{+}+s)
-
(t_{d,\ell}^{-}+s)
=
t_{d,\ell}^{+}-t_{d,\ell}^{-}
$$

공통 이동은 Modality Gap을 변화시킬 수 있지만 질환별 차벡터에서는 상쇄된다.

이제 텍스트를 고정하고 영상에 손상을 적용한다.

$$
\Delta u_i=u_i'-u_i
$$

$$
\boxed{
\Delta m_{i,d}
=
\Delta u_i^\top w_d
}
$$

영상이 크게 이동하더라도 결정경계와 평행하게 이동하면 마진은 유지된다. 반대로 작은 이동이라도 법선 방향을 향하면 마진에 직접적인 변화가 발생한다.

따라서 질환별 손상 민감도를 이해하기 위해서는 각 질환의 결정경계와 함께 영상 손상이 만드는 이동 방향을 알아야 한다.

---

## 3.2 Corruption-Specific Reference Directions

### 3.2.1 Independent Reference Inputs

실제 영상을 손상시켜 얻은 임베딩에는 원본 영상의 해부학적 정보와 손상 자체의 특성이 함께 반영된다.

손상 자체가 형성하는 방향을 추정하기 위해 원본 영상과 독립적으로 극한 입력을 생성한다.

손상 기준 $c$에 대해 독립적으로 생성한 입력을 $Z_{j,c}$라 하고, 단위 이미지 인코더를 $f$라고 하자.

$$
u_{j,c}=f(Z_{j,c})
$$

$$
\mu_c=
\frac{1}{N_c}\sum_{j=1}^{N_c}u_{j,c}
$$

손상 입력의 집중도와 평균 방향은 다음과 같다.

$$
\boxed{
\bar R_c=\|\mu_c\|,
\qquad
b_c=\frac{\mu_c}{\|\mu_c\|}
}
$$

$\bar R_c$는 서로 다른 입력이 평균 방향에 얼마나 집중되는지를 나타내며, $b_c$는 집중되는 방향을 나타낸다.

동일한 유형에서 생성한 서로 다른 노이즈 영상들이 유사한 임베딩을 형성한다면 그 평균 방향을 해당 손상의 기준 방향으로 사용할 수 있다.

### 3.2.2 Concentration and Directional Separation

두 노이즈 유형의 임베딩이 각각 높은 집중도를 갖는다고 하자. 이러한 집중 현상이 두 유형에서 동일한 위치에 나타나는지는 별도로 확인해야 한다.

이를 위해 분포 내부의 분산과 분포 사이의 방향각을 구분한다.

단위 임베딩에서 전체 분산은

$$
\begin{aligned}
V_c
&=\frac1{N_c}
\sum_j\|u_{j,c}-\mu_c\|^2\\
&=1-\bar R_c^2
\end{aligned}
$$

로 표현된다.

두 손상 기준 방향 사이의 각도는

$$
\theta_{c,c'}
=
\arccos(b_c^\top b_{c'})
$$

이다.

Gaussian과 Uniform은 서로 다른 확률분포를 사용하지만 각 픽셀을 독립적으로 생성한다. Solid gray는 영상 전체에서 동일한 밝기를 공유하고 Grid는 주기적인 공간 구조를 형성한다.

이러한 입력이 유사한 집중도를 가지면서도 서로 다른 방향에 위치한다면, 손상별로 구분된 기준 방향을 이용하여 영상의 이동을 기술할 수 있다.

### 3.2.3 Expected Convergence Directions

독립적인 극한 입력에서 추정한 방향이 실제 영상의 손상 과정에서도 나타나는지 확인한다.

손상 경로 $a$와 단계 $k$에서 영상 $i$의 단위 임베딩을 다음과 같이 정의한다.

$$
u_{i,k}^{a}=f(C_{a,k}(X_i))
$$

$$
\mu_{a,k}
=
\frac1N\sum_i u_{i,k}^{a}
$$

경로별로 미리 지정한 예상 수렴점 $b_{c(a)}$과 실제 평균 방향 사이의 각도는

$$
\theta_{a,k}
=
\arccos\left(
\frac{\mu_{a,k}^{\top}b_{c(a)}}
{\|\mu_{a,k}\|}
\right)
$$

이다.

실제 극한 입력과 가장 가까운 기준 방향도 함께 계산한다.

$$
c_{\mathrm{end}}(a)
=
\underset{c}{\arg\min}\;
\angle(\mu_{a,T},b_c)
$$

예상 수렴점과의 각도가 감소하면 해당 방향으로의 접근을 확인할 수 있다. 최근접 기준까지의 절대 각도는 실제 종점이 기준 방향에 얼마나 가까운지를 나타낸다.

그러나 두 영상이 같은 수렴점으로 이동하더라도 출발점이 다르면 각각의 이동 방향은 달라진다.

---

## 3.3 Global and Local Corruption Planes

각 영상의 원본 임베딩 $u_i$, 손상 단계별 임베딩 $u_{i,k}^a$, 독립 입력에서 추정한 기준 방향 $b_c$는 모두 단위 초구 $\mathbb S^{D-1}$ 위에 놓인다. 원본 평균 $\mu_I$는 일반적으로 초구 내부에 놓이며, 이를 단위화한 $r_I$는 초구 위의 방향이다.

두 단위 벡터 $u_i$와 $b_c$를 잇는 현의 변위 벡터는 $b_c-u_i$다. 이 현의 길이와 단위 초구 표면에서의 최단 측지선 거리는 각각

$$
d_{\mathrm{chord}}=\|b_c-u_i\|=2\sin\!\left(\frac{\theta}{2}\right),
\qquad d_{\mathbb S}=\theta=\arccos(u_i^\top b_c)
$$

로 주어진다. 여기서 $\theta$는 라디안 단위다. 실제 손상 경로는 인코더가 각 단계에서 생성한 점들의 열 $u_i,u_{i,1}^a,\ldots,u_{i,T}^a$로 관찰한다. 실제 종점 $u_{i,T}^a$와 예상 수렴점 $b_c$의 일치 정도는 손상에 따라 달라진다.

### 3.3.1 Global Plane

동일한 손상을 여러 영상에 적용하면 공통적인 손상 방향과 영상별로 달라지는 이동이 함께 나타난다.

먼저 원본 영상 분포 전체에서 공통적으로 정의되는 평면을 구성한다.

원본 이미지의 평균 방향을

$$
r_I=\frac{\mu_I}{\|\mu_I\|}
$$

라고 할 때, 손상 기준 $c$에 대한 Global Plane은

$$
\boxed{
P_c^G=\operatorname{span}(r_I,b_c)
}
$$

이다.

$r_I$와 $b_c$가 선형 독립이면 Global Plane은 원점을 지나는 2차원 평면이다. 단위 초구와의 교집합

$$
\mathcal C_c^G=P_c^G\cap\mathbb S^{D-1}
$$

은 대원이다. $r_I$와 $b_c$를 연결하는 최단 측지선은 이 대원의 짧은 호에 해당한다. 개별 원본 임베딩 $u_i$는 이 평면 밖에 놓일 수 있다.

하나의 손상 기준에 대해 모든 영상이 동일한 평면을 공유하므로 모델과 손상 유형에 따른 공통적인 기하학적 관계를 분석할 수 있다.

### 3.3.2 Local Plane

개별 영상은 원본 평균과 서로 다른 거리에 위치한다. 따라서 같은 손상 기준을 향하는 경우에도 개별 영상에서 시작되는 변위는 Global Plane을 벗어날 수 있다.

원본 영상, 원본 평균, 손상 기준 방향을 함께 포함하는 표본별 평면을 구성한다.

$$
\begin{aligned}
P_{i,c}^L
&=
\operatorname{span}
(u_i-\mu_I,\;u_i-b_c)\\
&=
\operatorname{span}
(u_i-\mu_I,\;b_c-\mu_I)
\end{aligned}
$$

실제 세 점을 지나는 아핀 평면은

$$
\mathcal A_{i,c}^L
=
\mu_I+P_{i,c}^L
$$

이다.

Global Plane과 Local Plane은 $b_c-\mu_I$를 공유한다. 원본 평균과 손상 기준을 연결하는 축은 유지되며 개별 영상의 위치에 따라 Local Plane이 달라진다.

이때 원본 평균의 길이는 공유 축의 방향에 영향을 주므로 Local Plane에서는 정규화 전 평균 $\mu_I$를 사용한다.

또한

$$
b_c-u_i\in P_{i,c}^L
$$

가 성립한다.

따라서 현의 양 끝점 $u_i,b_c$는 아핀 평면 $\mathcal A_{i,c}^L$ 위에 있고 현의 변위 벡터는 그 방향 공간 $P_{i,c}^L$에 속한다. 변위와 질환 법선의 직교 투영에는 이 방향 공간을 사용한다.

$$
\mathcal C_{i,c}^L=\mathcal A_{i,c}^L\cap\mathbb S^{D-1}
$$

세 점이 2차원 평면을 정할 때 이 교집합은 일반적으로 소원이다. 아핀 평면이 원점을 지나는 특수한 경우에는 대원이 된다. 소원 위의 두 점을 잇는 호는 일반적으로 초구의 최단 측지선과 다르다.

### 3.3.3 Nonlinear Corruption Trajectories

픽셀을 선형으로 혼합해도 인코더와 단위 정규화를 거친 임베딩은 초구 위에서 비선형 경로를 그릴 수 있다. 각 단계에서 원본과 현재 임베딩을 잇는 현의 변위를 분석한다. 이 변위는 두 점의 상대 위치를 나타내며 실제 중간 단계의 위치나 누적 경로 길이는 별도로 결정된다.

실제 이동이 사전에 정의한 평면을 얼마나 따르는지 확인하기 위해 각 단계의 변위를 평면 내부와 외부로 분해한다.

$$
\Delta u_{i,k}^{a}
=
u_{i,k}^{a}-u_i
$$

평면 $P$에 대한 직교 투영을 $\Pi_P$라고 하면

$$
\Delta u_\parallel
=
\Pi_P\Delta u
$$

$$
\Delta u_\perp
=
(I-\Pi_P)\Delta u
$$

로 표현할 수 있다.

전체 이동 에너지 중 평면 내부에 포함되는 비율은 다음과 같다.

$$
\boxed{
E_{a,c,k}^{P}
=
\frac{
\sum_i\|\Pi_{P_{i,c}}\Delta u_{i,k}^{a}\|^2
}{
\sum_i\|\Delta u_{i,k}^{a}\|^2
}
}
$$

Global 분석에서는 모든 영상에 공통 평면을 사용하고 Local 분석에서는 영상별 평면을 사용한다.

원본 영상과 예상 수렴점 사이를 이동하는 과정에서 경로가 평면 내부에서 휘어질 수도 있고 평면 밖으로 벗어날 수도 있다. 이때 $E^P$는 각 단계까지의 변위가 평면에 포함되는 정도를 측정한다.

종점과 중간 경로의 관계는 다음 두 기준을 비교하여 확인한다.

$$
c_P(a)
=
\underset{c}{\arg\max}
\frac1{|\mathcal K_a|}
\sum_{k\in\mathcal K_a}E_{a,c,k}^{P}
$$

여기서 $\mathcal K_a$는 전체 이동 에너지가 양수인 중간 단계의 집합이다.

종점에 가장 가까운 기준과 중간 이동을 가장 많이 포함하는 평면의 기준을 비교하면 손상별 예상 수렴 방향이 실제 경로를 어느 정도 설명하는지 확인할 수 있다.

---

## 3.4 Orthogonality and Margin Sensitivity

### 3.4.1 Disease-Specific Orthogonality

하나의 손상 경로가 영상별 평면에 충분히 포함된다고 가정하자. 이러한 이동이 각 질환의 판정에 미치는 영향은 어떻게 달라지는가?

질환별 결정경계의 법선을 손상 평면에 투영하여 평면 내부 이동에 대한 민감도를 측정한다.

정규화된 질환 법선은

$$
\hat w_d=\frac{w_d}{\|w_d\|}
$$

이다.

질환 법선과 Global Plane 사이의 직교각은

$$
\phi_{c,d}^{G}
=
\arccos
\|\Pi_{P_c^G}\hat w_d\|
$$

이며 Local Plane에 대해서는

$$
\boxed{
\phi_{i,c,d}^{L}
=
\arccos
\|\Pi_{P_{i,c}^{L}}\hat w_d\|
}
$$

로 정의한다.

평면 내부 이동에 의한 정규화 마진 변화는 다음 관계를 만족한다.

$$
\begin{aligned}
\frac{|\Delta m_\parallel|}{\|w_d\|}
&=
|\Delta u_\parallel^\top\hat w_d|\\
&\leq
\|\Delta u_\parallel\|\cos\phi
\end{aligned}
$$

이 상한은 평면 안에서 가능한 단위 변위에 대해 다음과 같은 의미를 갖는다.

$$
\boxed{\max_{v\in P,\ \|v\|=1}|v^\top\hat w_d|
=\|\Pi_P\hat w_d\|=\cos\phi}
$$

투영된 법선이 0이 아닌 경우 그 방향 또는 반대 방향으로 단위 벡터를 잡으면 등호가 성립한다. 따라서 $\cos\phi$는 평면 안에서 단위 변위당 가능한 최대 정규화 마진 변화량이다. 실제 평면 내부 변위와 투영된 법선이 모두 0이 아닐 때 두 벡터 사이의 각도를 $\omega$라 두면

$$
\frac{\Delta m_\parallel}{\|w_d\|}
=\|\Delta u_\parallel\|\cos\phi\cos\omega.
$$

같은 평면에서 같은 거리만큼 이동해도 이동 방향에 따라 실제 변화량은 달라진다.

직교각이 90°에 가까워지면 질환 법선의 평면 내부 투영이 작아진다. 따라서 해당 평면 안에서 발생하는 영상 이동이 질환 마진에 미치는 영향도 제한된다.

완전히 직교하는 경우에는

$$
\phi=90^\circ
\quad\Longrightarrow\quad
\Delta m_\parallel=0
$$

이 성립한다.

같은 손상에서 두 질환의 직교각이 다르다면 동일한 영상 이동에 대해서도 서로 다른 마진 민감도가 나타날 수 있다.

### 3.4.2 Off-Plane Motion and Margin Changes

직교각이 큰 질환도 실제 손상 과정에서 마진이 크게 변할 수 있다. 앞서 정의한 평면 밖으로 영상이 이동하면 질환 법선의 외부 성분이 마진 변화에 기여하기 때문이다.

이를 분석하기 위해 실제 마진 변화의 내부 성분과 외부 성분을 분리한다.

$$
\Delta m_d
=
\underbrace{\Delta u_\parallel^\top w_d}
_{\text{In-plane contribution}}
+
\underbrace{\Delta u_\perp^\top w_d}
_{\text{Off-plane contribution}}
$$

각 성분에 Cauchy–Schwarz 부등식을 적용하면

$$
\frac{|\Delta m_d|}{\|w_d\|}
\leq
\|\Delta u_\parallel\|\cos\phi
+
\|\Delta u_\perp\|\sin\phi
$$

를 얻는다.

원본에서 현재 단계까지 이동한 변위와 손상 평면 사이의 이탈각을

$$
\eta
=
\operatorname{atan2}
\left(
\|\Delta u_\perp\|,
\|\Delta u_\parallel\|
\right)
$$

로 정의한다.

그러면 위 관계는 다음과 같이 정리된다.

$$
\boxed{
\frac{|\Delta m_d|}{\|w_d\|}
\leq
\|\Delta u\|\cos(\phi-\eta)
\leq
\|\Delta u\|
}
$$

이 표현은 세 가지 요소를 구분한다.

| 요소 | 의미 | 계산 시점 |
|---|---|---|
| $\|\Delta u\|$ | 실제 임베딩 이동량 | 손상 후 |
| $\phi$ | 질환 법선과 손상 평면의 직교각 | **손상 전** |
| $\eta$ | 실제 이동의 평면 이탈각 | 손상 후 |

이동량과 이탈각을 고정하면 상한은 $\phi=\eta$일 때 최대가 된다. 직교각이 커질 때 $\phi<\eta$ 구간에서는 상한이 증가하고 $\phi>\eta$ 구간에서는 감소한다. 특히 평면 내부에서만 이동하면 $\eta=0$이므로 직교각이 클수록 상한이 작아진다. 변위가 0인 영상은 마진 변화량을 0으로 두고 이탈각 평균에서 제외한다.

또한 두 성분이 서로 반대 부호로 마진에 기여하면 실제 변화량은 각각의 절댓값을 더한 상한보다 작아질 수 있다.

여기서 세 요소 중 직교각은 실제 손상 영상을 생성하기 전에 계산할 수 있다. 이 특성을 이용하여 손상별 질환 민감도를 사전에 평가한다.

---

## 3.5 Pre-Corruption Sensitivity Assessment

### 3.5.1 Estimating Disease Sensitivity Before Corruption

모델의 손상 민감도를 평가하려면 일반적으로 여러 손상 유형과 강도에 대해 영상을 생성하고 반복적으로 추론해야 한다.

손상 기준 방향과 질환별 결정경계의 관계가 실제 마진 변화와 일관된 관계를 갖는다면, 이러한 정보를 이용하여 우선적으로 검증할 질환의 순위를 추정할 수 있다.

Global Plane에서 질환별 민감도 점수를 다음과 같이 정의한다.

$$
S_{c,d}^{G}
=
\cos\phi_{c,d}^{G}
$$

Local Plane에서는 실제 마진 변화량과 동일하게 영상별 값을 제곱평균제곱근(RMS)으로 집계한다.

$$
\boxed{
S_{c,d}^{L}
=
\sqrt{\frac1N\sum_{i=1}^{N}
\cos^2\phi_{i,c,d}^{L}}
}
$$

영상별 변위를 각 Local Plane 안에서 독립적으로 선택하고 이동 길이를 공통 상한 $\epsilon$으로 제한하면 다음 등식이 성립한다.

$$
\boxed{
\max_{\substack{\forall i:\ \Delta u_i\in P_{i,c}^{L}\\\|\Delta u_i\|\leq\epsilon}}
\sqrt{\frac1N\sum_i(\Delta u_i^\top\hat w_d)^2}
=\epsilon S_{c,d}^{L}
}
$$

각 표본의 투영 법선을 따라 길이 $\epsilon$만큼 이동하면 개별 상한에 동시에 도달한다. 투영이 0인 표본은 허용된 모든 변위에서 기여가 0이다. 이 최대값은 방향 공간과 변위 길이만으로 정의된다. 실제 임베딩에는 단위 초구와 손상 생성식의 제약이 추가된다. 예를 들어 미분 가능한 단위 경로 $u(t)$에서는 $u(t)^\top\dot u(t)=0$이므로 순간 속도는 해당 위치의 접공간에 속한다. 반면 유한 변위 $\Delta u=u'-u$는 $u^\top\Delta u=-\|\Delta u\|^2/2$를 만족한다.

Local Plane의 두 기저를 다음과 같이 직교정규화한다.

$$
e_i=\frac{u_i-\mu_I}{\|u_i-\mu_I\|},\qquad
g_{i,c}=\frac{(I-e_ie_i^\top)(b_c-\mu_I)}{\|(I-e_ie_i^\top)(b_c-\mu_I)\|}.
$$

직교 투영의 제곱 길이는 두 기저 방향에 대한 투영의 제곱합이므로

$$
(S_{c,d}^{L})^2
=\frac1N\sum_i(e_i^\top\hat w_d)^2
+\frac1N\sum_i(g_{i,c}^\top\hat w_d)^2.
$$

첫 항은 같은 모델과 영상 집합에서 모든 손상에 공통이다. 둘째 항은 손상 기준에 따라 달라지며 원본 평균과 각 영상의 위치도 반영한다.

이 점수는 영상별 평면에서 가능한 단위 변위당 최대 민감도의 RMS다. 실제 이동량, 평면 안의 정렬 정도, 평면 밖의 기여는 손상 경로에 따라 달라진다. 이들 요인이 달라져도 최대 민감도가 큰 질환에서 실제 마진 변화가 큰지 순위 비교로 검증한다.

따라서 모델과 손상 기준을 고정하고 $S_{c,d}^{L}$이 큰 순서대로 질환의 예상 민감도 순위를 구성한다.

사전 평가에 필요한 입력은 다음과 같다.

- 원본 영상의 단위 임베딩
- 원본 이미지 평균
- 독립적으로 생성한 손상 기준 방향
- 질환별 긍정·부정 Prompt Ensemble

각 모델에서 위 정보를 한 번 계산하고 손상 기준별로 질환 순위를 산출한다. 모델당 7개 순위를 9개 경로에서 평가한다. Salt-and-pepper와 Contrast 증가는 같은 순위를 공유하며 Downscaling과 Contrast 감소도 같은 순위를 공유한다.

### 3.5.2 Observed Margin Sensitivity

사전에 추정한 질환별 순위가 실제 손상 이후의 민감도와 어느 정도 일치하는지 확인한다.

질환 차벡터의 길이에 따른 영향을 제거하기 위해 마진 변화량을 정규화한다.

$$
D_{a,k,d}
=
\sqrt{
\frac1N\sum_i
\left[
(u_{i,k}^{a}-u_i)^\top\hat w_d
\right]^2
}
$$

중간 손상 단계 전체의 평균 민감도는

$$
\boxed{
D_{a,d}
=
\frac1{T-1}
\sum_{k=1}^{T-1}D_{a,k,d}
}
$$

로 정의한다.

중간 단계에 대한 평균을 사용하면 극한 입력에 해당하는 종점의 영향과 실제 손상 과정의 민감도를 구분할 수 있다.

### 3.5.3 Ranking Agreement

각 손상 경로에서 사전에 추정한 질환별 민감도와 실제 마진 변화량의 순위 일치도를 측정한다.

$$
\rho_a
=
\operatorname{Spearman}_d
\left(
S_{c(a),d}^{L},D_{a,d}
\right)
$$

실제 평가에서는 민감도가 높은 질환을 우선적으로 식별하는 것이 중요하므로 상위 질환의 일치율도 측정한다.

$$
\operatorname{Overlap@3}
=
\frac{
|\operatorname{Top3}(S)\cap
\operatorname{Top3}(D)|
}{3}
$$

전체 순위 상관은 질환 간 상대적인 민감도 관계를 평가하고, 상위 3개 질환의 일치율은 실제로 우선 검증할 질환을 얼마나 정확하게 선정할 수 있는지를 평가한다.

---

# 4. Experiments

## 4.1 Model Selection and Zero-Shot Evaluation

제안한 기하학적 관계가 서로 다른 의료 VLM에서도 공통적으로 나타나는지 확인하기 위해 5개 모델을 선정한다.

모든 모델은 흉부 X선과 텍스트의 전역 표현을 공통 임베딩 공간에 정렬하는 InfoNCE 기반 대조학습을 포함한다. 따라서 긍정·부정 텍스트를 이용하여 질환별 결정경계를 고정하고 영상 손상에 따른 이동을 독립적으로 분석할 수 있다.

| 모델 | Image Encoder | Text Encoder | 비교 목적 |
|---|---|---|---|
| CheXzero | ViT-B/32 | CLIP Transformer | 전역 대조학습 |
| BioViL | ResNet-50 | CXR-BERT | 의료 특화 텍스트 표현 |
| BioViL-T | ResNet-50 + Transformer | CXR-BERT | 시간 정보 및 지역 정렬을 포함한 모델 |
| CXR-CLIP-R50 | ResNet-50 | BioClinicalBERT | CNN 기반 표현 |
| CXR-CLIP-SwinT | Swin-Tiny | BioClinicalBERT | 동일 계열의 Transformer 기반 표현 |

BioViL과 BioViL-T의 비교를 통해 동일 계열 모델에서 표현 구조가 달라지는 양상을 살펴본다. CXR-CLIP 두 모델은 공통적인 학습 프레임워크에서 서로 다른 이미지 인코더를 사용하는 경우를 비교한다.

모델별 전처리와 학습 조건의 차이를 포함하여 각 모델의 전체 표현 공간에서 관찰되는 기하학적 관계를 분석한다.

### Evaluation Dataset

| 항목 | 설정 |
|---|---|
| Dataset | NIH ChestX-ray14 |
| Evaluation split | Official test |
| Images | 25,596 |
| Diseases | 14 |
| Additional label | No Finding |
| Positive prompts | 항목별 10개 |
| Negative prompts | 항목별 10개 |
| Total prompts | 300 |
| Model parameters | Frozen |

동일 영상과 동일 프롬프트 문구를 모든 모델에 사용한다. 모델별로 질환 차벡터를 한 번 계산한 뒤 모든 손상 경로와 단계에서 고정한다.

Figure 4·5와 Table 2·3에서는 14개 질환을 비교한다. No Finding을 포함한 15개 항목의 직교각 상관은 보조 결과로 보존한다.

---

## 4.2 Independent Corruption Reference Inputs

손상 유형의 특성과 원본 영상의 영향을 분리하기 위해 NIH 영상의 픽셀, 밝기 및 라벨과 독립적인 입력을 생성한다.

### Table A. Independent reference inputs

| 분류 | 기준 입력 | 생성식 | 표본 수 |
|---|---|---|---:|
| 연속 노이즈 | Gaussian | $\operatorname{clip}(\mathcal N(0.5,1/12),0,1)$ | 1,000 |
| 연속 노이즈 | Uniform | $\mathcal U(0,1)$ | 1,000 |
| 이진 영상 | Salt-and-pepper | $\operatorname{Bernoulli}(0.5)$ | 1,000 |
| 주기적 영상 | Grid | $P(x,y)=\frac12+\frac14[\cos(2\pi x/32+\psi_x)+\cos(2\pi y/32+\psi_y)]$, $\psi_x,\psi_y\overset{\mathrm{iid}}{\sim}\mathcal U(0,2\pi)$ | 1,000 |
| 단색 영상 | Solid gray | $c\mathbf1,\ c=j/255$ | 1,000 |
| 단색 영상 | White | $\mathbf1$ | 1 |
| 단색 영상 | Black | $\mathbf0$ | 1 |

Solid gray의 $j$는 0부터 255까지 정수에서 균등 복원추출한다.



- 생성 해상도 1024×1024
- 기준 입력 Seed 0
- 모델 간 동일 입력 사용
- 모델별 입력 크기 및 정규화 적용
- 전역 Projection 이후 L2 정규화

Solid gray는 전체 밝기 분포의 평균 방향을 나타내며 White와 Black은 해당 단색 입력 집합의 양 끝점을 나타낸다.

---

## 4.3 Corruption Paths and Expected Endpoints

극한 입력의 구조적 특성을 바탕으로 9개 손상 경로를 7개 예상 수렴점에 대응시킨다.

### Table B. Corruption paths and expected convergence directions

| 분류 | 손상 | 생성식 | 극한 입력 | 예상 수렴점 |
|---|---|---|---|---|
| 연속 노이즈 | Gaussian | $(1-\lambda)X+\lambda G$ | 가우시안 노이즈 | Gaussian |
| 연속 노이즈 | Uniform | $(1-\lambda)X+\lambda U$ | 균등 노이즈 | Uniform |
| 이진 영상 | Salt-and-pepper | $(1-M_\lambda)X+M_\lambda B$ | 무작위 이진 영상 | Salt-and-pepper |
| 이진 영상 | Contrast 증가 | $C(\alpha(X-\bar X)+\bar X)$ | 원본 구조 기반 흑백 패턴 | Salt-and-pepper |
| 주기적 영상 | Grid | $(1-\lambda)X+\lambda P$ | 주기적 격자 | Grid |
| 단색 영상 | Downscaling | $R_S(R_s(X))$ | 1×1 축소 밝기의 단색 | Solid gray |
| 단색 영상 | Contrast 감소 | $(1-\lambda)(X-\bar X)+\bar X$ | 평균 밝기의 단색 | Solid gray |
| 단색 영상 | Brightness 증가 | $C(X+\lambda)$ | 백색 | White |
| 단색 영상 | Brightness 감소 | $C(X-\lambda)$ | 흑색 | Black |

$C$는 픽셀값을 $[0,1]$ 범위로 제한하는 함수이며, $R_s$는 Lanczos 리사이즈를 의미한다.

Salt-and-pepper에서는 이진 영상 $B$와 독립적인 균등 난수 영상 $A$를 생성하여 다음 마스크를 사용한다.

$$
M_\lambda=\mathbf1[A<\lambda]
$$

Contrast 증가는 영상 평균을 기준으로 픽셀값을 양극화한다. 평균과 동일한 픽셀은 원래 값을 유지하며 나머지 픽셀의 흑백 배치는 원본 구조에서 결정된다.

Downscaling과 Contrast 감소는 각각 축소된 밝기와 원본 평균 밝기를 유지한다.

이 세 경로를 통해 극한 입력의 형태가 유사할 때 원본 영상에서 유래하는 공간 구조와 밝기 분포가 예상 수렴점 및 실제 이동 경로에 미치는 영향을 확인한다.

---

## 4.4 Corruption Levels

각 손상 경로는 원본과 중간 19단계, 극한 입력으로 구성한다.

$$
k=0,1,\ldots,20
$$

일반적인 혼합 및 밝기 손상 강도는

$$
\lambda_k=\frac{k}{20}
$$

로 설정한다.

Contrast 증가에서는

$$
\alpha_k=\frac{20}{20-k}
$$

를 사용하고 종점에서는 $\alpha\rightarrow\infty$에 해당하는 픽셀별 극한값을 적용한다.

Downscaling의 해상도는 다음과 같다.

$$
\begin{aligned}
s_k\in\{&
1024,768,640,512,480,448,384,\\
&320,256,224,192,160,128,96,64,\\
&32,16,8,4,2,1\}
\end{aligned}
$$

각 해상도는 원본에서 직접 축소한 후 모델 입력 크기로 변환한다.

평가용 난수 Seed는 1이며 영상별 난수와 위상을 손상 단계와 모델 사이에 공유한다.

단계 번호는 각 경로 내부의 손상 순서를 의미하며, 경로별 강도 변수와 극한 입력의 의미를 구분하여 해석한다.

---

## 4.5 Evaluation Protocol

### 4.5.1 Corruption Direction and Trajectory Analysis

각 기준 입력의 집중도와 평균 방향에 대한 개별 표본의 평균 각도 및 95백분위 각도를 측정한다.

7개 기준 방향 사이의 각도와 실제 손상 단계별 평균 방향각은 원본 고차원 임베딩 공간에서 계산한다.

원본과 7개 기준 입력의 평균을 각각 단위화하고 이 8개 방향의 중심을 뺀 뒤 SVD로 모델별 PCA 축을 구한다. 설명 분산 비율은 특잇값 제곱의 전체 합에 대한 각 성분의 비율이다. 각 단계의 평균 방향에도 같은 중심과 축을 적용한다.

### 4.5.2 Orthogonality and Margin Contribution

각 모델과 손상 기준에 대해 Global·Local 직교각과 투영 비율을 계산한다.

실제 손상 단계에서 평면 내부 이동 에너지, 이탈각, 평면 안팎의 마진 변화량을 측정한다.

평면별 정규화 마진 기여는 다음과 같다.

$$
D_\parallel
=
\sqrt{
\frac1N\sum_i
(\Delta u_{i,\parallel}^\top\hat w_d)^2
}
$$

$$
D_\perp
=
\sqrt{
\frac1N\sum_i
(\Delta u_{i,\perp}^\top\hat w_d)^2
}
$$

기존 CSV의 inside_rms, outside_rms, total_rms를 각각 $\|w_d\|$로 나눈다. 단계별 정규화 마진 변화의 두 성분을 $p_i,q_i$라 두면

$$
D_{a,k,d}^2-D_\parallel^2-D_\perp^2=2\mathbb E_i[p_iq_i].
$$

교차항이 양수이면 평균적으로 두 성분이 서로 강화되고 음수이면 상쇄된다. 이 값은 각 단계와 항목에서 계산한 뒤 집계한다.

두 성분의 마진 기여를 실제 전체 마진 변화와 함께 비교하여 직교각이 설명하는 범위와 평면 외부 이동의 영향을 분석한다.

### 4.5.3 Comparison of Pre-Corruption Assessment Methods

Local Geometry를 이용한 사전 평가가 제공하는 정보를 확인하기 위해 원본 영상과 독립 기준 방향으로 계산할 수 있는 방법들을 비교한다.

각 모델의 질환별 단위 법선을 $\hat w_d$라고 한다.

3.1절의 판정 마진을 법선 길이로 나눈 정규화 마진을 $\hat m_d(u)=m_d(u)/\|w_d\|=u^\top\hat w_d$로 쓴다. 절댓값 $\lvert\hat m_d(u)\rvert$는 임베딩 공간에서 점 $u$와 결정 초평면 $\mathcal H_d$ 사이의 유클리드 거리다.

| 평가 방법 | 민감도 점수 | 기하학적 의미 |
|---|---|---|
| Clean Margin | $\operatorname{RMS}_i(u_i^\top\hat w_d)$ | 원본 영상에서 결정 초평면까지 거리의 RMS |
| Reference Projection | $\lvert b_c^\top\hat w_d\rvert$ | 예상 수렴점에서 결정 초평면까지의 거리 |
| Direct Displacement | $\operatorname{RMS}_i((b_c-u_i)^\top\hat w_d)$ | 각 영상이 예상 수렴점에 도달했을 때 정규화 마진 변화의 RMS |
| Global Plane | $\cos\phi_{c,d}^{G}$ | 공통 평면 내 단위 변위에 대한 최대 절대 정규화 마진 변화 |
| **Local Plane** | $\operatorname{RMS}_i(\cos\phi_{i,c,d}^{L})$ | 영상별 평면 내 단위 변위에 대한 최대 절대 정규화 마진 변화의 RMS |

Direct Displacement는 모든 영상의 도착점을 $b_c$로 두고 출발점과의 마진 차이를 계산한다. 마진의 선형성에 의해

$$
\hat m_d(b_c)-\hat m_d(u_i)=(b_c-u_i)^\top\hat w_d.
$$

출발점과 도착점이 같으면 초구 위에서 어떤 경로를 거쳐도 최종 마진 변화는 같다. 이 식에서 $b_c-u_i$는 두 끝점의 차이를 나타내며 중간 경로의 형태는 자유롭다.

평가 대상 $D_{a,d}$는 실제 중간 19단계에서 원본 대비 정규화 마진 변화의 RMS를 구한 뒤 단계별로 평균한 값이다. 예상 수렴점에서의 마진 차이와 평면 내 단위 변위에 대한 최대 민감도 중 어느 지표가 관찰된 질환별 순위와 더 잘 일치하는지 비교한다.

### 4.5.4 Reference Direction Comparison

손상별로 독립적인 기준 방향을 도입하는 효과를 확인하기 위해 동일한 Local Plane 계산에 서로 다른 기준 방향을 적용한다.

| 조건 | 기준 방향 구성 |
|---|---|
| Gaussian Only | 모든 경로에 Gaussian 기준 사용 |
| Mismatched | 예상 기준을 제외한 나머지 여섯 기준의 평가 결과 평균 |
| Random | 각 모델의 임베딩 차원에서 균등하게 추출한 단위 방향 |
| **Matched** | 4.3절에서 사전에 지정한 예상 수렴점 |

Random은 NumPy SeedSequence의 seed 0에서 Table 1의 모델 순서로 독립 난수열을 배정한다. 모델별로 $z\sim\mathcal N(0,I_D)$를 100회 추출하여 $b_{\mathrm{rand}}=z/\|z\|$로 단위화한다. 같은 모델의 9개 경로에 동일한 100개 방향을 사용하고 각 경로에서 반복별 순위 지표의 평균과 표본 표준편차를 기록한다.

각 경로의 극한 입력 생성식에 따라 Table B의 대응을 고정한다. Mismatched에서는 기준별로 14개 질환의 순위를 구하고 Spearman 상관계수와 Overlap@3을 각각 계산한 뒤 여섯 결과를 지표별로 평균한다. Random도 추출한 방향별로 두 지표를 계산한다. Gaussian 경로에서 Gaussian Only와 Matched는 동일한 조건이다.

### 4.5.5 Statistical Analysis

모델별 9개 손상에 대해 질환 간 Spearman 상관계수와 양측 p값을 계산한다.

5.3.1에서는 Global 직교각 및 영상별 Local 직교각의 산술평균 $\bar\phi^L_{c,d}=N^{-1}\sum_i\phi^L_{i,c,d}$과 $D_{a,d}$의 상관을 각각 구한다. 5.3.2와 5.3.3에서는 3.5절의 RMS 점수를 사용한다. 평균 직교각과 투영 비율의 RMS는 질환 순위가 달라질 수 있으므로 두 분석을 구분한다. 사전 민감도 점수 비교에서는 높은 점수가 높은 민감도를 나타내도록 방향을 통일한다.

모델과 경로별 지표를 구한 뒤 Spearman 상관은 중앙값, Overlap@3은 산술평균으로 요약한다. 14개 질환에서 3개를 균등 무작위로 고르면 기대 일치율은 $3/14\approx21.4286\%$다. Table 2의 Chance는 무작위 순위의 기대값이다.

---

# 5. Results

## 5.1 Corruption-Specific Embedding Directions

### 5.1.1 Concentration of Independent Corruption Inputs

서로 다른 무작위 입력이 안정적인 기준 방향을 형성하는지 확인하기 위해 각 모델의 손상 유형별 집중도와 평균 방향에 대한 표본별 각도 분포를 비교한다.

**Figure 2. Corruption-specific reference directions**

![Figure 2](../code/main_v3/figure/v3.4_figure2.png)

(A) 모델별 평균 벡터 길이와 (B) 기준 방향 간 각도를 표시했다. R50과 SwinT는 CXR-CLIP의 두 모델이고, Gray는 Solid gray다. 전체 21개 조합은 Figure S1에 제시했다. 다섯 모델 모두에서 Solid gray의 집중도가 가장 낮았으며, Gaussian과 Uniform의 집중도는 모두 0.9900을 넘었다.

White와 Black은 단일 입력의 평균 방향으로 사용한다.

각 입력 유형에서 집중도가 얼마나 높은지 확인한 후, 유사한 집중도를 갖는 손상들이 동일한 방향에 위치하는지 비교한다.

### 5.1.2 Directional Separation across Corruption Types

손상 입력의 공간 구조와 픽셀 분포가 평균 방향의 상대적인 배치에 미치는 영향을 분석한다.



Gaussian과 Uniform의 평균 방향각은 5개 모델에서 0.5870°–8.7634°였다. Gaussian과 Salt-and-pepper의 각도는 4.6642°–47.2688°로 모델 간 차이가 컸다. 모든 모델에서 Gaussian과 Grid의 각도는 Gaussian과 Salt-and-pepper의 각도보다 컸다.

### 5.1.3 Convergence of Actual Corruption Trajectories

독립적으로 추정한 기준 방향이 실제 영상의 손상 과정에서 어느 정도 재현되는지 확인한다.

**Figure 3. Corruption trajectories and endpoints**

![Figure 3](../code/main_v3/figure/v3.4_figure3.png)

(A, B) CheXzero와 BioViL-T의 평균 방향 경로를 표시했다. 별은 원본 평균 방향, 빈 원은 기준 방향, 사각형은 실제 종점이다. 축의 설명 분산은 원본과 7개 기준 방향을 합친 8개 벡터에서 계산했다. (C) 각 모델의 고차원 종점과 예상 기준 사이의 각도(°)다. (D) BioViL-T에서 S&P와 Contrast 증가, Downscaling과 Contrast 감소를 각각 같은 색 계열로 표시했다. 화살표는 단계가 진행되는 방향이다. Down은 축소, C와 B는 대비와 밝기, +와 −는 증가와 감소를 뜻한다. 전체 모델의 경로와 단계별 고차원 각도는 Figure S2에 제시했다.

극한 입력이 독립 기준 입력과 같은 분포를 따르는 여섯 경로에서는 모든 모델에서 각도가 0.3513° 이하였다. 영상별 밝기를 유지하는 Downscaling과 Contrast 감소에서는 Solid gray와의 각도가 최대 10.9879°였다. 원본의 공간 구조를 유지하는 Contrast 증가에서는 Salt-and-pepper와의 각도가 모든 모델에서 41.9492° 이상이었다.

Solid gray를 공유하는 두 경로의 실제 종점이 서로 얼마나 가까운지도 확인했다. 모델별로 Downscaling과 Contrast 감소의 최종 평균 임베딩 사이의 각도 $\angle(\mu_{\mathrm{Down},T},\mu_{\mathrm{C-},T})$를 직접 계산했다. CheXzero에서 0.3506°, BioViL에서 1.1544°, BioViL-T에서 0.3484°, CXR-CLIP-R50에서 1.5479°, CXR-CLIP-SwinT에서 0.6814°였다. 두 종점이 가까운 이 경로들을 중심으로 중간 단계의 이동과 마진 변화를 비교했다.

---

## 5.2 Corruption Geometry and Decision Boundaries

### 5.2.1 Orthogonality of Disease Decision Boundaries

동일한 손상 기준이 주어졌을 때 각 질환의 결정경계가 손상 평면과 이루는 관계를 분석한다. Table 1은 7개 기준과 15개 항목에 대한 평균이며 Local에서는 영상별 각도와 투영 비율을 각각 산술평균한 후 집계한다.

**Table 1. Global and Local orthogonality**

| Model | Global (deg) | Local (deg) | Global proj. | Local proj. |
| --- | ---: | ---: | ---: | ---: |
| CheXzero | 85.0519 | 81.6151 | 0.0862 | 0.1454 |
| BioViL | 60.7806 | 58.5860 | 0.4723 | 0.5078 |
| BioViL-T | 68.1168 | 64.3487 | 0.3685 | 0.4210 |
| CXR-CLIP-R50 | 83.0851 | 81.0295 | 0.1203 | 0.1553 |
| CXR-CLIP-SwinT | 84.1452 | 81.5270 | 0.1019 | 0.1468 |

원본 평균을 이용한 Global Plane과 개별 영상의 위치를 반영한 Local Plane에서 질환 법선의 투영이 어떻게 달라지는지 비교한다.

### 5.2.2 Off-Plane Motion and Margin Contributions

사전에 정의한 손상 평면에서 실제 영상이 이동하는 정도와 각 이동 성분의 마진 기여를 분석한다.

**Figure 4. Off-plane motion and margin sensitivity**

![Figure 4](../code/main_v3/figure/v3.4_figure4.png)

(A, B) Global과 Local 평면의 내부 에너지 비율과 이탈각을 같은 손상별로 연결했다. (C) Local 투영 길이의 RMS와 관찰 민감도 사이의 14개 질환별 Spearman 상관을 구하고 5개 모델의 중앙값을 표시했다. (D, E) 내부·외부·전체 정규화 마진 RMS를 중간 19단계와 14개 질환에서 평균하고 5개 모델에 같은 가중치를 부여했다. 음영은 Contrast 경로다.

Contrast 증가와 감소에서 평면 내부 이동 비율이 가장 낮고 이탈각이 가장 컸다. Grid에서는 평면 내부 이동 비율과 순위 상관이 모두 가장 높았다. Downscaling은 모델별로 변위가 0인 한 단계를 제외한 18단계에서 에너지 비율과 이탈각을 계산했고, 마진 변화에는 중간 19단계를 모두 포함했다.

---

## 5.3 Pre-Corruption Assessment of Disease Sensitivity

### 5.3.1 Association between Orthogonality and Observed Sensitivity

손상 전 영상에서 계산한 질환별 직교각이 실제 손상 과정에서 관찰되는 마진 변화량과 어떤 관계를 갖는지 평가한다.

**Figure 5. Orthogonality and observed sensitivity**

![Figure 5](../code/main_v3/figure/v3.4_figure5.png)

(A) Global 직교각과 (B) 영상별 Local 직교각의 산술평균을 각각 관찰 민감도와 비교했다. 각 셀은 14개 질환의 Spearman 상관계수다. 양측 검정의 유의성은 $\ast$ p < 0.0500, $\ast\ast$ p < 0.0100, $\ast\ast\ast$ p < 0.0010으로 표시했다. 조건별 p값은 Table S1에 제시했다.

14개 질환에서 직교각과 관찰 민감도의 Spearman 상관 중앙값은 Global −0.2923, Local −0.6967이었다. 음의 상관은 각각 35/45개와 41/45개 조건에서 관찰됐으며, 이 중 양측 p < 0.0500을 만족한 조건은 각각 12개와 28개였다. 다중비교 보정은 적용하지 않았다.

Local에서는 Contrast를 제외한 35개 조건 모두 음의 상관을 보였다. 양의 상관 네 건은 BioViL-T와 CXR-CLIP-SwinT의 Contrast 증가·감소에서 관찰됐다(Table S1). No Finding을 포함한 15개 항목의 보조 분석에서는 42/45개 조건에서 음의 상관을 보였다.



### 5.3.2 Comparison with Alternative Assessment Methods

실제 손상에 민감한 질환을 사전에 식별하는 데 어떤 기하학적 정보가 유용한지 비교한다.

**Table 2. Pre-corruption ranking of disease sensitivity**

각 셀은 Spearman $\rho$의 중앙값과 Overlap@3의 평균을 나타낸다. 모델별로 9개 경로, Overall은 45개 모델·경로 조합을 집계한다.

| Method | CheXzero | BioViL | BioViL-T | CXR-CLIP-R50 | CXR-CLIP-SwinT | Overall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Clean Margin | 0.7407 / 59.2593% | 0.6571 / 51.8519% | 0.8242 / 70.3704% | 0.5473 / 11.1111% | 0.2396 / 14.8148% | 0.6440 / 41.4815% |
| Reference Projection | -0.1033 / 18.5185% | 0.3670 / 48.1481% | -0.0374 / 7.4074% | -0.0242 / 29.6296% | 0.3231 / 37.0370% | 0.1077 / 28.1481% |
| Direct Displacement | 0.8593 / 55.5556% | 0.6088 / 51.8519% | 0.8198 / 51.8519% | 0.6176 / 37.0370% | 0.4198 / 33.3333% | 0.6879 / 45.9259% |
| Global Plane | 0.0549 / 29.6296% | 0.6220 / 59.2593% | 0.4681 / 48.1481% | 0.0593 / 14.8148% | 0.3538 / 33.3333% | 0.2923 / 37.0370% |
| Local Plane | 0.9341 / 62.9630% | 0.5780 / 55.5556% | 0.7319 / 55.5556% | 0.5868 / 33.3333% | 0.4066 / 37.0370% | 0.7011 / 48.8889% |
| Chance | 0.0000 / 21.4286% | 0.0000 / 21.4286% | 0.0000 / 21.4286% | 0.0000 / 21.4286% | 0.0000 / 21.4286% | 0.0000 / 21.4286% |

Local Plane의 상관 중앙값과 평균 일치율은 0.7011과 48.8889%, Direct Displacement는 0.6879와 45.9259%였다. Local의 상관이 Direct보다 높은 조건은 26개, 같은 조건은 3개, 낮은 조건은 16개였다. 조건별 상관 차이의 중앙값은 0.0044였고, 상위 세 질환의 일치율은 35개 조건에서 같았다.

모델별 상관 중앙값은 CheXzero에서 Local Plane, BioViL과 BioViL-T에서 Clean Margin, 두 CXR-CLIP 모델에서 Direct Displacement가 가장 높았다.

### 5.3.3 Effect of Corruption-Specific Reference Directions

사전 평가에서 손상 유형에 대응하는 기준 방향이 갖는 역할을 확인한다.

**Table 3. Effect of reference direction selection**

각 셀에는 해당 경로에서 5개 모델의 Spearman 상관계수의 중앙값과 Overlap@3의 평균을 제시한다.

| Path | Gaussian Only | Mismatched | Random | Matched |
| --- | ---: | ---: | ---: | ---: |
| Gaussian | 0.5868 / 40.0000% | 0.4652 / 33.3333% | 0.5943 / 47.1333% | 0.5868 / 40.0000% |
| Uniform | 0.6000 / 46.6667% | 0.4784 / 37.7778% | 0.5943 / 45.0667% | 0.5912 / 46.6667% |
| S&P | 0.7538 / 46.6667% | 0.6110 / 46.6667% | 0.6990 / 44.2000% | 0.7495 / 53.3333% |
| Grid | 0.7099 / 53.3333% | 0.6410 / 48.8889% | 0.7484 / 48.2667% | 0.8374 / 66.6667% |
| Down | 0.3978 / 46.6667% | 0.4498 / 45.5556% | 0.5065 / 45.0667% | 0.7319 / 46.6667% |
| C+ | 0.3143 / 26.6667% | 0.3304 / 30.0000% | 0.4873 / 34.6667% | 0.3407 / 20.0000% |
| C− | 0.1912 / 26.6667% | 0.1136 / 30.0000% | 0.2213 / 28.8667% | 0.2967 / 33.3333% |
| B+ | 0.5209 / 53.3333% | 0.5355 / 54.4444% | 0.5642 / 41.8000% | 0.8198 / 73.3333% |
| B− | 0.8110 / 53.3333% | 0.7509 / 48.8889% | 0.6999 / 49.2000% | 0.7890 / 60.0000% |
| Overall | 0.6000 / 43.7037% | 0.4652 / 41.7284% | 0.5642 / 42.6963% | 0.7011 / 48.8889% |

Overall은 45개 조건의 집계다. Matched의 상관 중앙값은 0.7011, Random은 0.5642였다. Matched의 상관은 28개 조건에서 Random의 반복 평균보다 높았다. 평균 일치율은 각각 48.8889%와 42.6963%였으며 Matched가 앞선 조건은 20개였다.

Gaussian Only와 비교하면 Grid와 Brightness 증가에서 Matched의 두 지표가 모두 높았다. Downscaling에서는 상관 중앙값이 0.3978에서 0.7319로 증가했고 평균 일치율은 46.6667%로 같았다.
### 5.3.4 Sensitivity Rankings for Paths Sharing a Reference

같은 기준 방향을 사용하는 두 경로는 각 모델에서 동일한 사전 순위를 갖는다. 이 순위가 각 경로의 중간 19단계에서 관찰한 민감도 순위와 얼마나 일치하는지 비교했다. Table 3의 Matched 열에서 Salt-and-pepper와 Contrast 증가의 상관 중앙값은 각각 0.7495와 0.3407, 평균 일치율은 53.3333%와 20.0000%였다. Downscaling과 Contrast 감소의 상관 중앙값은 각각 0.7319와 0.2967, 평균 일치율은 46.6667%와 33.3333%였다.



Salt-and-pepper와 Contrast 증가는 예상 수렴점에 접근한 정도와 사전 순위의 일치도에서 모두 차이를 보였다. Downscaling과 Contrast 감소는 실제 종점 사이의 각도가 최대 1.5479°로 작았지만, 중간 단계의 Local 평면 내부 에너지 비율은 각각 30.4464%와 18.4259%였고 평균 이탈각은 61.0732°와 69.9719°였다. 두 경로 중 Downscaling에서 사전 순위와 관찰 순위가 더 잘 일치했다.

---

# 6. Discussion and Conclusion

## 6.1 From Embedding Concentration to Corruption Geometry

Gaussian과 Uniform은 픽셀 분포가 달라도 모든 모델에서 가까운 평균 방향을 형성했다. Salt-and-pepper는 같은 픽셀 독립성을 공유하지만 BioViL 계열에서는 Gaussian과의 방향 차이가 컸다. 입력의 공간 구조와 함께 픽셀값 분포에 대한 모델별 반응을 고려해야 한다.

## 6.2 From Corruption Geometry to Disease Sensitivity

Local Plane의 상관은 45개 조건 중 32개에서 Global Plane보다 높았다. 3.5.1의 분해에서 첫 항은 기준 방향을 바꿔도 유지된다. 무작위 단위 벡터 $b_r$의 기댓값이 0이므로 둘째 기저도 정규화 전에 다음 관계를 만족한다.

$$
\mathbb E_{b_r}[(I-e_ie_i^\top)(b_r-\mu_I)]=-(I-e_ie_i^\top)\mu_I.
$$

따라서 Random에도 개별 영상의 위치와 원본 평균의 정보가 남는다. 이 공통 구조는 Random에서 관찰된 순위 상관을 설명할 수 있는 한 요인이다.

Direct Displacement는 예상 수렴점에서의 마진 차이를, Local Plane은 해당 현을 포함하는 방향 공간에서의 최대 민감도를 요약한다. 두 점수의 상관 중앙값은 각각 0.6879와 0.7011이었다. 이 비교는 중간 단계의 질환별 순위를 대상으로 하며, 두 점수 모두 실제 경로의 형태를 미리 지정할 필요가 없다.

Contrast 경로에서 큰 이탈각과 낮은 순위 상관이 함께 나타났다. 반면 Downscaling과 Brightness 증가는 내부 에너지 비율이 절반보다 낮아도 순위 상관이 높았다. 실제 마진 변화에는 평면 내부의 이동 방향과 법선의 정렬, 외부 성분의 투영 및 두 성분의 상쇄도 관여한다.

## 6.3 Practical Implications and Scope

제안한 사전 평가 방법은 원본 영상과 독립적으로 생성한 손상 입력을 활용하여 모델별로 우선 검증할 질환과 손상 조합을 선정하는 데 사용할 수 있다.

우선순위를 정할 때는 경로별 일치율을 함께 고려한다. 특히 Contrast 증가에서는 Matched의 평균 일치율이 무작위 순위의 기대값과 가까워 상위 세 질환으로 검증 대상을 좁히는 데 주의가 필요하다.

특히 원본 임베딩과 Prompt Ensemble이 확보된 모델에서는 새로운 손상 기준 방향을 추가하여 질환별 민감도 순위를 계산할 수 있다.

평가의 직접적인 대상은 손상에 따른 질환별 마진 민감도이다. 개별 영상의 판정 반전에는 초기 결정경계 거리와 이동의 부호가 관여하며, 질환 판별력에는 영상 간 상대적인 점수 변화가 관여한다.

Salt-and-pepper와 Contrast 증가의 비교는 극한 입력에 남은 공간 구조에 따라 예상 수렴점과 실제 종점의 차이가 커질 수 있음을 보여준다. Downscaling과 Contrast 감소의 비교에서는 실제 종점이 가까워도 중간 경로에 따라 사전 순위의 일치도가 달라졌다. 따라서 같은 기준 방향을 공유하는 손상도 우선 검증할 질환을 선정할 때는 경로별 일치도를 따로 고려해야 한다. 다른 데이터셋에서의 순위 일치도는 별도 검증이 필요하다.

## 6.4 Conclusion

본 연구는 의료 VLM의 영상 손상에 따른 임베딩 이동을 손상 자체의 방향성과 질환별 결정경계의 관계를 통해 분석한다.

독립적인 극한 입력에서 추정한 손상 기준 방향을 이용하여 Global·Local 평면을 구성하고, 해당 평면에 대한 질환 법선의 직교성과 실제 영상 이동의 이탈을 통해 마진 변화를 설명한다.

원본 영상과 독립적으로 추정한 손상 기준 방향, 질환별 결정경계를 이용해 실제 손상 영상을 인코딩하기 전에 질환별 마진 민감도의 상대 순위를 평가했다. 사전 순위와 관찰 순위의 일치도는 모델과 손상 경로에 따라 달랐다.

---

# References

1. Radford et al. *Learning Transferable Visual Models From Natural Language Supervision.* ICML, 2021.
2. Liang et al. *Mind the Gap: Understanding the Modality Gap in Multi-modal Contrastive Representation Learning.* NeurIPS, 2022.
3. Chowers et al. [Is the Modality Gap a Bug or a Feature? A Robustness Perspective.](https://arxiv.org/abs/2603.29080) CVPR, 2026.
4. Bao et al. [Mint: A Simple Test-Time Adaptation of Vision-Language Models against Common Corruptions.](https://arxiv.org/abs/2510.22127) NeurIPS, 2025.
5. Sato et al. [When Modality Gap Reduction Fails: Prediction-Level Hubness in CLIP.](https://aclanthology.org/2026.emnlp-main.1002/) EMNLP, 2026.
6. Demirel et al. [Out-of-Distribution Detection with Relative Angles.](https://papers.neurips.cc/paper_files/paper/2025/hash/863d42e2c34d5f65b9ccec5b0ddc2827-Abstract-Conference.html) NeurIPS, 2025.
7. Wang et al. *ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax Diseases.* CVPR, 2017.
8. Tiu et al. [Expert-level detection of pathologies from unannotated chest X-ray images via self-supervised learning.](https://doi.org/10.1038/s41551-022-00936-9) Nature Biomedical Engineering, 2022.
9. Boecking et al. [Making the Most of Text Semantics to Improve Biomedical Vision–Language Processing.](https://arxiv.org/abs/2204.09817) ECCV, 2022.
10. Bannur et al. [Learning to Exploit Temporal Structure for Biomedical Vision-Language Processing.](https://arxiv.org/abs/2301.04558) CVPR, 2023.
11. You et al. [CXR-CLIP: Toward Large Scale Chest X-ray Language-Image Pre-training.](https://arxiv.org/abs/2310.13292) MICCAI, 2023.


# Supplementary material

**Figure S1. All pairwise reference angles**

![Figure S1](../code/main_v3/figure/v3.4_figureS1.png)

**Figure S2. PCA trajectories and angles to expected references across five models**

![Figure S2](../code/main_v3/figure/v3.4_figureS2.png)

**Table S1. Spearman correlations and two-sided p-values for 14 diseases**

| Path | Model | Global rho | Global p | Local rho | Local p |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gaussian | CheXzero | 0.0242 | 0.9346 | -0.8154 | 0.0004 |
| Gaussian | BioViL | -0.5912 | 0.0260 | -0.5253 | 0.0537 |
| Gaussian | BioViL-T | -0.6659 | 0.0093 | -0.7275 | 0.0032 |
| Gaussian | CXR-CLIP-R50 | 0.1165 | 0.6917 | -0.5165 | 0.0586 |
| Gaussian | CXR-CLIP-SwinT | -0.4725 | 0.0880 | -0.2923 | 0.3105 |
| Uniform | CheXzero | -0.0549 | 0.8520 | -0.8462 | 0.0001 |
| Uniform | BioViL | -0.6352 | 0.0147 | -0.5604 | 0.0371 |
| Uniform | BioViL-T | -0.7538 | 0.0018 | -0.6967 | 0.0056 |
| Uniform | CXR-CLIP-R50 | 0.1077 | 0.7140 | -0.4593 | 0.0985 |
| Uniform | CXR-CLIP-SwinT | -0.4681 | 0.0914 | -0.3143 | 0.2738 |
| S&P | CheXzero | 0.0549 | 0.8520 | -0.8769 | &lt;0.0001 |
| S&P | BioViL | -0.6659 | 0.0093 | -0.5077 | 0.0638 |
| S&P | BioViL-T | -0.8945 | &lt;0.0001 | -0.8374 | 0.0002 |
| S&P | CXR-CLIP-R50 | -0.1824 | 0.5325 | -0.7363 | 0.0027 |
| S&P | CXR-CLIP-SwinT | -0.4857 | 0.0783 | -0.5692 | 0.0336 |
| Grid | CheXzero | 0.0418 | 0.8873 | -0.9692 | &lt;0.0001 |
| Grid | BioViL | -0.4593 | 0.0985 | -0.1736 | 0.5528 |
| Grid | BioViL-T | -0.2923 | 0.3105 | -0.8681 | &lt;0.0001 |
| Grid | CXR-CLIP-R50 | -0.2088 | 0.4738 | -0.8462 | 0.0001 |
| Grid | CXR-CLIP-SwinT | -0.5868 | 0.0274 | -0.9692 | &lt;0.0001 |
| Down | CheXzero | -0.0593 | 0.8403 | -0.8681 | &lt;0.0001 |
| Down | BioViL | -0.6220 | 0.0176 | -0.8066 | 0.0005 |
| Down | BioViL-T | -0.5560 | 0.0389 | -0.7670 | 0.0014 |
| Down | CXR-CLIP-R50 | 0.4418 | 0.1138 | -0.1121 | 0.7028 |
| Down | CXR-CLIP-SwinT | -0.2923 | 0.3105 | -0.6703 | 0.0087 |
| C+ | CheXzero | 0.2132 | 0.4643 | -0.2527 | 0.3833 |
| C+ | BioViL | -0.0989 | 0.7366 | -0.4286 | 0.1263 |
| C+ | BioViL-T | -0.2176 | 0.4549 | 0.0681 | 0.8170 |
| C+ | CXR-CLIP-R50 | 0.3055 | 0.2882 | -0.1341 | 0.6477 |
| C+ | CXR-CLIP-SwinT | 0.1297 | 0.6586 | 0.4725 | 0.0880 |
| C− | CheXzero | -0.0769 | 0.7938 | -0.7802 | 0.0010 |
| C− | BioViL | -0.4813 | 0.0814 | -0.6571 | 0.0107 |
| C− | BioViL-T | -0.3802 | 0.1799 | 0.3099 | 0.2809 |
| C− | CXR-CLIP-R50 | -0.0593 | 0.8403 | -0.3187 | 0.2668 |
| C− | CXR-CLIP-SwinT | 0.0725 | 0.8054 | 0.1297 | 0.6586 |
| B+ | CheXzero | -0.0725 | 0.8054 | -0.8769 | &lt;0.0001 |
| B+ | BioViL | -0.8022 | 0.0006 | -0.9473 | &lt;0.0001 |
| B+ | BioViL-T | -0.4681 | 0.0914 | -0.8286 | 0.0003 |
| B+ | CXR-CLIP-R50 | -0.3802 | 0.1799 | -0.7934 | 0.0007 |
| B+ | CXR-CLIP-SwinT | -0.3538 | 0.2145 | -0.4242 | 0.1306 |
| B− | CheXzero | -0.5473 | 0.0428 | -0.9824 | &lt;0.0001 |
| B− | BioViL | -0.6835 | 0.0070 | -0.7275 | 0.0032 |
| B− | BioViL-T | -0.0242 | 0.9346 | -0.8989 | &lt;0.0001 |
| B− | CXR-CLIP-R50 | -0.1297 | 0.6586 | -0.8154 | 0.0004 |
| B− | CXR-CLIP-SwinT | -0.2132 | 0.4643 | -0.6132 | 0.0197 |
