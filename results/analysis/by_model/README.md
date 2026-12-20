# 분석 결과

[현재 MICCAI2027 실험](../../../code/README.md)

- [NIH·COCO 추정량과 노이즈–잔차 관계](#1_alignment-alignement)
- [A-OKVQA validation - ViT-B-16-SigLIP 224px 분해 결과](#AOKVQA_SigLIP_VIT-B_16-decomposition)
- [AOKVQA_SigLIP_VIT-B_16: modality gap 재현](#AOKVQA_SigLIP_VIT-B_16-modality_gap-report)
- [A-OKVQA validation - ViT-B-16 224px 분해 결과](#AOKVQA_VIT-B_16-decomposition)
- [AOKVQA_VIT-B_16: modality gap 재현](#AOKVQA_VIT-B_16-modality_gap-report)
- [CIFAR-100 test - ViT-B-16 224px 분해 결과](#CIFAR100_VIT-B_16-decomposition)
- [CIFAR100_VIT-B_16: modality gap 재현](#CIFAR100_VIT-B_16-modality_gap-report)
- [CIFAR-10 test - ViT-L-14 224px 분해 결과](#CIFAR10_VIT-L_14-decomposition)
- [CIFAR10_VIT-L_14: modality gap 재현](#CIFAR10_VIT-L_14-modality_gap-report)
- [COCO val2017 — 학습에 연 블록 수와 평균점·노이즈점의 방향 변화](#COCO_block_training-results)
- [COCO val2017 - ViT-B-16-SigLIP 224px 분해 결과](#COCO_SigLIP_VIT-B_16-decomposition)
- [COCO_SigLIP_VIT-B_16: modality gap 재현](#COCO_SigLIP_VIT-B_16-modality_gap-report)
- [COCO_VIT-B_32 train+val](#COCO_VIT-B_32-decomposition)
- [COCO_VIT-L_14 train+val](#COCO_VIT-L_14-decomposition)
- [COCO val2017 - ViT-L-14 224px 분해 결과](#COCO_VIT-L_14_224-decomposition)
- [COCO_VIT-L_14_224: modality gap 재현](#COCO_VIT-L_14_224-modality_gap-report)
- [Chowers et al. (CVPR 2026) 재현](#modality_gap_reproduction)
- [NIH CARZero 인코더의 평균–노이즈 기하와 3항 분해](#NIH_Carzero_OnlyEnc-decomposition)
- [고정 임베딩: 결정경계 변동 직접 재집계](#NIH_Carzero_OnlyEnc-uncertainty-boundary_report)
- [임베딩 기하와 실제 오류율](#NIH_Carzero_OnlyEnc-uncertainty-geometry_error)
- [NIH · CheXzero ViT-B/32 · 인코더 고정 분해 결과](#NIH_CheXzero-decomposition)
- [NIH Cross-attention의 평균–노이즈 기하와 3항 분해](#NIH_CrossAttn-decomposition)
- [잔차 분산을 설명하는 메타데이터](#NIH_CrossAttn-residual_metadata)
- [인코더 학습·cross-attention 학습: 동일 데이터·loss 조건 비교](#NIH_CrossAttn-train_weight9-report)
- [Cross-attention 질환별 9개 가중치 BCE 학습](#NIH_CrossAttn-train_weight9-weights9_CrossAttn-bce_report)
- [기존 임베딩 분석과 MedKLIP 코드 대조](#NIH_MedKLIP-comparison_audit)
- [NIH · MedKLIP T2I 임베딩 3항분해](#NIH_MedKLIP-decomposition)
- [NIH · MedKLIP · cross-attention 이전 · 이미지/텍스트 256차원 분해 결과](#NIH_MedKLIP_OnlyEnc-decomposition)
- [Cross-attention 이전 코사인 질환별 비교](#NIH_MedKLIP_OnlyEnc-encoder_comparison)
- [NIH와 자연영상: 동일 CLIP 비교](#NIH_VIT-L_14_224-comparison-decomposition)
- [평균–노이즈 평면과 잔차를 함께 고려한 인코더 분석](#NIH_VIT-L_14_224-comparison-plane_residual)
- [NIH test - ViT-L-14 224px 분해 결과](#NIH_VIT-L_14_224-decomposition)

<!-- shared -->
### 분해와 그림의 좌표

$$\vec u=\alpha\hat{\vec r}+\beta\hat{\vec b}+\vec v,\qquad\vec v^\top\hat{\vec r}=\vec v^\top\hat{\vec b}=0.$$

$$\alpha=\frac{\vec u^\top\hat{\vec r}-\hat\gamma\vec u^\top\hat{\vec b}}{1-\hat\gamma^2},\qquad\beta=\frac{\vec u^\top\hat{\vec b}-\hat\gamma\vec u^\top\hat{\vec r}}{1-\hat\gamma^2}.$$

고정한 추정 기준에 조건부로 개별 좌표와 잔차를 계산한다. 아래첨자는 이미지 I, 텍스트 T만 사용한다.

- x축 **노이즈에서 멀어짐 (°)**: 평면 안의 방향 각도 $s$.
$$s=\operatorname{atan2}\!\left(\frac{\vec u^\top\hat{\vec r}-\hat\gamma\vec u^\top\hat{\vec b}}{\sqrt{1-\hat\gamma^2}},\ \vec u^\top\hat{\vec b}\right).$$

atan2 결과를 도로 변환한다. 노이즈 방향이 0°, 평균 방향이 세로 점선이다. 평균 방향을 넘어간 위치도 유지한다.
- y축 **잔차크기(평면에서 멀어짐)**: $\|\vec v\|=\|\vec u-\hat Q\vec u\|$.
- 그림의 보조 눈금 $\theta$는 출력과 자기 평면 사이 각도로, $\|\vec v\|=\sin\theta$이다. $\hat\theta$는 두 추정 방향 사이 각도이다.
<!-- /shared -->

## Current all-direction experiment

Official NIH train_val/test lists: train 73,510, validation 13,014, test 25,596. Existing patient validation split retained. Original CARZero encoder frozen; a shared 766-dimensional residual matrix is learned. Plane coordinates and original residual magnitude are preserved when reconstructing embeddings. Residual direction changes. Three matrix-training conditions: difference alignment, separation, sum. Separation is NF hardest-positive hinge plus hardest-disjoint-label-positive hinge, both at cosine limit zero. Every training candidate is searched each epoch. Results use converged matrices and validation-only thresholds. This architecture differs from the earlier text-encoder training experiment.

A converged objective and universal pairwise separation are reported separately; the CSV records maximum cosine, fraction of violating pairs, and fraction of anchors satisfying every pair.

<a id="1_alignment-alignement"></a>

<!-- experiment 1_alignment/alignement -->
## NIH·COCO 추정량과 노이즈–잔차 관계

각 인코더의 전체 참조 표본으로 평균 방향과 노이즈 방향을 추정한다. 아래 표는 같은 참조 표본의 기술 통계다.

- NIH: CARZero, 이미지 `cache/carzero/nih/all_image.npz`, 텍스트 `text.npz`, 노이즈 `noise.npz`. 이미지 노이즈는 grayscale Gaussian, 텍스트 노이즈는 기존 문자·단어 기준이다.
- COCO: CLIP, 이미지 `cache/clip/coco/image.npz`, 텍스트 `text.npz`. 이미지 노이즈는 `noise.npz`의 RGB 균등분포, 텍스트 노이즈는 `random_token_noise.npz`의 캡션 길이에 맞춘 Random token이다.
- COCO는 저장된 분석 그림과 같은 이미지 5,000개·캡션 25,014개 기준이다. outline의 기존 텍스트 노이즈 1,000개 표와는 노이즈 참조가 다르다.

$$\hat{\vec\mu}=\frac1N\sum\vec u,\quad\hat R=\|\hat{\vec\mu}\|,\quad\hat{\vec r}=\hat{\vec\mu}/\hat R,\quad\hat{\vec b}=\hat{\bar{\vec u}}/\|\hat{\bar{\vec u}}\|.$$

$$\hat\gamma=\cos\hat\theta=\hat{\vec r}^{\top}\hat{\vec b},\qquad\hat\phi=\arccos\sqrt{(1-\hat\gamma)/2}.$$

### 추정량

| 측정량 | NIH 이미지 | NIH 텍스트 | COCO 이미지 | COCO 텍스트 |
|---|---:|---:|---:|---:|
| 데이터 표본 수 $N$ | 112120 | 300 | 5000 | 25014 |
| 노이즈 표본 수 $K$ | 1000 | 1000 | 1000 | 25014 |
| 데이터 집중도 $\hat R$ | 0.730 | 0.628 | 0.684 | 0.716 |
| 노이즈 집중도 $\Vert \hat{\bar{\vec u}}\Vert $ | 0.999 | 0.865 | 0.994 | 0.841 |
| 평균–노이즈 각도 $\hat\theta$ (°) | 81.968 | 59.636 | 52.321 | 32.796 |
| 평균–노이즈 코사인 $\hat\gamma$ | 0.140 | 0.505 | 0.611 | 0.841 |
| 두 축의 각도 $\hat\phi$ (°) | 49.016 | 60.182 | 63.839 | 73.602 |

### 평균 위치

| 측정량 | NIH 이미지 | NIH 텍스트 | COCO 이미지 | COCO 텍스트 |
|---|---:|---:|---:|---:|
| $\frac1N\sum\vec u^\top\hat{\vec b}=\hat R\hat\gamma$ | 0.102 | 0.317 | 0.418 | 0.602 |

### 집중도와 잔차 크기

| 측정량 | NIH 이미지 | NIH 텍스트 | COCO 이미지 | COCO 텍스트 |
|---|---:|---:|---:|---:|
| $1-\hat R^2$ | 0.467 | 0.606 | 0.532 | 0.487 |
| $\frac1N\sum\Vert \vec v\Vert ^2$ | 0.450 | 0.584 | 0.525 | 0.469 |
| $\hat L(\vec v)$ | 0.661 | 0.761 | 0.722 | 0.679 |

### 관측된 상관

| 측정량 | NIH 이미지 | NIH 텍스트 | COCO 이미지 | COCO 텍스트 |
|---|---:|---:|---:|---:|
| $\beta$와 $c$ | -0.445 | 0.163 | 0.193 | 0.649 |
| $\vec u^\top\hat{\vec b}$와 $\Vert \vec v\Vert $ | 0.179 | -0.609 | -0.754 | -0.930 |

### 수식의 연결

$$\vec u=\alpha\hat{\vec r}+\beta\hat{\vec b}+\vec v,\qquad c=\alpha+\hat\gamma\beta.$$

$$\vec u^\top\hat{\vec b}=\hat\gamma c+(1-\hat\gamma^2)\beta,\qquad\|\vec v\|^2=1-c^2-(1-\hat\gamma^2)\beta^2.$$

$$\frac1N\sum\|\vec v\|^2=1-\hat R^2-\frac1N\sum[(c-\hat R)^2+(1-\hat\gamma^2)\beta^2].$$

집중도는 평균 밖에 남는 변동의 크기를, 평균–노이즈 각도는 두 방향의 정렬이 섞이는 정도를 설명한다. 실제 상관의 부호는 이 기준에 대한 표본 배치와 함께 해석한다.
NIH 이미지는 β와 c의 음의 상관, 나머지 세 조건은 양의 상관을 보인다. 노이즈 방향 코사인과 잔차 크기의 상관은 NIH 이미지에서 양수, 나머지 세 조건에서 음수다. 이 표는 입력 노이즈 강도를 단계적으로 바꾼 결과와 구분되는 고정 표본의 기하 통계다.

### 실행

`C:/Users/USER/anaconda3/envs/torch_env/python.exe code/analysis/1_alignment/alignment.py`
<!-- end experiment -->

<a id="AOKVQA_SigLIP_VIT-B_16-decomposition"></a>

<!-- experiment AOKVQA_SigLIP_VIT-B_16/decomposition -->
## A-OKVQA validation - ViT-B-16-SigLIP 224px 분해 결과

### 모델과 자료

- 모델: ViT-B-16-SigLIP, WebLI SigLIP, 224px, 출력 768차원.
- 표본: A-OKVQA validation, 이미지 출력 1,145개, 텍스트 출력 4,580개. 각 출력을 단위 정규화한다.
- 이미지 노이즈: 224×224 RGB 균등분포 [0,1) 1,000개, SeedSequence([0,1101]). 모델의 이미지 정규화를 적용한다.
- 텍스트 노이즈: 본문 token 수를 각각 맞춘 random token 4,580개, seed 0. 특수 token 위치와 padding을 유지하고 특수 ID를 제외한 어휘에서 추출한다. 평균 본문 길이 10.5886.
- CIFAR는 클래스 프롬프트 각각 한 개, A-OKVQA는 질문–보기 4개씩, COCO는 전체 캡션을 사용한다. A-OKVQA 이미지 출력은 질문별 표본이므로 같은 영상이 반복될 수 있다.
- 각 모달리티의 전체 표본으로 평균 방향을, 같은 인코더의 입력 노이즈 출력으로 노이즈 방향을 구한다. 기존 COCO와 같은 비직교 3항 분해를 적용한다.
- 소수점 네 자리, 표준편차는 전체 표본 수 기준. 그림은 전체 표본을 표시한다.
- 데이터 캐시: `cache\clip\aokvqa_siglip_vitb16/embeddings.npz`. 이미지 노이즈: `cache\clip\decomposition_noise_vit-b-16-siglip\image_noise.npy`. 텍스트 노이즈: `cache\clip\aokvqa_siglip_vitb16\random_token_noise.npy`.
- 체크포인트 SHA-256: `a604948f7bb8788e4652f6ec7b7bd792dd63f55f849fa3e5fbf8b462353b9934`.

### 표 1. 인코더별 추정량

| 추정모수(의미) | 추정량 | 이미지 | 텍스트 |
|---|---|---:|---:|
| 데이터 집중도 | $\hat R=\|\hat{\vec\mu}\|$ | 0.7063 | 0.8252 |
| 노이즈 집중도 | $\|\hat{\bar{\vec u}}\|$ | 0.9953 | 0.8006 |
| 평균–노이즈 방향 코사인 | $\hat\gamma=\hat{\vec r}^\top\hat{\vec b}$ | 0.6765 | 0.9300 |
| 평균–노이즈 방향 각도 (°) | $\hat\theta$ | 47.4273 | 21.5586 |
| 단위초구 위 호의 길이 (rad) | $\hat\theta$ | 0.8278 | 0.3763 |
| Conformity–imageness 각도 (°) | $\arccos(\hat{\vec r}^\top\hat{\vec m})$ | 66.2864 | 79.2207 |
| 평균 방향 좌표의 평균 | $\frac1N\sum\alpha$ | 0.7063 | 0.8252 |
| 평균 방향 좌표의 표준편차 | $\alpha$의 표준편차 | 0.0509 | 0.1071 |
| 노이즈 방향 좌표의 평균 | $\frac1N\sum\beta$ | 0.0000 | 0.0000 |
| 노이즈 방향 좌표의 표준편차 | $\beta$의 표준편차 | 0.0697 | 0.1156 |
| 평균 방향 정렬의 평균 | $\frac1N\sum\vec u^\top\hat{\vec r}$ | 0.7063 | 0.8252 |
| 노이즈 방향 코사인의 평균 | $\frac1N\sum\vec u^\top\hat{\vec b}$ | 0.4778 | 0.7675 |
| Conformity 평균 | $\frac1N\sum C$ | 0.4989 | 0.6810 |
| Imageness 평균 | $\frac1N\sum h$ | 0.8532 | 0.9126 |
| Imageness 표준편차 | $h$의 표준편차 | 0.0546 | 0.1080 |
| 개별 잔차크기의 평균 | $\hat L(\vec v)$ | 0.7036 | 0.5569 |
| 개별 잔차크기의 표준편차 | $\|\vec v\|$의 표준편차 | 0.0411 | 0.0656 |
| 평균 잔차의 크기 | $\hat R(\vec v)$ | 0.0000 | 0.0000 |
| 잔차 크기로 가중한 방향 집중도 | $\hat\kappa$ | 0.0000 | 0.0000 |
| 잔차 크기로 가중한 방향 분산 | $\hat V$ | 1.0000 | 1.0000 |
| 잔차 전체의 분산 | $\operatorname{tr}(\hat\Sigma)$ | 0.4967 | 0.3145 |
| 노이즈에서 멀어짐 평균 (°) | $s$의 평균 | 47.5198 | 21.6172 |
| 노이즈에서 멀어짐 표준편차 (°) | $s$의 표준편차 | 4.2055 | 3.0532 |
| 노이즈에서 멀어짐과 잔차크기 상관 | Pearson 상관계수 | 0.3663 | 0.2884 |

전체 평균 방향을 추정한 표본과 잔차 집계 표본이 같으므로 평균 잔차는 수치 오차 수준에서 0이다. 따라서 가중 방향 집중도는 0, 가중 방향 분산은 1이다.

### 표 2. 두 인코더 사이 방향 관계

| 추정모수(의미) | 추정량 | 이미지 | 텍스트 | 각도 (°) |
|---|---|---|---|---:|
| 평균–평균 | $\arccos(\hat{\vec r}_I^\top\hat{\vec r}_T)$ | $\hat{\vec r}_I$ | $\hat{\vec r}_T$ | 92.6554 |
| 평균–노이즈 | $\arccos(\hat{\vec r}_I^\top\hat{\vec b}_T)$ | $\hat{\vec r}_I$ | $\hat{\vec b}_T$ | 92.8883 |
| 평균–Imageness | $\arccos(\hat{\vec r}_I^\top\hat{\vec m}_T)$ | $\hat{\vec r}_I$ | $\hat{\vec m}_T$ | 89.3779 |
| 노이즈–평균 | $\arccos(\hat{\vec b}_I^\top\hat{\vec r}_T)$ | $\hat{\vec b}_I$ | $\hat{\vec r}_T$ | 91.2352 |
| 노이즈–노이즈 | $\arccos(\hat{\vec b}_I^\top\hat{\vec b}_T)$ | $\hat{\vec b}_I$ | $\hat{\vec b}_T$ | 90.5751 |
| 노이즈–Imageness | $\arccos(\hat{\vec b}_I^\top\hat{\vec m}_T)$ | $\hat{\vec b}_I$ | $\hat{\vec m}_T$ | 91.7648 |
| Imageness–평균 | $\arccos(\hat{\vec m}_I^\top\hat{\vec r}_T)$ | $\hat{\vec m}_I$ | $\hat{\vec r}_T$ | 91.7649 |
| Imageness–노이즈 | $\arccos(\hat{\vec m}_I^\top\hat{\vec b}_T)$ | $\hat{\vec m}_I$ | $\hat{\vec b}_T$ | 92.8757 |
| Imageness–Imageness | $\arccos(\hat{\vec m}_I^\top\hat{\vec m}_T)$ | $\hat{\vec m}_I$ | $\hat{\vec m}_T$ | 87.0315 |

두 평면의 비교에는 다음 행렬식 기반 코사인 정의를 사용한다.

$$\frac{|(\hat{\vec r}_I^\top\hat{\vec r}_T)(\hat{\vec b}_I^\top\hat{\vec b}_T)-(\hat{\vec r}_I^\top\hat{\vec b}_T)(\hat{\vec b}_I^\top\hat{\vec r}_T)|}{\sqrt{1-\hat\gamma_I^2}\sqrt{1-\hat\gamma_T^2}}.$$

값은 **0.0023**, 이 정의에 대응하는 각도는 **89.8685°**이다.

### 그림 1. 2×2 히스토그램

![그림 1](AOKVQA_SigLIP_VIT-B_16/figure1.png)

### 그림 2. 1×2 산점도

![그림 2](AOKVQA_SigLIP_VIT-B_16/figure2.png)

### 그림 3. 두 평면과 단위초구 위 호

![그림 3](AOKVQA_SigLIP_VIT-B_16/figure3.png)

각 인코더의 평균–노이즈 각도를 보존하고, 네 방향의 인코더 간 내적 오차를 최소화하여 3차원에 배치했다. 표 2는 원래 임베딩 차원의 측정값이며 그림 3은 시각화를 위한 근사이다.

인코더 간 코사인 근사의 RMSE: 0.0713.

### 분포의 의미

이미지의 노이즈에서 멀어짐과 잔차크기 상관은 0.3663, 텍스트는 0.2884이다.

같은 산점도 위치의 출력도 서로 다른 잔차 방향을 가질 수 있다. 잔차크기는 평균·노이즈 평면으로 설명한 뒤 남는 성분의 양을 나타낸다.

$$\operatorname{tr}(\hat\Sigma)=\frac1N\sum\|\vec v\|^2-\left\|\frac1N\sum\vec v\right\|^2.$$

잔차크기의 표준편차는 이미지 0.0411, 텍스트 0.0656이며, 잔차 전체의 분산은 각각 0.4967, 0.3145이다. 전자는 길이의 변동을, 후자는 잔차 벡터 전체의 퍼짐을 나타낸다.

### 재현

`python D:\Oblique\code\analysis\AOKVQA_SigLIP_VIT-B_16\decomposition.py`

같은 데이터의 평균·입력 노이즈 방향으로 3항을 분해하고 표 2개와 그림 3개를 생성한다. 입력 노이즈 캐시는 cache/ 아래에 저장한다.
<!-- end experiment -->

<a id="AOKVQA_SigLIP_VIT-B_16-modality_gap-report"></a>

<!-- experiment AOKVQA_SigLIP_VIT-B_16/modality_gap/report -->
## AOKVQA_SigLIP_VIT-B_16: modality gap 재현

A-OKVQA validation 질문 1,145개, 질문당 보기 4개. 텍스트는 질문 + 공백 + 보기다. 질문별 영상 한 장과 원래 보기 4개로 gap 및 PCA를 계산한다. 정규화한 원래 임베딩에서 텍스트를 이동하고 제곱 유클리드 거리로 예측한다. 잡음은 텍스트에 독립 Gaussian으로 추가하며 표에 표준편차를 적었다. 100회, seed 2026, 이동값 사이에 동일한 잡음을 사용한다. 모든 이동값에서 잡음 없는 원래 예측이 유지되는지 검사했다.

모델 가중치는 고정했다. CLIP은 OpenAI 224px 체크포인트, SigLIP은 timm ViT-B-16-SigLIP WebLI 체크포인트를 사용했다. 논문에 세부 pretrained 식별자가 생략되어 있어 이 선택을 재현 조건으로 명시한다.

표의 accuracy와 robustness는 0~1 비율이다. step=0.0000은 원본, step=1.0000은 계산한 gap 방향 전체 이동이다.

| 잡음 표준편차 | 이동 계수 | gap 크기 | accuracy | robustness |
| --- | --- | --- | --- | --- |
| 0.0000 | 0.0000 | 1.3563 | 0.5895 | 1.0000 |
| 0.0000 | 1.0000 | 0.1017 | 0.5895 | 1.0000 |
| 0.0050 | 0.0000 | 1.3563 | 0.5569 | 0.7777 |
| 0.0050 | 1.0000 | 0.1017 | 0.5890 | 0.9558 |
| 0.0225 | 0.0000 | 1.3563 | 0.4013 | 0.4704 |
| 0.0225 | 1.0000 | 0.1017 | 0.5219 | 0.6858 |
| 0.0400 | 0.0000 | 1.3563 | 0.3312 | 0.3664 |
| 0.0400 | 1.0000 | 0.1017 | 0.3979 | 0.4654 |

### 문장 변경

질문당 500회. 정답은 direct_answers에서, 오답 세 개는 train·validation의 choices와 direct_answers를 합친 고유 답변 목록에서 정답 별칭을 제외하고 중복 없이 선택했다. 답변 목록의 분할 범위와 질문별 PCA는 명시적인 구현 선택이다.

| 이동 계수 | gap 크기 | accuracy |
| --- | --- | --- |
| -2.0000 | 4.0557 | 0.1202 |
| -1.7500 | 3.7180 | 0.1308 |
| -1.5000 | 3.3804 | 0.1452 |
| -1.2500 | 3.0427 | 0.1662 |
| -1.0000 | 2.7052 | 0.1972 |
| -0.7500 | 2.3677 | 0.2446 |
| -0.5000 | 2.0303 | 0.3187 |
| -0.2500 | 1.6931 | 0.4387 |
| 0.0000 | 1.3563 | 0.6144 |
| 0.2500 | 1.0200 | 0.7789 |
| 0.5000 | 0.6854 | 0.8561 |
| 0.7500 | 0.3565 | 0.8658 |
| 1.0000 | 0.1017 | 0.8564 |

논문의 잡음 범례 σ²와 본문의 σ 표기에 차이가 있어, 여기서는 실제 입력한 표준편차로 표기한다. COCO 부록의 원래 특이값 임계값과 본문에 서술된 분산 백분율의 대응은 저자 코드로 추가 확인할 항목이다.

출처: https://arxiv.org/html/2603.29080v2
<!-- end experiment -->

<a id="AOKVQA_VIT-B_16-decomposition"></a>

<!-- experiment AOKVQA_VIT-B_16/decomposition -->
## A-OKVQA validation - ViT-B-16 224px 분해 결과

### 모델과 자료

- 모델: ViT-B-16, OpenAI CLIP, 224px, 출력 512차원.
- 표본: A-OKVQA validation, 이미지 출력 1,145개, 텍스트 출력 4,580개. 각 출력을 단위 정규화한다.
- 이미지 노이즈: 224×224 RGB 균등분포 [0,1) 1,000개, SeedSequence([0,1101]). 모델의 이미지 정규화를 적용한다.
- 텍스트 노이즈: 본문 token 수를 각각 맞춘 random token 4,580개, seed 0. 특수 token 위치와 padding을 유지하고 특수 ID를 제외한 어휘에서 추출한다. 평균 본문 길이 11.1871.
- CIFAR는 클래스 프롬프트 각각 한 개, A-OKVQA는 질문–보기 4개씩, COCO는 전체 캡션을 사용한다. A-OKVQA 이미지 출력은 질문별 표본이므로 같은 영상이 반복될 수 있다.
- 각 모달리티의 전체 표본으로 평균 방향을, 같은 인코더의 입력 노이즈 출력으로 노이즈 방향을 구한다. 기존 COCO와 같은 비직교 3항 분해를 적용한다.
- 소수점 네 자리, 표준편차는 전체 표본 수 기준. 그림은 전체 표본을 표시한다.
- 데이터 캐시: `cache\clip\aokvqa_vitb16/embeddings.npz`. 이미지 노이즈: `cache\clip\decomposition_noise_vit-b-16\image_noise.npy`. 텍스트 노이즈: `cache\clip\aokvqa_vitb16\random_token_noise.npy`.
- 체크포인트 SHA-256: `5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f`.

### 표 1. 인코더별 추정량

| 추정모수(의미) | 추정량 | 이미지 | 텍스트 |
|---|---|---:|---:|
| 데이터 집중도 | $\hat R=\|\hat{\vec\mu}\|$ | 0.6919 | 0.8298 |
| 노이즈 집중도 | $\|\hat{\bar{\vec u}}\|$ | 0.9967 | 0.8165 |
| 평균–노이즈 방향 코사인 | $\hat\gamma=\hat{\vec r}^\top\hat{\vec b}$ | 0.6379 | 0.9299 |
| 평균–노이즈 방향 각도 (°) | $\hat\theta$ | 50.3613 | 21.5853 |
| 단위초구 위 호의 길이 (rad) | $\hat\theta$ | 0.8790 | 0.3767 |
| Conformity–imageness 각도 (°) | $\arccos(\hat{\vec r}^\top\hat{\vec m})$ | 64.8194 | 79.2073 |
| 평균 방향 좌표의 평균 | $\frac1N\sum\alpha$ | 0.6919 | 0.8298 |
| 평균 방향 좌표의 표준편차 | $\alpha$의 표준편차 | 0.0648 | 0.1141 |
| 노이즈 방향 좌표의 평균 | $\frac1N\sum\beta$ | 0.0000 | 0.0000 |
| 노이즈 방향 좌표의 표준편차 | $\beta$의 표준편차 | 0.0713 | 0.1379 |
| 평균 방향 정렬의 평균 | $\frac1N\sum\vec u^\top\hat{\vec r}$ | 0.6919 | 0.8298 |
| 노이즈 방향 코사인의 평균 | $\frac1N\sum\vec u^\top\hat{\vec b}$ | 0.4414 | 0.7716 |
| Conformity 평균 | $\frac1N\sum C$ | 0.4787 | 0.6886 |
| Imageness 평균 | $\frac1N\sum h$ | 0.8459 | 0.9149 |
| Imageness 표준편차 | $h$의 표준편차 | 0.0567 | 0.1234 |
| 개별 잔차크기의 평균 | $\hat L(\vec v)$ | 0.7148 | 0.5487 |
| 개별 잔차크기의 표준편차 | $\|\vec v\|$의 표준편차 | 0.0581 | 0.0724 |
| 평균 잔차의 크기 | $\hat R(\vec v)$ | 0.0000 | 0.0000 |
| 잔차 크기로 가중한 방향 집중도 | $\hat\kappa$ | 0.0000 | 0.0000 |
| 잔차 크기로 가중한 방향 분산 | $\hat V$ | 1.0000 | 1.0000 |
| 잔차 전체의 분산 | $\operatorname{tr}(\hat\Sigma)$ | 0.5143 | 0.3063 |
| 노이즈에서 멀어짐 평균 (°) | $s$의 평균 | 50.5149 | 21.6878 |
| 노이즈에서 멀어짐 표준편차 (°) | $s$의 표준편차 | 4.6182 | 3.5533 |
| 노이즈에서 멀어짐과 잔차크기 상관 | Pearson 상관계수 | 0.3611 | 0.4905 |

전체 평균 방향을 추정한 표본과 잔차 집계 표본이 같으므로 평균 잔차는 수치 오차 수준에서 0이다. 따라서 가중 방향 집중도는 0, 가중 방향 분산은 1이다.

### 표 2. 두 인코더 사이 방향 관계

| 추정모수(의미) | 추정량 | 이미지 | 텍스트 | 각도 (°) |
|---|---|---|---|---:|
| 평균–평균 | $\arccos(\hat{\vec r}_I^\top\hat{\vec r}_T)$ | $\hat{\vec r}_I$ | $\hat{\vec r}_T$ | 72.3411 |
| 평균–노이즈 | $\arccos(\hat{\vec r}_I^\top\hat{\vec b}_T)$ | $\hat{\vec r}_I$ | $\hat{\vec b}_T$ | 71.7079 |
| 평균–Imageness | $\arccos(\hat{\vec r}_I^\top\hat{\vec m}_T)$ | $\hat{\vec r}_I$ | $\hat{\vec m}_T$ | 91.6084 |
| 노이즈–평균 | $\arccos(\hat{\vec b}_I^\top\hat{\vec r}_T)$ | $\hat{\vec b}_I$ | $\hat{\vec r}_T$ | 75.6259 |
| 노이즈–노이즈 | $\arccos(\hat{\vec b}_I^\top\hat{\vec b}_T)$ | $\hat{\vec b}_I$ | $\hat{\vec b}_T$ | 73.3711 |
| 노이즈–Imageness | $\arccos(\hat{\vec b}_I^\top\hat{\vec m}_T)$ | $\hat{\vec b}_I$ | $\hat{\vec m}_T$ | 95.8113 |
| Imageness–평균 | $\arccos(\hat{\vec m}_I^\top\hat{\vec r}_T)$ | $\hat{\vec m}_I$ | $\hat{\vec r}_T$ | 86.2876 |
| Imageness–노이즈 | $\arccos(\hat{\vec m}_I^\top\hat{\vec b}_T)$ | $\hat{\vec m}_I$ | $\hat{\vec b}_T$ | 88.1353 |
| Imageness–Imageness | $\arccos(\hat{\vec m}_I^\top\hat{\vec m}_T)$ | $\hat{\vec m}_I$ | $\hat{\vec m}_T$ | 85.0663 |

두 평면의 비교에는 다음 행렬식 기반 코사인 정의를 사용한다.

$$\frac{|(\hat{\vec r}_I^\top\hat{\vec r}_T)(\hat{\vec b}_I^\top\hat{\vec b}_T)-(\hat{\vec r}_I^\top\hat{\vec b}_T)(\hat{\vec b}_I^\top\hat{\vec r}_T)|}{\sqrt{1-\hat\gamma_I^2}\sqrt{1-\hat\gamma_T^2}}.$$

값은 **0.0314**, 이 정의에 대응하는 각도는 **88.2011°**이다.

### 그림 1. 2×2 히스토그램

![그림 1](AOKVQA_VIT-B_16/figure1.png)

### 그림 2. 1×2 산점도

![그림 2](AOKVQA_VIT-B_16/figure2.png)

### 그림 3. 두 평면과 단위초구 위 호

![그림 3](AOKVQA_VIT-B_16/figure3.png)

각 인코더의 평균–노이즈 각도를 보존하고, 네 방향의 인코더 간 내적 오차를 최소화하여 3차원에 배치했다. 표 2는 원래 임베딩 차원의 측정값이며 그림 3은 시각화를 위한 근사이다.

인코더 간 코사인 근사의 RMSE: 0.0725.

### 분포의 의미

이미지의 노이즈에서 멀어짐과 잔차크기 상관은 0.3611, 텍스트는 0.4905이다.

같은 산점도 위치의 출력도 서로 다른 잔차 방향을 가질 수 있다. 잔차크기는 평균·노이즈 평면으로 설명한 뒤 남는 성분의 양을 나타낸다.

$$\operatorname{tr}(\hat\Sigma)=\frac1N\sum\|\vec v\|^2-\left\|\frac1N\sum\vec v\right\|^2.$$

잔차크기의 표준편차는 이미지 0.0581, 텍스트 0.0724이며, 잔차 전체의 분산은 각각 0.5143, 0.3063이다. 전자는 길이의 변동을, 후자는 잔차 벡터 전체의 퍼짐을 나타낸다.

### 재현

`python D:\Oblique\code\analysis\AOKVQA_VIT-B_16\decomposition.py`

같은 데이터의 평균·입력 노이즈 방향으로 3항을 분해하고 표 2개와 그림 3개를 생성한다. 입력 노이즈 캐시는 cache/ 아래에 저장한다.
<!-- end experiment -->

<a id="AOKVQA_VIT-B_16-modality_gap-report"></a>

<!-- experiment AOKVQA_VIT-B_16/modality_gap/report -->
## AOKVQA_VIT-B_16: modality gap 재현

A-OKVQA validation 질문 1,145개, 질문당 보기 4개. 텍스트는 질문 + 공백 + 보기다. 질문별 영상 한 장과 원래 보기 4개로 gap 및 PCA를 계산한다. 정규화한 원래 임베딩에서 텍스트를 이동하고 제곱 유클리드 거리로 예측한다. 잡음은 텍스트에 독립 Gaussian으로 추가하며 표에 표준편차를 적었다. 100회, seed 2026, 이동값 사이에 동일한 잡음을 사용한다. 모든 이동값에서 잡음 없는 원래 예측이 유지되는지 검사했다.

모델 가중치는 고정했다. CLIP은 OpenAI 224px 체크포인트, SigLIP은 timm ViT-B-16-SigLIP WebLI 체크포인트를 사용했다. 논문에 세부 pretrained 식별자가 생략되어 있어 이 선택을 재현 조건으로 명시한다.

표의 accuracy와 robustness는 0~1 비율이다. step=0.0000은 원본, step=1.0000은 계산한 gap 방향 전체 이동이다.

| 잡음 표준편차 | 이동 계수 | gap 크기 | accuracy | robustness |
| --- | --- | --- | --- | --- |
| 0.0000 | 0.0000 | 1.2070 | 0.5729 | 1.0000 |
| 0.0000 | 1.0000 | 0.0995 | 0.5729 | 1.0000 |
| 0.0050 | 0.0000 | 1.2070 | 0.5405 | 0.7641 |
| 0.0050 | 1.0000 | 0.0995 | 0.5713 | 0.9512 |
| 0.0225 | 0.0000 | 1.2070 | 0.3953 | 0.4619 |
| 0.0225 | 1.0000 | 0.0995 | 0.5126 | 0.6850 |
| 0.0400 | 0.0000 | 1.2070 | 0.3292 | 0.3644 |
| 0.0400 | 1.0000 | 0.0995 | 0.3975 | 0.4688 |

### 문장 변경

질문당 500회. 정답은 direct_answers에서, 오답 세 개는 train·validation의 choices와 direct_answers를 합친 고유 답변 목록에서 정답 별칭을 제외하고 중복 없이 선택했다. 답변 목록의 분할 범위와 질문별 PCA는 명시적인 구현 선택이다.

| 이동 계수 | gap 크기 | accuracy |
| --- | --- | --- |
| -2.0000 | 3.6070 | 0.1128 |
| -1.7500 | 3.3067 | 0.1209 |
| -1.5000 | 3.0064 | 0.1321 |
| -1.2500 | 2.7062 | 0.1481 |
| -1.0000 | 2.4061 | 0.1730 |
| -0.7500 | 2.1061 | 0.2137 |
| -0.5000 | 1.8061 | 0.2859 |
| -0.2500 | 1.5064 | 0.4144 |
| 0.0000 | 1.2070 | 0.6134 |
| 0.2500 | 0.9083 | 0.7860 |
| 0.5000 | 0.6113 | 0.8400 |
| 0.7500 | 0.3203 | 0.8331 |
| 1.0000 | 0.0995 | 0.8156 |

논문의 잡음 범례 σ²와 본문의 σ 표기에 차이가 있어, 여기서는 실제 입력한 표준편차로 표기한다. COCO 부록의 원래 특이값 임계값과 본문에 서술된 분산 백분율의 대응은 저자 코드로 추가 확인할 항목이다.

출처: https://arxiv.org/html/2603.29080v2
<!-- end experiment -->

<a id="CIFAR100_VIT-B_16-decomposition"></a>

<!-- experiment CIFAR100_VIT-B_16/decomposition -->
## CIFAR-100 test - ViT-B-16 224px 분해 결과

### 모델과 자료

- 모델: ViT-B-16, OpenAI CLIP, 224px, 출력 512차원.
- 표본: CIFAR-100 test, 이미지 출력 10,000개, 텍스트 출력 100개. 각 출력을 단위 정규화한다.
- 이미지 노이즈: 224×224 RGB 균등분포 [0,1) 1,000개, SeedSequence([0,1101]). 모델의 이미지 정규화를 적용한다.
- 텍스트 노이즈: 본문 token 수를 각각 맞춘 random token 100개, seed 0. 특수 token 위치와 padding을 유지하고 특수 ID를 제외한 어휘에서 추출한다. 평균 본문 길이 6.1900.
- CIFAR는 클래스 프롬프트 각각 한 개, A-OKVQA는 질문–보기 4개씩, COCO는 전체 캡션을 사용한다. A-OKVQA 이미지 출력은 질문별 표본이므로 같은 영상이 반복될 수 있다.
- 각 모달리티의 전체 표본으로 평균 방향을, 같은 인코더의 입력 노이즈 출력으로 노이즈 방향을 구한다. 기존 COCO와 같은 비직교 3항 분해를 적용한다.
- 소수점 네 자리, 표준편차는 전체 표본 수 기준. 그림은 전체 표본을 표시한다.
- 데이터 캐시: `cache\clip\cifar100_vitb16/embeddings.npz`. 이미지 노이즈: `cache\clip\decomposition_noise_vit-b-16\image_noise.npy`. 텍스트 노이즈: `cache\clip\cifar100_vitb16\random_token_noise.npy`.
- 체크포인트 SHA-256: `5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f`.

### 표 1. 인코더별 추정량

| 추정모수(의미) | 추정량 | 이미지 | 텍스트 |
|---|---|---:|---:|
| 데이터 집중도 | $\hat R=\|\hat{\vec\mu}\|$ | 0.8892 | 0.8689 |
| 노이즈 집중도 | $\|\hat{\bar{\vec u}}\|$ | 0.9967 | 0.7850 |
| 평균–노이즈 방향 코사인 | $\hat\gamma=\hat{\vec r}^\top\hat{\vec b}$ | 0.7314 | 0.8729 |
| 평균–노이즈 방향 각도 (°) | $\hat\theta$ | 42.9936 | 29.1980 |
| 단위초구 위 호의 길이 (rad) | $\hat\theta$ | 0.7504 | 0.5096 |
| Conformity–imageness 각도 (°) | $\arccos(\hat{\vec r}^\top\hat{\vec m})$ | 68.5032 | 75.4010 |
| 평균 방향 좌표의 평균 | $\frac1N\sum\alpha$ | 0.8892 | 0.8689 |
| 평균 방향 좌표의 표준편차 | $\alpha$의 표준편차 | 0.0599 | 0.1116 |
| 노이즈 방향 좌표의 평균 | $\frac1N\sum\beta$ | 0.0000 | 0.0000 |
| 노이즈 방향 좌표의 표준편차 | $\beta$의 표준편차 | 0.0685 | 0.1337 |
| 평균 방향 정렬의 평균 | $\frac1N\sum\vec u^\top\hat{\vec r}$ | 0.8892 | 0.8689 |
| 노이즈 방향 코사인의 평균 | $\frac1N\sum\vec u^\top\hat{\vec b}$ | 0.6504 | 0.7585 |
| Conformity 평균 | $\frac1N\sum C$ | 0.7907 | 0.7549 |
| Imageness 평균 | $\frac1N\sum h$ | 0.9446 | 0.9344 |
| Imageness 표준편차 | $h$의 표준편차 | 0.0606 | 0.1213 |
| 개별 잔차크기의 평균 | $\hat L(\vec v)$ | 0.4482 | 0.4859 |
| 개별 잔차크기의 표준편차 | $\|\vec v\|$의 표준편차 | 0.0700 | 0.0591 |
| 평균 잔차의 크기 | $\hat R(\vec v)$ | 0.0000 | 0.0000 |
| 잔차 크기로 가중한 방향 집중도 | $\hat\kappa$ | 0.0000 | 0.0000 |
| 잔차 크기로 가중한 방향 분산 | $\hat V$ | 1.0000 | 1.0000 |
| 잔차 전체의 분산 | $\operatorname{tr}(\hat\Sigma)$ | 0.2057 | 0.2396 |
| 노이즈에서 멀어짐 평균 (°) | $s$의 평균 | 43.0058 | 29.2521 |
| 노이즈에서 멀어짐 표준편차 (°) | $s$의 표준편차 | 3.0544 | 4.2914 |
| 노이즈에서 멀어짐과 잔차크기 상관 | Pearson 상관계수 | 0.1027 | 0.3261 |

전체 평균 방향을 추정한 표본과 잔차 집계 표본이 같으므로 평균 잔차는 수치 오차 수준에서 0이다. 따라서 가중 방향 집중도는 0, 가중 방향 분산은 1이다.

### 표 2. 두 인코더 사이 방향 관계

| 추정모수(의미) | 추정량 | 이미지 | 텍스트 | 각도 (°) |
|---|---|---|---|---:|
| 평균–평균 | $\arccos(\hat{\vec r}_I^\top\hat{\vec r}_T)$ | $\hat{\vec r}_I$ | $\hat{\vec r}_T$ | 75.5042 |
| 평균–노이즈 | $\arccos(\hat{\vec r}_I^\top\hat{\vec b}_T)$ | $\hat{\vec r}_I$ | $\hat{\vec b}_T$ | 73.0451 |
| 평균–Imageness | $\arccos(\hat{\vec r}_I^\top\hat{\vec m}_T)$ | $\hat{\vec r}_I$ | $\hat{\vec m}_T$ | 94.7006 |
| 노이즈–평균 | $\arccos(\hat{\vec b}_I^\top\hat{\vec r}_T)$ | $\hat{\vec b}_I$ | $\hat{\vec r}_T$ | 74.7772 |
| 노이즈–노이즈 | $\arccos(\hat{\vec b}_I^\top\hat{\vec b}_T)$ | $\hat{\vec b}_I$ | $\hat{\vec b}_T$ | 73.9076 |
| 노이즈–Imageness | $\arccos(\hat{\vec b}_I^\top\hat{\vec m}_T)$ | $\hat{\vec b}_I$ | $\hat{\vec m}_T$ | 91.6612 |
| Imageness–평균 | $\arccos(\hat{\vec m}_I^\top\hat{\vec r}_T)$ | $\hat{\vec m}_I$ | $\hat{\vec r}_T$ | 90.9589 |
| Imageness–노이즈 | $\arccos(\hat{\vec m}_I^\top\hat{\vec b}_T)$ | $\hat{\vec m}_I$ | $\hat{\vec b}_T$ | 88.8717 |
| Imageness–Imageness | $\arccos(\hat{\vec m}_I^\top\hat{\vec m}_T)$ | $\hat{\vec m}_I$ | $\hat{\vec m}_T$ | 94.1438 |

두 평면의 비교에는 다음 행렬식 기반 코사인 정의를 사용한다.

$$\frac{|(\hat{\vec r}_I^\top\hat{\vec r}_T)(\hat{\vec b}_I^\top\hat{\vec b}_T)-(\hat{\vec r}_I^\top\hat{\vec b}_T)(\hat{\vec b}_I^\top\hat{\vec r}_T)|}{\sqrt{1-\hat\gamma_I^2}\sqrt{1-\hat\gamma_T^2}}.$$

값은 **0.0216**, 이 정의에 대응하는 각도는 **88.7617°**이다.

### 그림 1. 2×2 히스토그램

![그림 1](CIFAR100_VIT-B_16/figure1.png)

### 그림 2. 1×2 산점도

![그림 2](CIFAR100_VIT-B_16/figure2.png)

### 그림 3. 두 평면과 단위초구 위 호

![그림 3](CIFAR100_VIT-B_16/figure3.png)

각 인코더의 평균–노이즈 각도를 보존하고, 네 방향의 인코더 간 내적 오차를 최소화하여 3차원에 배치했다. 표 2는 원래 임베딩 차원의 측정값이며 그림 3은 시각화를 위한 근사이다.

인코더 간 코사인 근사의 RMSE: 0.0855.

### 분포의 의미

이미지의 노이즈에서 멀어짐과 잔차크기 상관은 0.1027, 텍스트는 0.3261이다.

같은 산점도 위치의 출력도 서로 다른 잔차 방향을 가질 수 있다. 잔차크기는 평균·노이즈 평면으로 설명한 뒤 남는 성분의 양을 나타낸다.

$$\operatorname{tr}(\hat\Sigma)=\frac1N\sum\|\vec v\|^2-\left\|\frac1N\sum\vec v\right\|^2.$$

잔차크기의 표준편차는 이미지 0.0700, 텍스트 0.0591이며, 잔차 전체의 분산은 각각 0.2057, 0.2396이다. 전자는 길이의 변동을, 후자는 잔차 벡터 전체의 퍼짐을 나타낸다.

### 재현

`python D:\Oblique\code\analysis\CIFAR100_VIT-B_16\decomposition.py`

같은 데이터의 평균·입력 노이즈 방향으로 3항을 분해하고 표 2개와 그림 3개를 생성한다. 입력 노이즈 캐시는 cache/ 아래에 저장한다.
<!-- end experiment -->

<a id="CIFAR100_VIT-B_16-modality_gap-report"></a>

<!-- experiment CIFAR100_VIT-B_16/modality_gap/report -->
## CIFAR100_VIT-B_16: modality gap 재현

CIFAR 테스트 이미지 10,000장 전체. 텍스트는 a photo of a {class}. 형식이며 밑줄을 공백으로 바꾼다. CIFAR-100 배포 메타데이터의 cra 표기는 crab으로 보정했다. 정규화한 원래 임베딩에서 텍스트를 이동하고 제곱 유클리드 거리로 예측한다. 잡음은 텍스트에 독립 Gaussian으로 추가하며 표에 표준편차를 적었다. 100회, seed 2026, 이동값 사이에 동일한 잡음을 사용한다. 모든 이동값에서 잡음 없는 원래 예측이 유지되는지 검사했다.

모델 가중치는 고정했다. CLIP은 OpenAI 224px 체크포인트, SigLIP은 timm ViT-B-16-SigLIP WebLI 체크포인트를 사용했다. 논문에 세부 pretrained 식별자가 생략되어 있어 이 선택을 재현 조건으로 명시한다.

표의 accuracy와 robustness는 0~1 비율이다. step=0.0000은 원본, step=1.0000은 계산한 gap 방향 전체 이동이다.

| kind | 잡음 표준편차 | 이동 계수 | gap 크기 | accuracy | robustness |
| --- | --- | --- | --- | --- | --- |
| gaussian | 0.0000 | 0.0000 | 1.0765 | 0.6840 | 1.0000 |
| gaussian | 0.0000 | 1.0000 | 0.4606 | 0.6840 | 1.0000 |
| gaussian | 0.0050 | 0.0000 | 1.0765 | 0.6483 | 0.8214 |
| gaussian | 0.0050 | 1.0000 | 0.4606 | 0.6688 | 0.8854 |
| gaussian | 0.0225 | 0.0000 | 1.0765 | 0.2924 | 0.3243 |
| gaussian | 0.0225 | 1.0000 | 0.4606 | 0.4469 | 0.5094 |
| gaussian | 0.0400 | 0.0000 | 1.0765 | 0.1055 | 0.1149 |
| gaussian | 0.0400 | 1.0000 | 0.4606 | 0.1762 | 0.1944 |

### 양자화

양쪽 임베딩을 이동 후 [−3, 3]의 균일 구간 32·64·128·256개로 양자화했다.

| kind | parameter | 이동 계수 | gap 크기 | accuracy | robustness |
| --- | --- | --- | --- | --- | --- |
| quantization | 32.0000 | 0.0000 | 1.0765 | 0.0098 | 0.0199 |
| quantization | 32.0000 | 1.0000 | 0.4606 | 0.0269 | 0.0377 |
| quantization | 64.0000 | 0.0000 | 1.0765 | 0.0437 | 0.0452 |
| quantization | 64.0000 | 1.0000 | 0.4606 | 0.1720 | 0.1824 |
| quantization | 128.0000 | 0.0000 | 1.0765 | 0.4311 | 0.4977 |
| quantization | 128.0000 | 1.0000 | 0.4606 | 0.5318 | 0.6394 |
| quantization | 256.0000 | 0.0000 | 1.0765 | 0.5949 | 0.7255 |
| quantization | 256.0000 | 1.0000 | 0.4606 | 0.6494 | 0.8290 |

논문의 잡음 범례 σ²와 본문의 σ 표기에 차이가 있어, 여기서는 실제 입력한 표준편차로 표기한다. COCO 부록의 원래 특이값 임계값과 본문에 서술된 분산 백분율의 대응은 저자 코드로 추가 확인할 항목이다.

출처: https://arxiv.org/html/2603.29080v2
<!-- end experiment -->

<a id="CIFAR10_VIT-L_14-decomposition"></a>

<!-- experiment CIFAR10_VIT-L_14/decomposition -->
## CIFAR-10 test - ViT-L-14 224px 분해 결과

### 모델과 자료

- 모델: ViT-L-14, OpenAI CLIP, 224px, 출력 768차원.
- 표본: CIFAR-10 test, 이미지 출력 10,000개, 텍스트 출력 10개. 각 출력을 단위 정규화한다.
- 이미지 노이즈: 224×224 RGB 균등분포 [0,1) 1,000개, SeedSequence([0,1101]). 모델의 이미지 정규화를 적용한다.
- 텍스트 노이즈: 본문 token 수를 각각 맞춘 random token 10개, seed 0. 특수 token 위치와 padding을 유지하고 특수 ID를 제외한 어휘에서 추출한다. 평균 본문 길이 6.0000.
- CIFAR는 클래스 프롬프트 각각 한 개, A-OKVQA는 질문–보기 4개씩, COCO는 전체 캡션을 사용한다. A-OKVQA 이미지 출력은 질문별 표본이므로 같은 영상이 반복될 수 있다.
- 각 모달리티의 전체 표본으로 평균 방향을, 같은 인코더의 입력 노이즈 출력으로 노이즈 방향을 구한다. 기존 COCO와 같은 비직교 3항 분해를 적용한다.
- 소수점 네 자리, 표준편차는 전체 표본 수 기준. 그림은 전체 표본을 표시한다.
- 데이터 캐시: `cache\clip\cifar10_vitl14/embeddings.npz`. 이미지 노이즈: `cache\clip\decomposition_noise_vit-l-14\image_noise.npy`. 텍스트 노이즈: `cache\clip\cifar10_vitl14\random_token_noise.npy`.
- 체크포인트 SHA-256: `b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836`.

### 표 1. 인코더별 추정량

| 추정모수(의미) | 추정량 | 이미지 | 텍스트 |
|---|---|---:|---:|
| 데이터 집중도 | $\hat R=\|\hat{\vec\mu}\|$ | 0.8712 | 0.9100 |
| 노이즈 집중도 | $\|\hat{\bar{\vec u}}\|$ | 0.9948 | 0.6834 |
| 평균–노이즈 방향 코사인 | $\hat\gamma=\hat{\vec r}^\top\hat{\vec b}$ | 0.6536 | 0.7496 |
| 평균–노이즈 방향 각도 (°) | $\hat\theta$ | 49.1829 | 41.4457 |
| 단위초구 위 호의 길이 (rad) | $\hat\theta$ | 0.8584 | 0.7234 |
| Conformity–imageness 각도 (°) | $\arccos(\hat{\vec r}^\top\hat{\vec m})$ | 65.4085 | 69.2771 |
| 평균 방향 좌표의 평균 | $\frac1N\sum\alpha$ | 0.8712 | 0.9100 |
| 평균 방향 좌표의 표준편차 | $\alpha$의 표준편차 | 0.0551 | 0.0338 |
| 노이즈 방향 좌표의 평균 | $\frac1N\sum\beta$ | 0.0000 | 0.0000 |
| 노이즈 방향 좌표의 표준편차 | $\beta$의 표준편차 | 0.0452 | 0.0454 |
| 평균 방향 정렬의 평균 | $\frac1N\sum\vec u^\top\hat{\vec r}$ | 0.8712 | 0.9100 |
| 노이즈 방향 코사인의 평균 | $\frac1N\sum\vec u^\top\hat{\vec b}$ | 0.5694 | 0.6821 |
| Conformity 평균 | $\frac1N\sum C$ | 0.7589 | 0.8280 |
| Imageness 평균 | $\frac1N\sum h$ | 0.9356 | 0.9550 |
| Imageness 표준편차 | $h$의 표준편차 | 0.0450 | 0.0380 |
| 개별 잔차크기의 평균 | $\hat L(\vec v)$ | 0.4823 | 0.4110 |
| 개별 잔차크기의 표준편차 | $\|\vec v\|$의 표준편차 | 0.0732 | 0.0424 |
| 평균 잔차의 크기 | $\hat R(\vec v)$ | 0.0000 | 0.0000 |
| 잔차 크기로 가중한 방향 집중도 | $\hat\kappa$ | 0.0000 | 0.0000 |
| 잔차 크기로 가중한 방향 분산 | $\hat V$ | 1.0000 | 1.0000 |
| 잔차 전체의 분산 | $\operatorname{tr}(\hat\Sigma)$ | 0.2379 | 0.1707 |
| 노이즈에서 멀어짐 평균 (°) | $s$의 평균 | 49.1742 | 41.4575 |
| 노이즈에서 멀어짐 표준편차 (°) | $s$의 표준편차 | 2.3130 | 1.9090 |
| 노이즈에서 멀어짐과 잔차크기 상관 | Pearson 상관계수 | -0.0746 | 0.2721 |

전체 평균 방향을 추정한 표본과 잔차 집계 표본이 같으므로 평균 잔차는 수치 오차 수준에서 0이다. 따라서 가중 방향 집중도는 0, 가중 방향 분산은 1이다.

### 표 2. 두 인코더 사이 방향 관계

| 추정모수(의미) | 추정량 | 이미지 | 텍스트 | 각도 (°) |
|---|---|---|---|---:|
| 평균–평균 | $\arccos(\hat{\vec r}_I^\top\hat{\vec r}_T)$ | $\hat{\vec r}_I$ | $\hat{\vec r}_T$ | 78.4208 |
| 평균–노이즈 | $\arccos(\hat{\vec r}_I^\top\hat{\vec b}_T)$ | $\hat{\vec r}_I$ | $\hat{\vec b}_T$ | 76.1659 |
| 평균–Imageness | $\arccos(\hat{\vec r}_I^\top\hat{\vec m}_T)$ | $\hat{\vec r}_I$ | $\hat{\vec m}_T$ | 93.1095 |
| 노이즈–평균 | $\arccos(\hat{\vec b}_I^\top\hat{\vec r}_T)$ | $\hat{\vec b}_I$ | $\hat{\vec r}_T$ | 78.6712 |
| 노이즈–노이즈 | $\arccos(\hat{\vec b}_I^\top\hat{\vec b}_T)$ | $\hat{\vec b}_I$ | $\hat{\vec b}_T$ | 75.5880 |
| 노이즈–Imageness | $\arccos(\hat{\vec b}_I^\top\hat{\vec m}_T)$ | $\hat{\vec b}_I$ | $\hat{\vec m}_T$ | 94.2506 |
| Imageness–평균 | $\arccos(\hat{\vec m}_I^\top\hat{\vec r}_T)$ | $\hat{\vec m}_I$ | $\hat{\vec r}_T$ | 89.7051 |
| Imageness–노이즈 | $\arccos(\hat{\vec m}_I^\top\hat{\vec b}_T)$ | $\hat{\vec m}_I$ | $\hat{\vec b}_T$ | 90.6734 |
| Imageness–Imageness | $\arccos(\hat{\vec m}_I^\top\hat{\vec m}_T)$ | $\hat{\vec m}_I$ | $\hat{\vec m}_T$ | 88.6317 |

두 평면의 비교에는 다음 행렬식 기반 코사인 정의를 사용한다.

$$\frac{|(\hat{\vec r}_I^\top\hat{\vec r}_T)(\hat{\vec b}_I^\top\hat{\vec b}_T)-(\hat{\vec r}_I^\top\hat{\vec b}_T)(\hat{\vec b}_I^\top\hat{\vec r}_T)|}{\sqrt{1-\hat\gamma_I^2}\sqrt{1-\hat\gamma_T^2}}.$$

값은 **0.0060**, 이 정의에 대응하는 각도는 **89.6583°**이다.

### 그림 1. 2×2 히스토그램

![그림 1](CIFAR10_VIT-L_14/figure1.png)

### 그림 2. 1×2 산점도

![그림 2](CIFAR10_VIT-L_14/figure2.png)

### 그림 3. 두 평면과 단위초구 위 호

![그림 3](CIFAR10_VIT-L_14/figure3.png)

각 인코더의 평균–노이즈 각도를 보존하고, 네 방향의 인코더 간 내적 오차를 최소화하여 3차원에 배치했다. 표 2는 원래 임베딩 차원의 측정값이며 그림 3은 시각화를 위한 근사이다.

인코더 간 코사인 근사의 RMSE: 0.1432.

### 분포의 의미

이미지의 노이즈에서 멀어짐과 잔차크기 상관은 -0.0746, 텍스트는 0.2721이다.

같은 산점도 위치의 출력도 서로 다른 잔차 방향을 가질 수 있다. 잔차크기는 평균·노이즈 평면으로 설명한 뒤 남는 성분의 양을 나타낸다.

$$\operatorname{tr}(\hat\Sigma)=\frac1N\sum\|\vec v\|^2-\left\|\frac1N\sum\vec v\right\|^2.$$

잔차크기의 표준편차는 이미지 0.0732, 텍스트 0.0424이며, 잔차 전체의 분산은 각각 0.2379, 0.1707이다. 전자는 길이의 변동을, 후자는 잔차 벡터 전체의 퍼짐을 나타낸다.

### 재현

`python D:\Oblique\code\analysis\CIFAR10_VIT-L_14\decomposition.py`

같은 데이터의 평균·입력 노이즈 방향으로 3항을 분해하고 표 2개와 그림 3개를 생성한다. 입력 노이즈 캐시는 cache/ 아래에 저장한다.
<!-- end experiment -->

<a id="CIFAR10_VIT-L_14-modality_gap-report"></a>

<!-- experiment CIFAR10_VIT-L_14/modality_gap/report -->
## CIFAR10_VIT-L_14: modality gap 재현

CIFAR 테스트 이미지 10,000장 전체. 텍스트는 a photo of a {class}. 형식이며 밑줄을 공백으로 바꾼다. CIFAR-100 배포 메타데이터의 cra 표기는 crab으로 보정했다. 정규화한 원래 임베딩에서 텍스트를 이동하고 제곱 유클리드 거리로 예측한다. 잡음은 텍스트에 독립 Gaussian으로 추가하며 표에 표준편차를 적었다. 100회, seed 2026, 이동값 사이에 동일한 잡음을 사용한다. 모든 이동값에서 잡음 없는 원래 예측이 유지되는지 검사했다.

모델 가중치는 고정했다. CLIP은 OpenAI 224px 체크포인트, SigLIP은 timm ViT-B-16-SigLIP WebLI 체크포인트를 사용했다. 논문에 세부 pretrained 식별자가 생략되어 있어 이 선택을 재현 조건으로 명시한다.

표의 accuracy와 robustness는 0~1 비율이다. step=0.0000은 원본, step=1.0000은 계산한 gap 방향 전체 이동이다.

| kind | 잡음 표준편차 | 이동 계수 | gap 크기 | accuracy | robustness |
| --- | --- | --- | --- | --- | --- |
| gaussian | 0.0000 | 0.0000 | 1.1264 | 0.9520 | 1.0000 |
| gaussian | 0.0000 | 1.0000 | 0.1062 | 0.9520 | 1.0000 |
| gaussian | 0.0050 | 0.0000 | 1.1264 | 0.9374 | 0.9657 |
| gaussian | 0.0050 | 1.0000 | 0.1062 | 0.9492 | 0.9852 |
| gaussian | 0.0225 | 0.0000 | 1.1264 | 0.5941 | 0.6026 |
| gaussian | 0.0225 | 1.0000 | 0.1062 | 0.8484 | 0.8638 |
| gaussian | 0.0400 | 0.0000 | 1.1264 | 0.3136 | 0.3180 |
| gaussian | 0.0400 | 1.0000 | 0.1062 | 0.5028 | 0.5092 |

### 양자화

양쪽 임베딩을 이동 후 [−3, 3]의 균일 구간 32·64·128·256개로 양자화했다.

| kind | parameter | 이동 계수 | gap 크기 | accuracy | robustness |
| --- | --- | --- | --- | --- | --- |
| quantization | 32.0000 | 0.0000 | 1.1264 | 0.1000 | 0.0974 |
| quantization | 32.0000 | 1.0000 | 0.1062 | 0.1103 | 0.1034 |
| quantization | 64.0000 | 0.0000 | 1.1264 | 0.1019 | 0.1038 |
| quantization | 64.0000 | 1.0000 | 0.1062 | 0.4301 | 0.4390 |
| quantization | 128.0000 | 0.0000 | 1.1264 | 0.6792 | 0.6879 |
| quantization | 128.0000 | 1.0000 | 0.1062 | 0.9276 | 0.9472 |
| quantization | 256.0000 | 0.0000 | 1.1264 | 0.9064 | 0.9250 |
| quantization | 256.0000 | 1.0000 | 0.1062 | 0.9473 | 0.9736 |

논문의 잡음 범례 σ²와 본문의 σ 표기에 차이가 있어, 여기서는 실제 입력한 표준편차로 표기한다. COCO 부록의 원래 특이값 임계값과 본문에 서술된 분산 백분율의 대응은 저자 코드로 추가 확인할 항목이다.

출처: https://arxiv.org/html/2603.29080v2
<!-- end experiment -->

<a id="COCO_block_training-results"></a>

<!-- experiment COCO_block_training/results -->
## COCO val2017 — 학습에 연 블록 수와 평균점·노이즈점의 방향 변화

- 공식 OpenAI ViT-B/32 및 ViT-L/14@336px. 이미지 5,000개, 캡션 25,014개. 학습과 평균점 측정에 val2017 전체를 사용한다.
- 이미지·텍스트 인코더를 따로 학습한다. 마지막 Transformer 블록부터 k개만 학습하며, 상대 인코더·projection·블록 외 LayerNorm·embedding·logit_scale은 원래 가중치로 고정한다.
- 각 조건은 원래 가중치와 새 optimizer에서 시작해 10에폭. 이미지당 캡션 1개를 매 에폭 선택하며, 조건 간 동일한 캡션 선택·이미지 셔플을 사용한다. 모든 이미지가 에폭마다 한 번씩 등장한다.
- 공식 고정 Resize/CenterCrop 전처리. 원래 대칭 CLIP cross-entropy loss. batch 128(마지막 batch 8), AdamW lr=0.00001, betas=(0.9,0.98), weight decay=0.2(행렬), bias·LayerNorm weight decay=0, 10% warmup 후 cosine decay, gradient clipping=1, seed=0.
- L14 이미지 1블록 조건은 microbatch gradient 재생을 사용했다. 2~4블록은 batch 128 직접 역전파, 5~24블록은 batch 128과 block별 activation checkpoint를 사용한다. 모두 동일한 batch CLIP loss를 최적화한다.
- 이미지 노이즈: 모델 입력 크기의 Uniform RGB [0,1), 1,000개, SeedSequence([0,1101]). 텍스트 노이즈: val 캡션별 token 길이를 맞춘 Random token 25,014개, seed 0, SOT/EOT/padding 유지, 본문 ID 1..49405. 같은 모델의 모든 조건에서 동일한 입력이다.
- 각 출력의 L2 정규화 후 평균을 구한다. y축은 학습 후 평균 벡터와 원래 모델 평균 벡터 사이 각도이며, 평균점·노이즈점 각각에 적용한다. 모델마다 자기 원래 가중치를 기준으로 한다.

완료: 28/60조건.

| 모델 | 학습 인코더 | 연 블록 수 | 에폭 | 평균점 변화 (°) | 노이즈점 변화 (°) | 마지막 에폭 CLIP loss |
|---|---|---:|---:|---:|---:|---:|
| B32 | image | 1 | 10 | 17.606 | 7.510 | 0.415 |
| B32 | image | 2 | 10 | 20.301 | 9.463 | 0.345 |
| B32 | image | 3 | 10 | 22.174 | 11.327 | 0.298 |
| B32 | image | 4 | 10 | 24.278 | 14.145 | 0.263 |
| B32 | image | 5 | 10 | 25.479 | 15.170 | 0.242 |
| B32 | image | 6 | 10 | 25.851 | 16.440 | 0.229 |
| B32 | image | 7 | 10 | 26.085 | 17.598 | 0.221 |
| B32 | image | 8 | 10 | 26.259 | 19.778 | 0.214 |
| B32 | image | 9 | 10 | 26.262 | 20.272 | 0.210 |
| B32 | image | 10 | 10 | 26.141 | 20.402 | 0.208 |
| B32 | image | 11 | 10 | 25.969 | 20.553 | 0.204 |
| B32 | image | 12 | 10 | 25.946 | 21.396 | 0.204 |
| B32 | text | 1 | 10 | 12.203 | 7.335 | 0.491 |
| B32 | text | 2 | 10 | 16.343 | 9.787 | 0.437 |
| B32 | text | 3 | 10 | 19.916 | 11.964 | 0.401 |
| B32 | text | 4 | 10 | 22.757 | 13.932 | 0.372 |
| B32 | text | 5 | 10 | 25.110 | 16.021 | 0.349 |
| B32 | text | 6 | 10 | 26.301 | 17.985 | 0.331 |
| B32 | text | 7 | 10 | 27.058 | 19.331 | 0.319 |
| B32 | text | 8 | 10 | 27.877 | 20.307 | 0.307 |
| B32 | text | 9 | 10 | 28.350 | 20.637 | 0.297 |
| B32 | text | 10 | 10 | 28.729 | 21.326 | 0.288 |
| B32 | text | 11 | 10 | 29.074 | 21.406 | 0.281 |
| B32 | text | 12 | 10 | 29.852 | 21.535 | 0.269 |
| L14 | image | 1 | 10 | 13.587 | 9.166 | 0.346 |
| L14 | image | 2 | 10 | 17.933 | 13.107 | 0.278 |
| L14 | image | 3 | 10 | 20.154 | 13.941 | 0.246 |
| L14 | image | 4 | 10 | 21.325 | 14.196 | 0.224 |

![블록 수에 따른 변화](COCO_block_training/figure.png)
<!-- end experiment -->

<a id="COCO_SigLIP_VIT-B_16-decomposition"></a>

<!-- experiment COCO_SigLIP_VIT-B_16/decomposition -->
## COCO val2017 - ViT-B-16-SigLIP 224px 분해 결과

### 모델과 자료

- 모델: ViT-B-16-SigLIP, WebLI SigLIP, 224px, 출력 768차원.
- 표본: COCO val2017, 이미지 출력 5,000개, 텍스트 출력 25,014개. 각 출력을 단위 정규화한다.
- 이미지 노이즈: 224×224 RGB 균등분포 [0,1) 1,000개, SeedSequence([0,1101]). 모델의 이미지 정규화를 적용한다.
- 텍스트 노이즈: 본문 token 수를 각각 맞춘 random token 25,014개, seed 0. 특수 token 위치와 padding을 유지하고 특수 ID를 제외한 어휘에서 추출한다. 평균 본문 길이 12.7371.
- CIFAR는 클래스 프롬프트 각각 한 개, A-OKVQA는 질문–보기 4개씩, COCO는 전체 캡션을 사용한다. A-OKVQA 이미지 출력은 질문별 표본이므로 같은 영상이 반복될 수 있다.
- 각 모달리티의 전체 표본으로 평균 방향을, 같은 인코더의 입력 노이즈 출력으로 노이즈 방향을 구한다. 기존 COCO와 같은 비직교 3항 분해를 적용한다.
- 소수점 네 자리, 표준편차는 전체 표본 수 기준. 그림은 전체 표본을 표시한다.
- 데이터 캐시: `cache\clip\coco_val_siglip_vitb16/embeddings.npz`. 이미지 노이즈: `cache\clip\decomposition_noise_vit-b-16-siglip\image_noise.npy`. 텍스트 노이즈: `cache\clip\coco_val_siglip_vitb16\random_token_noise.npy`.
- 체크포인트 SHA-256: `a604948f7bb8788e4652f6ec7b7bd792dd63f55f849fa3e5fbf8b462353b9934`.

### 표 1. 인코더별 추정량

| 추정모수(의미) | 추정량 | 이미지 | 텍스트 |
|---|---|---:|---:|
| 데이터 집중도 | $\hat R=\|\hat{\vec\mu}\|$ | 0.7073 | 0.6712 |
| 노이즈 집중도 | $\|\hat{\bar{\vec u}}\|$ | 0.9953 | 0.8003 |
| 평균–노이즈 방향 코사인 | $\hat\gamma=\hat{\vec r}^\top\hat{\vec b}$ | 0.6882 | 0.7925 |
| 평균–노이즈 방향 각도 (°) | $\hat\theta$ | 46.5152 | 37.5821 |
| 단위초구 위 호의 길이 (rad) | $\hat\theta$ | 0.8118 | 0.6559 |
| Conformity–imageness 각도 (°) | $\arccos(\hat{\vec r}^\top\hat{\vec m})$ | 66.7424 | 71.2089 |
| 평균 방향 좌표의 평균 | $\frac1N\sum\alpha$ | 0.7073 | 0.6712 |
| 평균 방향 좌표의 표준편차 | $\alpha$의 표준편차 | 0.0527 | 0.1027 |
| 노이즈 방향 좌표의 평균 | $\frac1N\sum\beta$ | 0.0000 | 0.0000 |
| 노이즈 방향 좌표의 표준편차 | $\beta$의 표준편차 | 0.0718 | 0.1999 |
| 평균 방향 정렬의 평균 | $\frac1N\sum\vec u^\top\hat{\vec r}$ | 0.7073 | 0.6712 |
| 노이즈 방향 코사인의 평균 | $\frac1N\sum\vec u^\top\hat{\vec b}$ | 0.4867 | 0.5319 |
| Conformity 평균 | $\frac1N\sum C$ | 0.5003 | 0.4505 |
| Imageness 평균 | $\frac1N\sum h$ | 0.8537 | 0.8356 |
| Imageness 표준편차 | $h$의 표준편차 | 0.0561 | 0.1440 |
| 개별 잔차크기의 평균 | $\hat L(\vec v)$ | 0.7022 | 0.7194 |
| 개별 잔차크기의 표준편차 | $\|\vec v\|$의 표준편차 | 0.0438 | 0.0843 |
| 평균 잔차의 크기 | $\hat R(\vec v)$ | 0.0000 | 0.0000 |
| 잔차 크기로 가중한 방향 집중도 | $\hat\kappa$ | 0.0000 | 0.0000 |
| 잔차 크기로 가중한 방향 분산 | $\hat V$ | 1.0000 | 1.0000 |
| 잔차 전체의 분산 | $\operatorname{tr}(\hat\Sigma)$ | 0.4950 | 0.5247 |
| 노이즈에서 멀어짐 평균 (°) | $s$의 평균 | 46.6207 | 38.8891 |
| 노이즈에서 멀어짐 표준편차 (°) | $s$의 표준편차 | 4.2661 | 11.2574 |
| 노이즈에서 멀어짐과 잔차크기 상관 | Pearson 상관계수 | 0.3949 | 0.8136 |

전체 평균 방향을 추정한 표본과 잔차 집계 표본이 같으므로 평균 잔차는 수치 오차 수준에서 0이다. 따라서 가중 방향 집중도는 0, 가중 방향 분산은 1이다.

### 표 2. 두 인코더 사이 방향 관계

| 추정모수(의미) | 추정량 | 이미지 | 텍스트 | 각도 (°) |
|---|---|---|---|---:|
| 평균–평균 | $\arccos(\hat{\vec r}_I^\top\hat{\vec r}_T)$ | $\hat{\vec r}_I$ | $\hat{\vec r}_T$ | 99.2070 |
| 평균–노이즈 | $\arccos(\hat{\vec r}_I^\top\hat{\vec b}_T)$ | $\hat{\vec r}_I$ | $\hat{\vec b}_T$ | 93.1356 |
| 평균–Imageness | $\arccos(\hat{\vec r}_I^\top\hat{\vec m}_T)$ | $\hat{\vec r}_I$ | $\hat{\vec m}_T$ | 99.4073 |
| 노이즈–평균 | $\arccos(\hat{\vec b}_I^\top\hat{\vec r}_T)$ | $\hat{\vec b}_I$ | $\hat{\vec r}_T$ | 96.1551 |
| 노이즈–노이즈 | $\arccos(\hat{\vec b}_I^\top\hat{\vec b}_T)$ | $\hat{\vec b}_I$ | $\hat{\vec b}_T$ | 90.5893 |
| 노이즈–Imageness | $\arccos(\hat{\vec b}_I^\top\hat{\vec m}_T)$ | $\hat{\vec b}_I$ | $\hat{\vec m}_T$ | 98.6539 |
| Imageness–평균 | $\arccos(\hat{\vec m}_I^\top\hat{\vec r}_T)$ | $\hat{\vec m}_I$ | $\hat{\vec r}_T$ | 93.8322 |
| Imageness–노이즈 | $\arccos(\hat{\vec m}_I^\top\hat{\vec b}_T)$ | $\hat{\vec m}_I$ | $\hat{\vec b}_T$ | 93.2240 |
| Imageness–Imageness | $\arccos(\hat{\vec m}_I^\top\hat{\vec m}_T)$ | $\hat{\vec m}_I$ | $\hat{\vec m}_T$ | 90.9422 |

두 평면의 비교에는 다음 행렬식 기반 코사인 정의를 사용한다.

$$\frac{|(\hat{\vec r}_I^\top\hat{\vec r}_T)(\hat{\vec b}_I^\top\hat{\vec b}_T)-(\hat{\vec r}_I^\top\hat{\vec b}_T)(\hat{\vec b}_I^\top\hat{\vec r}_T)|}{\sqrt{1-\hat\gamma_I^2}\sqrt{1-\hat\gamma_T^2}}.$$

값은 **0.0095**, 이 정의에 대응하는 각도는 **89.4537°**이다.

### 그림 1. 2×2 히스토그램

![그림 1](COCO_SigLIP_VIT-B_16/figure1.png)

### 그림 2. 1×2 산점도

![그림 2](COCO_SigLIP_VIT-B_16/figure2.png)

### 그림 3. 두 평면과 단위초구 위 호

![그림 3](COCO_SigLIP_VIT-B_16/figure3.png)

각 인코더의 평균–노이즈 각도를 보존하고, 네 방향의 인코더 간 내적 오차를 최소화하여 3차원에 배치했다. 표 2는 원래 임베딩 차원의 측정값이며 그림 3은 시각화를 위한 근사이다.

인코더 간 코사인 근사의 RMSE: 0.1223.

### 분포의 의미

이미지의 노이즈에서 멀어짐과 잔차크기 상관은 0.3949, 텍스트는 0.8136이다.

같은 산점도 위치의 출력도 서로 다른 잔차 방향을 가질 수 있다. 잔차크기는 평균·노이즈 평면으로 설명한 뒤 남는 성분의 양을 나타낸다.

$$\operatorname{tr}(\hat\Sigma)=\frac1N\sum\|\vec v\|^2-\left\|\frac1N\sum\vec v\right\|^2.$$

잔차크기의 표준편차는 이미지 0.0438, 텍스트 0.0843이며, 잔차 전체의 분산은 각각 0.4950, 0.5247이다. 전자는 길이의 변동을, 후자는 잔차 벡터 전체의 퍼짐을 나타낸다.

### 재현

`python D:\Oblique\code\analysis\COCO_SigLIP_VIT-B_16\decomposition.py`

같은 데이터의 평균·입력 노이즈 방향으로 3항을 분해하고 표 2개와 그림 3개를 생성한다. 입력 노이즈 캐시는 cache/ 아래에 저장한다.
<!-- end experiment -->

<a id="COCO_SigLIP_VIT-B_16-modality_gap-report"></a>

<!-- experiment COCO_SigLIP_VIT-B_16/modality_gap/report -->
## COCO_SigLIP_VIT-B_16: modality gap 재현

COCO val2017 이미지 5,000장과 캡션 25,014개 전체를 후보로 사용했다. 검색 1위 캡션이 해당 영상의 캡션이면 정답으로 집계한다. 강건성은 이동 후 잡음 없는 예측과 잡음 추가 후 예측의 정확한 캡션 ID 일치율이다. 임계값은 중심화한 텍스트 행렬의 원래 특이값에 적용한다. 각 잡음 수준에서 100회, seed 2026, 이동값 사이에 동일한 잡음을 사용한다. 그림 1은 임계값에 따른 정확도·강건성, 그림 2는 중심화 임베딩과 gap의 코사인, 그림 3은 gap 변화 곡선이다.

모델 가중치는 고정했다. CLIP은 OpenAI 224px 체크포인트, SigLIP은 timm ViT-B-16-SigLIP WebLI 체크포인트를 사용했다. 논문에 세부 pretrained 식별자가 생략되어 있어 이 선택을 재현 조건으로 명시한다.

표의 accuracy와 robustness는 0~1 비율이다. step=0.0000은 원본, step=1.0000은 계산한 gap 방향 전체 이동이다.

| 잡음 표준편차 | epsilon | 이동 계수 | gap 크기 | clean_accuracy | noisy_accuracy | robustness_exact_caption | robustness_image_group |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0050 | 0.0000 | 0.0000 | 1.0501 | 0.6546 | 0.6270 | 0.6670 | 0.7804 |
| 0.0050 | 0.0000 | 1.0000 | 1.0501 | 0.6546 | 0.6270 | 0.6670 | 0.7804 |
| 0.0050 | 1.0000 | 0.0000 | 1.0501 | 0.6546 | 0.6270 | 0.6670 | 0.7804 |
| 0.0050 | 1.0000 | 1.0000 | 0.8962 | 0.6530 | 0.6306 | 0.6924 | 0.7971 |
| 0.0050 | 2.0000 | 0.0000 | 1.0501 | 0.6546 | 0.6270 | 0.6670 | 0.7804 |
| 0.0050 | 2.0000 | 1.0000 | 0.8049 | 0.6488 | 0.6293 | 0.7101 | 0.8083 |
| 0.0050 | 5.0000 | 0.0000 | 1.0501 | 0.6546 | 0.6270 | 0.6670 | 0.7804 |
| 0.0050 | 5.0000 | 1.0000 | 0.5557 | 0.5994 | 0.5863 | 0.7679 | 0.8358 |
| 0.0050 | 10.0000 | 0.0000 | 1.0501 | 0.6546 | 0.6270 | 0.6670 | 0.7804 |
| 0.0050 | 10.0000 | 1.0000 | 0.3698 | 0.5248 | 0.5125 | 0.7734 | 0.8296 |
| 0.0050 | 15.0000 | 0.0000 | 1.0501 | 0.6546 | 0.6270 | 0.6670 | 0.7804 |
| 0.0050 | 15.0000 | 1.0000 | 0.2619 | 0.4636 | 0.4542 | 0.7821 | 0.8244 |
| 0.0050 | 20.0000 | 0.0000 | 1.0501 | 0.6546 | 0.6270 | 0.6670 | 0.7804 |
| 0.0050 | 20.0000 | 1.0000 | 0.2435 | 0.4552 | 0.4492 | 0.7843 | 0.8247 |
| 0.0100 | 0.0000 | 0.0000 | 1.0501 | 0.6546 | 0.5620 | 0.4625 | 0.6322 |
| 0.0100 | 0.0000 | 1.0000 | 1.0501 | 0.6546 | 0.5620 | 0.4625 | 0.6322 |
| 0.0100 | 1.0000 | 0.0000 | 1.0501 | 0.6546 | 0.5620 | 0.4625 | 0.6322 |
| 0.0100 | 1.0000 | 1.0000 | 0.8962 | 0.6530 | 0.5746 | 0.4925 | 0.6555 |
| 0.0100 | 2.0000 | 0.0000 | 1.0501 | 0.6546 | 0.5620 | 0.4625 | 0.6322 |
| 0.0100 | 2.0000 | 1.0000 | 0.8049 | 0.6488 | 0.5795 | 0.5142 | 0.6716 |
| 0.0100 | 5.0000 | 0.0000 | 1.0501 | 0.6546 | 0.5620 | 0.4625 | 0.6322 |
| 0.0100 | 5.0000 | 1.0000 | 0.5557 | 0.5994 | 0.5530 | 0.5842 | 0.7038 |
| 0.0100 | 10.0000 | 0.0000 | 1.0501 | 0.6546 | 0.5620 | 0.4625 | 0.6322 |
| 0.0100 | 10.0000 | 1.0000 | 0.3698 | 0.5248 | 0.4879 | 0.5963 | 0.6937 |
| 0.0100 | 15.0000 | 0.0000 | 1.0501 | 0.6546 | 0.5620 | 0.4625 | 0.6322 |
| 0.0100 | 15.0000 | 1.0000 | 0.2619 | 0.4636 | 0.4330 | 0.6092 | 0.6842 |
| 0.0100 | 20.0000 | 0.0000 | 1.0501 | 0.6546 | 0.5620 | 0.4625 | 0.6322 |
| 0.0100 | 20.0000 | 1.0000 | 0.2435 | 0.4552 | 0.4279 | 0.6125 | 0.6841 |
| 0.0250 | 0.0000 | 0.0000 | 1.0501 | 0.6546 | 0.3121 | 0.1663 | 0.3208 |
| 0.0250 | 0.0000 | 1.0000 | 1.0501 | 0.6546 | 0.3121 | 0.1663 | 0.3208 |
| 0.0250 | 1.0000 | 0.0000 | 1.0501 | 0.6546 | 0.3121 | 0.1663 | 0.3208 |
| 0.0250 | 1.0000 | 1.0000 | 0.8962 | 0.6530 | 0.3390 | 0.1870 | 0.3499 |
| 0.0250 | 2.0000 | 0.0000 | 1.0501 | 0.6546 | 0.3121 | 0.1663 | 0.3208 |
| 0.0250 | 2.0000 | 1.0000 | 0.8049 | 0.6488 | 0.3541 | 0.2006 | 0.3682 |
| 0.0250 | 5.0000 | 0.0000 | 1.0501 | 0.6546 | 0.3121 | 0.1663 | 0.3208 |
| 0.0250 | 5.0000 | 1.0000 | 0.5557 | 0.5994 | 0.3797 | 0.2513 | 0.4111 |
| 0.0250 | 10.0000 | 0.0000 | 1.0501 | 0.6546 | 0.3121 | 0.1663 | 0.3208 |
| 0.0250 | 10.0000 | 1.0000 | 0.3698 | 0.5248 | 0.3503 | 0.2627 | 0.4020 |
| 0.0250 | 15.0000 | 0.0000 | 1.0501 | 0.6546 | 0.3121 | 0.1663 | 0.3208 |
| 0.0250 | 15.0000 | 1.0000 | 0.2619 | 0.4636 | 0.3148 | 0.2733 | 0.3873 |
| 0.0250 | 20.0000 | 0.0000 | 1.0501 | 0.6546 | 0.3121 | 0.1663 | 0.3208 |
| 0.0250 | 20.0000 | 1.0000 | 0.2435 | 0.4552 | 0.3113 | 0.2765 | 0.3867 |

논문의 잡음 범례 σ²와 본문의 σ 표기에 차이가 있어, 여기서는 실제 입력한 표준편차로 표기한다. COCO 부록의 원래 특이값 임계값과 본문에 서술된 분산 백분율의 대응은 저자 코드로 추가 확인할 항목이다.

출처: https://arxiv.org/html/2603.29080v2
<!-- end experiment -->

<a id="COCO_VIT-B_32-decomposition"></a>

<!-- experiment COCO_VIT-B_32/decomposition -->
## COCO train+val CLIP 분해 결과

### 모델과 자료 — COCO train+val - OpenCLIP pretrain

- 이미지 인코더: **CLIP ViT-B/32**, 모델 설정 `ViT-B-32-quickgelu`.
- 텍스트 인코더: **CLIP text Transformer**, 같은 CLIP 체크포인트의 텍스트 인코더.
- 캐시의 `settings.encoder`와 `code/models/encoders.py`의 `ClipEncoder`를 기준으로 기록했다.
- 각 인코더의 512차원 출력을 단위벡터로 정규화했다.
- COCO 2017 train+val: 이미지 123,287개(train 118,287 + val 5,000), 캡션 616,767개(train 591,753 + val 25,014). 두 분할을 합쳐 하나의 평균·노이즈 기준과 평면을 추정한다.
- 이미지 노이즈: RGB 각 픽셀을 [0,1) 균등분포에서 생성한 224×224 이미지 1,000개. seed 0, SeedSequence([0,1101]).
- 텍스트 노이즈: Random token 616,767개, seed 0. COCO 캡션 순서대로 각 캡션의 잘림 처리 후 본문 token 수와 같은 길이의 노이즈를 하나씩 생성하여 길이 분포를 정확히 맞췄다. SOT·EOT·padding을 유지하고 본문에서는 해당 ID를 제외했다. 출력별 L2 정규화 후 평균 방향을 추정한다. 캡션과 생성 노이즈의 평균 길이는 모두 11.545 token이다. 생성 token ID와 길이, 단위 출력을 `cache/clip/coco/trainval_random_token_noise.npz`에 저장한다.
- 입력 캐시: `cache/clip/coco/trainval_image.npz`, `trainval_text.npz`, `trainval_random_token_noise.npz`, 이미지 노이즈는 기존 `noise.npz`.
- 이미지와 텍스트는 각각 전체 참조 표본에서 자기 평균·노이즈 방향과 평면을 추정한다.
- 표준편차의 분모는 전체 표본 수이며 수치는 소수점 셋째 자리까지 표시한다.
- 체크포인트 SHA-256: `e6d1bd7789aa45192b3bf90570a789b478bae1b74ebcce7eddd908e83a2b7c31`.

### 표 1. 인코더별 추정량

| 추정모수(의미) | 추정량 | 이미지 | 텍스트 |
|---|---|---:|---:|
| 데이터 집중도 | $\hat R=\|\hat{\vec\mu}\|$ | 0.684 | 0.716 |
| 노이즈 집중도 | $\|\hat{\bar{\vec u}}\|$ | 0.994 | 0.842 |
| 평균–노이즈 방향 코사인 | $\hat\gamma=\hat{\vec r}^\top\hat{\vec b}$ | 0.610 | 0.840 |
| 평균–노이즈 방향 각도 (°) | $\hat\theta$ | 52.400 | 32.858 |
| 단위초구 위 호의 길이 (rad) | $\hat\theta$ | 0.915 | 0.573 |
| Conformity–imageness 각도 (°) | $\arccos(\hat{\vec r}^\top\hat{\vec m})$ | 63.800 | 73.571 |
| 평균 방향 좌표의 평균 | $\frac1N\sum\alpha$ | 0.684 | 0.716 |
| 평균 방향 좌표의 표준편차 | $\alpha$의 표준편차 | 0.070 | 0.127 |
| 노이즈 방향 좌표의 평균 | $\frac1N\sum\beta$ | 0.000 | 0.000 |
| 노이즈 방향 좌표의 표준편차 | $\beta$의 표준편차 | 0.069 | 0.196 |
| 평균 방향 정렬의 평균 | $\frac1N\sum\vec u^\top\hat{\vec r}$ | 0.684 | 0.716 |
| 노이즈 방향 코사인의 평균 | $\frac1N\sum\vec u^\top\hat{\vec b}$ | 0.417 | 0.602 |
| Conformity 평균 | $\frac1N\sum C$ | 0.468 | 0.513 |
| Imageness 평균 | $\frac1N\sum h$ | 0.842 | 0.858 |
| Imageness 표준편차 | $h$의 표준편차 | 0.059 | 0.156 |
| 개별 잔차크기의 평균 | $\hat L(\vec v)$ | 0.722 | 0.679 |
| 개별 잔차크기의 표준편차 | $\|\vec v\|$의 표준편차 | 0.057 | 0.084 |
| 평균 잔차의 크기 | $\hat R(\vec v)$ | 0.000 | 0.000 |
| 잔차 크기로 가중한 방향 집중도 | $\hat\kappa$ | 0.000 | 0.000 |
| 잔차 크기로 가중한 방향 분산 | $\hat V$ | 1.000 | 1.000 |
| 잔차 전체의 분산 | $\operatorname{tr}(\hat\Sigma)$ | 0.525 | 0.469 |
| 노이즈에서 멀어짐 평균 (°) | $s$의 평균 | 52.477 | 33.569 |
| 노이즈에서 멀어짐 표준편차 (°) | $s$의 표준편차 | 4.622 | 8.780 |
| 노이즈에서 멀어짐과 잔차크기 상관 | Pearson 상관계수 | 0.192 | 0.709 |

전체 평균 방향을 추정한 표본과 잔차 집계 표본이 같으므로 평균 잔차는 수치 오차 수준에서 0이다. 따라서 가중 방향 집중도는 0, 가중 방향 분산은 1이다.

### 표 2. 두 인코더 사이 방향 관계

| 추정모수(의미) | 추정량 | 이미지 | 텍스트 | 각도 (°) |
|---|---|---|---|---:|
| 평균–평균 | $\arccos(\hat{\vec r}_I^\top\hat{\vec r}_T)$ | $\hat{\vec r}_I$ | $\hat{\vec r}_T$ | 72.117 |
| 평균–노이즈 | $\arccos(\hat{\vec r}_I^\top\hat{\vec b}_T)$ | $\hat{\vec r}_I$ | $\hat{\vec b}_T$ | 71.811 |
| 평균–Imageness | $\arccos(\hat{\vec r}_I^\top\hat{\vec m}_T)$ | $\hat{\vec r}_I$ | $\hat{\vec m}_T$ | 90.514 |
| 노이즈–평균 | $\arccos(\hat{\vec b}_I^\top\hat{\vec r}_T)$ | $\hat{\vec b}_I$ | $\hat{\vec r}_T$ | 76.079 |
| 노이즈–노이즈 | $\arccos(\hat{\vec b}_I^\top\hat{\vec b}_T)$ | $\hat{\vec b}_I$ | $\hat{\vec b}_T$ | 74.348 |
| 노이즈–Imageness | $\arccos(\hat{\vec b}_I^\top\hat{\vec m}_T)$ | $\hat{\vec b}_I$ | $\hat{\vec m}_T$ | 92.959 |
| Imageness–평균 | $\arccos(\hat{\vec m}_I^\top\hat{\vec r}_T)$ | $\hat{\vec m}_I$ | $\hat{\vec r}_T$ | 85.682 |
| Imageness–노이즈 | $\arccos(\hat{\vec m}_I^\top\hat{\vec b}_T)$ | $\hat{\vec m}_I$ | $\hat{\vec b}_T$ | 87.250 |
| Imageness–Imageness | $\arccos(\hat{\vec m}_I^\top\hat{\vec m}_T)$ | $\hat{\vec m}_I$ | $\hat{\vec m}_T$ | 87.232 |

두 평면의 비교에는 다음 행렬식 기반 코사인 정의를 사용한다.

$$\frac{|(\hat{\vec r}_I^\top\hat{\vec r}_T)(\hat{\vec b}_I^\top\hat{\vec b}_T)-(\hat{\vec r}_I^\top\hat{\vec b}_T)(\hat{\vec b}_I^\top\hat{\vec r}_T)|}{\sqrt{1-\hat\gamma_I^2}\sqrt{1-\hat\gamma_T^2}}.$$

값은 **0.018**, 이 정의에 대응하는 각도는 **88.968°**이다.

### 그림 1. 2×2 히스토그램

![그림 1](COCO_VIT-B_32/figure1.png)

### 그림 2. 1×2 산점도

![그림 2](COCO_VIT-B_32/figure2.png)

### 그림 3. 두 평면과 단위초구 위 호

![그림 3](COCO_VIT-B_32/figure3.png)

각 인코더의 평균–노이즈 각도를 보존하고, 네 방향의 인코더 간 내적 오차를 최소화하여 3차원에 배치했다. 표 2는 원래 512차원의 측정값이며 그림 3은 시각화를 위한 근사이다.

인코더 간 코사인 근사의 RMSE: 0.119.

### 분포의 의미

이미지의 노이즈에서 멀어짐과 잔차크기 상관은 0.192, 텍스트는 0.709이다. 두 인코더 모두 노이즈에서 멀어질수록 잔차크기가 커지는 경향이며, 텍스트에서 더 뚜렷하다.

이미지는 평균·노이즈 두 방향 밖에 남는 개별 이미지의 성분을, 텍스트는 두 방향 밖에 남는 개별 캡션의 성분을 보여준다. 물체·장면·구도와 문장의 내용·표현 차이가 가능한 원인이며, 원인 구분은 해당 이미지와 캡션을 연결하여 확인한다.

특히 텍스트에서 노이즈 방향에 가까운 캡션은 평균–노이즈 평면 밖 성분도 상대적으로 작다. 노이즈에서 멀어질수록 두 기준 방향으로 설명한 뒤 남는 캡션별 성분이 커진다. 이는 관측된 표본 간 관계이며, 노이즈점으로 수렴한다는 판단에는 노이즈에서 멀어짐과 잔차크기가 함께 0으로 작아지는 과정의 확인이 필요하다.

같은 산점도 위치의 출력도 서로 다른 잔차 방향을 가질 수 있다. 잔차크기는 평균·노이즈 평면으로 설명한 뒤 남는 성분의 양을 나타낸다.

$$\operatorname{tr}(\hat\Sigma)=\frac1N\sum\|\vec v\|^2-\left\|\frac1N\sum\vec v\right\|^2.$$

잔차크기의 표준편차는 이미지 0.057, 텍스트 0.084이며, 잔차 전체의 분산은 각각 0.525, 0.469이다. 전자는 길이의 변동을, 후자는 잔차 벡터 전체의 퍼짐을 나타낸다. 텍스트는 잔차 길이의 변동이 더 크고, 이미지는 잔차 전체의 분산이 더 크다.

### 재현

`C:/Users/USER/anaconda3/envs/torch_ev/python.exe D:/Oblique/code/analysis/COCO/decomposition.py`

기존 이미지·캡션 캐시를 읽고 Random token 출력을 메모리에서 생성하여 figure1.png, figure2.png, figure3.png를 갱신한다. noise.npz의 이미지 노이즈를 사용하며 텍스트 노이즈는 이 코드에서 새로 생성한다.
<!-- end experiment -->

<a id="COCO_VIT-L_14-decomposition"></a>

<!-- experiment COCO_VIT-L_14/decomposition -->
## COCO train+val CLIP 분해 결과

### 모델과 자료 — COCO train+val - OpenAI CLIP ViT-L/14@336px pretrain

- 이미지 인코더: **CLIP ViT-L/14@336px**, 공식 OpenAI 가중치 `ViT-L-14-336px.pt`.
- 텍스트 인코더: **CLIP text Transformer**, 같은 CLIP 체크포인트의 텍스트 인코더.
- 공식 `clip.load`와 336px 전처리를 사용했다. 텍스트 context length는 77, 출력은 768차원이다.
- 각 인코더의 768차원 출력을 단위벡터로 정규화했다.
- COCO 2017 train+val: 이미지 123,287개(train 118,287 + val 5,000), 캡션 616,767개(train 591,753 + val 25,014). 두 분할을 합쳐 하나의 평균·노이즈 기준과 평면을 추정한다.
- 이미지 노이즈: RGB 각 픽셀을 [0,1) 균등분포에서 생성한 336×336 이미지 1,000개. seed 0, SeedSequence([0,1101]).
- 텍스트 노이즈: Random token 616,767개, seed 0. COCO 캡션 순서대로 각 캡션의 잘림 처리 후 본문 token 수와 같은 길이의 노이즈를 하나씩 생성하여 길이 분포를 정확히 맞췄다. SOT·EOT·padding을 유지하고 본문에서는 해당 ID를 제외했다. 출력별 L2 정규화 후 평균 방향을 추정한다. 캡션과 생성 노이즈의 평균 길이는 모두 11.545 token이다. 생성 token ID는 `random_tokens.npy`, 길이는 `token_lengths.npy`, 단위 출력을 `cache/clip/coco_vitL14/trainval_random_token_noise.npy`에 저장한다.
- 입력 캐시: `cache/clip/coco_vitL14/trainval_image.npy`, `trainval_text.npy`, `trainval_random_token_noise.npy`, `image_noise.npy`.
- 이미지와 텍스트는 각각 전체 참조 표본에서 자기 평균·노이즈 방향과 평면을 추정한다.
- 표준편차의 분모는 전체 표본 수이며 수치는 소수점 셋째 자리까지 표시한다.
- 체크포인트 SHA-256: `3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02`.

### 표 1. 인코더별 추정량

| 추정모수(의미) | 추정량 | 이미지 | 텍스트 |
|---|---|---:|---:|
| 데이터 집중도 | $\hat R=\|\hat{\vec\mu}\|$ | 0.696 | 0.609 |
| 노이즈 집중도 | $\|\hat{\bar{\vec u}}\|$ | 0.998 | 0.725 |
| 평균–노이즈 방향 코사인 | $\hat\gamma=\hat{\vec r}^\top\hat{\vec b}$ | 0.615 | 0.739 |
| 평균–노이즈 방향 각도 (°) | $\hat\theta$ | 52.035 | 42.387 |
| 단위초구 위 호의 길이 (rad) | $\hat\theta$ | 0.908 | 0.740 |
| Conformity–imageness 각도 (°) | $\arccos(\hat{\vec r}^\top\hat{\vec m})$ | 63.982 | 68.806 |
| 평균 방향 좌표의 평균 | $\frac1N\sum\alpha$ | 0.696 | 0.609 |
| 평균 방향 좌표의 표준편차 | $\alpha$의 표준편차 | 0.065 | 0.099 |
| 노이즈 방향 좌표의 평균 | $\frac1N\sum\beta$ | 0.000 | 0.000 |
| 노이즈 방향 좌표의 표준편차 | $\beta$의 표준편차 | 0.060 | 0.180 |
| 평균 방향 정렬의 평균 | $\frac1N\sum\vec u^\top\hat{\vec r}$ | 0.696 | 0.609 |
| 노이즈 방향 코사인의 평균 | $\frac1N\sum\vec u^\top\hat{\vec b}$ | 0.428 | 0.450 |
| Conformity 평균 | $\frac1N\sum C$ | 0.484 | 0.371 |
| Imageness 평균 | $\frac1N\sum h$ | 0.848 | 0.805 |
| Imageness 표준편차 | $h$의 표준편차 | 0.047 | 0.129 |
| 개별 잔차크기의 평균 | $\hat L(\vec v)$ | 0.711 | 0.774 |
| 개별 잔차크기의 표준편차 | $\|\vec v\|$의 표준편차 | 0.064 | 0.075 |
| 평균 잔차의 크기 | $\hat R(\vec v)$ | 0.000 | 0.000 |
| 잔차 크기로 가중한 방향 집중도 | $\hat\kappa$ | 0.000 | 0.000 |
| 잔차 크기로 가중한 방향 분산 | $\hat V$ | 1.000 | 1.000 |
| 잔차 전체의 분산 | $\operatorname{tr}(\hat\Sigma)$ | 0.509 | 0.605 |
| 노이즈에서 멀어짐 평균 (°) | $s$의 평균 | 52.214 | 43.719 |
| 노이즈에서 멀어짐 표준편차 (°) | $s$의 표준편차 | 4.055 | 11.916 |
| 노이즈에서 멀어짐과 잔차크기 상관 | Pearson 상관계수 | 0.431 | 0.705 |

전체 평균 방향을 추정한 표본과 잔차 집계 표본이 같으므로 평균 잔차는 수치 오차 수준에서 0이다. 따라서 가중 방향 집중도는 0, 가중 방향 분산은 1이다.

### 표 2. 두 인코더 사이 방향 관계

| 추정모수(의미) | 추정량 | 이미지 | 텍스트 | 각도 (°) |
|---|---|---|---|---:|
| 평균–평균 | $\arccos(\hat{\vec r}_I^\top\hat{\vec r}_T)$ | $\hat{\vec r}_I$ | $\hat{\vec r}_T$ | 77.857 |
| 평균–노이즈 | $\arccos(\hat{\vec r}_I^\top\hat{\vec b}_T)$ | $\hat{\vec r}_I$ | $\hat{\vec b}_T$ | 76.624 |
| 평균–Imageness | $\arccos(\hat{\vec r}_I^\top\hat{\vec m}_T)$ | $\hat{\vec r}_I$ | $\hat{\vec m}_T$ | 91.663 |
| 노이즈–평균 | $\arccos(\hat{\vec b}_I^\top\hat{\vec r}_T)$ | $\hat{\vec b}_I$ | $\hat{\vec r}_T$ | 78.717 |
| 노이즈–노이즈 | $\arccos(\hat{\vec b}_I^\top\hat{\vec b}_T)$ | $\hat{\vec b}_I$ | $\hat{\vec b}_T$ | 76.019 |
| 노이즈–Imageness | $\arccos(\hat{\vec b}_I^\top\hat{\vec m}_T)$ | $\hat{\vec b}_I$ | $\hat{\vec m}_T$ | 93.643 |
| Imageness–평균 | $\arccos(\hat{\vec m}_I^\top\hat{\vec r}_T)$ | $\hat{\vec m}_I$ | $\hat{\vec r}_T$ | 89.040 |
| Imageness–노이즈 | $\arccos(\hat{\vec m}_I^\top\hat{\vec b}_T)$ | $\hat{\vec m}_I$ | $\hat{\vec b}_T$ | 90.670 |
| Imageness–Imageness | $\arccos(\hat{\vec m}_I^\top\hat{\vec m}_T)$ | $\hat{\vec m}_I$ | $\hat{\vec m}_T$ | 87.745 |

두 평면의 비교에는 다음 행렬식 기반 코사인 정의를 사용한다.

$$\frac{|(\hat{\vec r}_I^\top\hat{\vec r}_T)(\hat{\vec b}_I^\top\hat{\vec b}_T)-(\hat{\vec r}_I^\top\hat{\vec b}_T)(\hat{\vec b}_I^\top\hat{\vec r}_T)|}{\sqrt{1-\hat\gamma_I^2}\sqrt{1-\hat\gamma_T^2}}.$$

값은 **0.010**, 이 정의에 대응하는 각도는 **89.401°**이다.

### 그림 1. 2×2 히스토그램

![그림 1](COCO_VIT-L_14/figure1.png)

### 그림 2. 1×2 산점도

![그림 2](COCO_VIT-L_14/figure2.png)

### 그림 3. 두 평면과 단위초구 위 호

![그림 3](COCO_VIT-L_14/figure3.png)

각 인코더의 평균–노이즈 각도를 보존하고, 네 방향의 인코더 간 내적 오차를 최소화하여 3차원에 배치했다. 표 2는 원래 768차원의 측정값이며 그림 3은 시각화를 위한 근사이다.

인코더 간 코사인 근사의 RMSE: 0.152.

### 분포의 의미

이미지의 노이즈에서 멀어짐과 잔차크기 상관은 0.431, 텍스트는 0.705이다.

같은 산점도 위치의 출력도 서로 다른 잔차 방향을 가질 수 있다. 잔차크기는 평균·노이즈 평면으로 설명한 뒤 남는 성분의 양을 나타낸다.

$$\operatorname{tr}(\hat\Sigma)=\frac1N\sum\|\vec v\|^2-\left\|\frac1N\sum\vec v\right\|^2.$$

잔차크기의 표준편차는 이미지 0.064, 텍스트 0.075이며, 잔차 전체의 분산은 각각 0.509, 0.605이다. 전자는 길이의 변동을, 후자는 잔차 벡터 전체의 퍼짐을 나타낸다.

### 재현

`C:/Users/USER/anaconda3/envs/torch_ev/python.exe D:/Oblique/code/analysis/COCO_VIT-L_14/decomposition.py`

ViT-L/14@336px로 train+val 이미지·캡션·노이즈를 인코딩하고 별도 캐시에 저장한다. 캐시가 있으면 읽어 figure1.png, figure2.png, figure3.png를 갱신한다.
<!-- end experiment -->

<a id="COCO_VIT-L_14_224-decomposition"></a>

<!-- experiment COCO_VIT-L_14_224/decomposition -->
## COCO val2017 - ViT-L-14 224px 분해 결과

### 모델과 자료

- 모델: ViT-L-14, OpenAI CLIP, 224px, 출력 768차원.
- 표본: COCO val2017, 이미지 출력 5,000개, 텍스트 출력 25,014개. 각 출력을 단위 정규화한다.
- 이미지 노이즈: 224×224 RGB 균등분포 [0,1) 1,000개, SeedSequence([0,1101]). 모델의 이미지 정규화를 적용한다.
- 텍스트 노이즈: 본문 token 수를 각각 맞춘 random token 25,014개, seed 0. 특수 token 위치와 padding을 유지하고 특수 ID를 제외한 어휘에서 추출한다. 평균 본문 길이 11.5338.
- CIFAR는 클래스 프롬프트 각각 한 개, A-OKVQA는 질문–보기 4개씩, COCO는 전체 캡션을 사용한다. A-OKVQA 이미지 출력은 질문별 표본이므로 같은 영상이 반복될 수 있다.
- 각 모달리티의 전체 표본으로 평균 방향을, 같은 인코더의 입력 노이즈 출력으로 노이즈 방향을 구한다. 기존 COCO와 같은 비직교 3항 분해를 적용한다.
- 소수점 네 자리, 표준편차는 전체 표본 수 기준. 그림은 전체 표본을 표시한다.
- 데이터 캐시: `cache\clip\coco_val_vitl14_224/embeddings.npz`. 이미지 노이즈: `cache\clip\decomposition_noise_vit-l-14\image_noise.npy`. 텍스트 노이즈: `cache\clip\coco_val_vitl14_224\random_token_noise.npy`.
- 체크포인트 SHA-256: `b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836`.

### 표 1. 인코더별 추정량

| 추정모수(의미) | 추정량 | 이미지 | 텍스트 |
|---|---|---:|---:|
| 데이터 집중도 | $\hat R=\|\hat{\vec\mu}\|$ | 0.7035 | 0.5940 |
| 노이즈 집중도 | $\|\hat{\bar{\vec u}}\|$ | 0.9948 | 0.6964 |
| 평균–노이즈 방향 코사인 | $\hat\gamma=\hat{\vec r}^\top\hat{\vec b}$ | 0.5819 | 0.7150 |
| 평균–노이즈 방향 각도 (°) | $\hat\theta$ | 54.4152 | 44.3590 |
| 단위초구 위 호의 길이 (rad) | $\hat\theta$ | 0.9497 | 0.7742 |
| Conformity–imageness 각도 (°) | $\arccos(\hat{\vec r}^\top\hat{\vec m})$ | 62.7924 | 67.8205 |
| 평균 방향 좌표의 평균 | $\frac1N\sum\alpha$ | 0.7035 | 0.5940 |
| 평균 방향 좌표의 표준편차 | $\alpha$의 표준편차 | 0.0645 | 0.0963 |
| 노이즈 방향 좌표의 평균 | $\frac1N\sum\beta$ | 0.0000 | 0.0000 |
| 노이즈 방향 좌표의 표준편차 | $\beta$의 표준편차 | 0.0538 | 0.1769 |
| 평균 방향 정렬의 평균 | $\frac1N\sum\vec u^\top\hat{\vec r}$ | 0.7035 | 0.5940 |
| 노이즈 방향 코사인의 평균 | $\frac1N\sum\vec u^\top\hat{\vec b}$ | 0.4093 | 0.4247 |
| Conformity 평균 | $\frac1N\sum C$ | 0.4948 | 0.3528 |
| Imageness 평균 | $\frac1N\sum h$ | 0.8517 | 0.7970 |
| Imageness 표준편차 | $h$의 표준편차 | 0.0445 | 0.1246 |
| 개별 잔차크기의 평균 | $\hat L(\vec v)$ | 0.7033 | 0.7852 |
| 개별 잔차크기의 표준편차 | $\|\vec v\|$의 표준편차 | 0.0632 | 0.0738 |
| 평균 잔차의 크기 | $\hat R(\vec v)$ | 0.0000 | 0.0000 |
| 잔차 크기로 가중한 방향 집중도 | $\hat\kappa$ | 0.0000 | 0.0000 |
| 잔차 크기로 가중한 방향 분산 | $\hat V$ | 1.0000 | 1.0000 |
| 잔차 전체의 분산 | $\operatorname{tr}(\hat\Sigma)$ | 0.4986 | 0.6220 |
| 노이즈에서 멀어짐 평균 (°) | $s$의 평균 | 54.5468 | 45.7693 |
| 노이즈에서 멀어짐 표준편차 (°) | $s$의 표준편차 | 3.6892 | 12.3636 |
| 노이즈에서 멀어짐과 잔차크기 상관 | Pearson 상관계수 | 0.3715 | 0.6987 |

전체 평균 방향을 추정한 표본과 잔차 집계 표본이 같으므로 평균 잔차는 수치 오차 수준에서 0이다. 따라서 가중 방향 집중도는 0, 가중 방향 분산은 1이다.

### 표 2. 두 인코더 사이 방향 관계

| 추정모수(의미) | 추정량 | 이미지 | 텍스트 | 각도 (°) |
|---|---|---|---|---:|
| 평균–평균 | $\arccos(\hat{\vec r}_I^\top\hat{\vec r}_T)$ | $\hat{\vec r}_I$ | $\hat{\vec r}_T$ | 78.1582 |
| 평균–노이즈 | $\arccos(\hat{\vec r}_I^\top\hat{\vec b}_T)$ | $\hat{\vec r}_I$ | $\hat{\vec b}_T$ | 76.7201 |
| 평균–Imageness | $\arccos(\hat{\vec r}_I^\top\hat{\vec m}_T)$ | $\hat{\vec r}_I$ | $\hat{\vec m}_T$ | 91.8595 |
| 노이즈–평균 | $\arccos(\hat{\vec b}_I^\top\hat{\vec r}_T)$ | $\hat{\vec b}_I$ | $\hat{\vec r}_T$ | 79.9793 |
| 노이즈–노이즈 | $\arccos(\hat{\vec b}_I^\top\hat{\vec b}_T)$ | $\hat{\vec b}_I$ | $\hat{\vec b}_T$ | 75.6947 |
| 노이즈–Imageness | $\arccos(\hat{\vec b}_I^\top\hat{\vec m}_T)$ | $\hat{\vec b}_I$ | $\hat{\vec m}_T$ | 95.5548 |
| Imageness–평균 | $\arccos(\hat{\vec m}_I^\top\hat{\vec r}_T)$ | $\hat{\vec m}_I$ | $\hat{\vec r}_T$ | 88.0444 |
| Imageness–노이즈 | $\arccos(\hat{\vec m}_I^\top\hat{\vec b}_T)$ | $\hat{\vec m}_I$ | $\hat{\vec b}_T$ | 91.0891 |
| Imageness–Imageness | $\arccos(\hat{\vec m}_I^\top\hat{\vec m}_T)$ | $\hat{\vec m}_I$ | $\hat{\vec m}_T$ | 85.9647 |

두 평면의 비교에는 다음 행렬식 기반 코사인 정의를 사용한다.

$$\frac{|(\hat{\vec r}_I^\top\hat{\vec r}_T)(\hat{\vec b}_I^\top\hat{\vec b}_T)-(\hat{\vec r}_I^\top\hat{\vec b}_T)(\hat{\vec b}_I^\top\hat{\vec r}_T)|}{\sqrt{1-\hat\gamma_I^2}\sqrt{1-\hat\gamma_T^2}}.$$

값은 **0.0189**, 이 정의에 대응하는 각도는 **88.9182°**이다.

### 그림 1. 2×2 히스토그램

![그림 1](COCO_VIT-L_14_224/figure1.png)

### 그림 2. 1×2 산점도

![그림 2](COCO_VIT-L_14_224/figure2.png)

### 그림 3. 두 평면과 단위초구 위 호

![그림 3](COCO_VIT-L_14_224/figure3.png)

각 인코더의 평균–노이즈 각도를 보존하고, 네 방향의 인코더 간 내적 오차를 최소화하여 3차원에 배치했다. 표 2는 원래 임베딩 차원의 측정값이며 그림 3은 시각화를 위한 근사이다.

인코더 간 코사인 근사의 RMSE: 0.1598.

### 분포의 의미

이미지의 노이즈에서 멀어짐과 잔차크기 상관은 0.3715, 텍스트는 0.6987이다.

같은 산점도 위치의 출력도 서로 다른 잔차 방향을 가질 수 있다. 잔차크기는 평균·노이즈 평면으로 설명한 뒤 남는 성분의 양을 나타낸다.

$$\operatorname{tr}(\hat\Sigma)=\frac1N\sum\|\vec v\|^2-\left\|\frac1N\sum\vec v\right\|^2.$$

잔차크기의 표준편차는 이미지 0.0632, 텍스트 0.0738이며, 잔차 전체의 분산은 각각 0.4986, 0.6220이다. 전자는 길이의 변동을, 후자는 잔차 벡터 전체의 퍼짐을 나타낸다.

### 재현

`python D:\Oblique\code\analysis\COCO_VIT-L_14_224\decomposition.py`

같은 데이터의 평균·입력 노이즈 방향으로 3항을 분해하고 표 2개와 그림 3개를 생성한다. 입력 노이즈 캐시는 cache/ 아래에 저장한다.
<!-- end experiment -->

<a id="COCO_VIT-L_14_224-modality_gap-report"></a>

<!-- experiment COCO_VIT-L_14_224/modality_gap/report -->
## COCO_VIT-L_14_224: modality gap 재현

COCO val2017 이미지 5,000장과 캡션 25,014개 전체를 후보로 사용했다. 검색 1위 캡션이 해당 영상의 캡션이면 정답으로 집계한다. 강건성은 이동 후 잡음 없는 예측과 잡음 추가 후 예측의 정확한 캡션 ID 일치율이다. 임계값은 중심화한 텍스트 행렬의 원래 특이값에 적용한다. 각 잡음 수준에서 100회, seed 2026, 이동값 사이에 동일한 잡음을 사용한다. 그림 1은 임계값에 따른 정확도·강건성, 그림 2는 중심화 임베딩과 gap의 코사인, 그림 3은 gap 변화 곡선이다.

모델 가중치는 고정했다. CLIP은 OpenAI 224px 체크포인트, SigLIP은 timm ViT-B-16-SigLIP WebLI 체크포인트를 사용했다. 논문에 세부 pretrained 식별자가 생략되어 있어 이 선택을 재현 조건으로 명시한다.

표의 accuracy와 robustness는 0~1 비율이다. step=0.0000은 원본, step=1.0000은 계산한 gap 방향 전체 이동이다.

| 잡음 표준편차 | epsilon | 이동 계수 | gap 크기 | clean_accuracy | noisy_accuracy | robustness_exact_caption | robustness_image_group |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0100 | 0.0000 | 0.0000 | 0.8223 | 0.5610 | 0.4977 | 0.5021 | 0.6234 |
| 0.0100 | 0.0000 | 1.0000 | 0.8223 | 0.5610 | 0.4977 | 0.5021 | 0.6234 |
| 0.0100 | 1.0000 | 0.0000 | 0.8223 | 0.5610 | 0.4977 | 0.5021 | 0.6234 |
| 0.0100 | 1.0000 | 1.0000 | 0.6257 | 0.5616 | 0.5084 | 0.5359 | 0.6505 |
| 0.0100 | 2.0000 | 0.0000 | 0.8223 | 0.5610 | 0.4977 | 0.5021 | 0.6234 |
| 0.0100 | 2.0000 | 1.0000 | 0.5730 | 0.5612 | 0.5110 | 0.5454 | 0.6590 |
| 0.0100 | 5.0000 | 0.0000 | 0.8223 | 0.5610 | 0.4977 | 0.5021 | 0.6234 |
| 0.0100 | 5.0000 | 1.0000 | 0.4988 | 0.5510 | 0.5084 | 0.5579 | 0.6661 |
| 0.0100 | 10.0000 | 0.0000 | 0.8223 | 0.5610 | 0.4977 | 0.5021 | 0.6234 |
| 0.0100 | 10.0000 | 1.0000 | 0.3525 | 0.4740 | 0.4382 | 0.5541 | 0.6432 |
| 0.0100 | 15.0000 | 0.0000 | 0.8223 | 0.5610 | 0.4977 | 0.5021 | 0.6234 |
| 0.0100 | 15.0000 | 1.0000 | 0.2693 | 0.3914 | 0.3678 | 0.5477 | 0.6188 |
| 0.0100 | 20.0000 | 0.0000 | 0.8223 | 0.5610 | 0.4977 | 0.5021 | 0.6234 |
| 0.0100 | 20.0000 | 1.0000 | 0.2312 | 0.3594 | 0.3341 | 0.5561 | 0.6171 |
| 0.0200 | 0.0000 | 0.0000 | 0.8223 | 0.5610 | 0.3659 | 0.2617 | 0.4041 |
| 0.0200 | 0.0000 | 1.0000 | 0.8223 | 0.5610 | 0.3659 | 0.2617 | 0.4041 |
| 0.0200 | 1.0000 | 0.0000 | 0.8223 | 0.5610 | 0.3659 | 0.2617 | 0.4041 |
| 0.0200 | 1.0000 | 1.0000 | 0.6257 | 0.5616 | 0.3907 | 0.2929 | 0.4372 |
| 0.0200 | 2.0000 | 0.0000 | 0.8223 | 0.5610 | 0.3659 | 0.2617 | 0.4041 |
| 0.0200 | 2.0000 | 1.0000 | 0.5730 | 0.5612 | 0.3963 | 0.3006 | 0.4454 |
| 0.0200 | 5.0000 | 0.0000 | 0.8223 | 0.5610 | 0.3659 | 0.2617 | 0.4041 |
| 0.0200 | 5.0000 | 1.0000 | 0.4988 | 0.5510 | 0.3998 | 0.3105 | 0.4533 |
| 0.0200 | 10.0000 | 0.0000 | 0.8223 | 0.5610 | 0.3659 | 0.2617 | 0.4041 |
| 0.0200 | 10.0000 | 1.0000 | 0.3525 | 0.4740 | 0.3514 | 0.3100 | 0.4317 |
| 0.0200 | 15.0000 | 0.0000 | 0.8223 | 0.5610 | 0.3659 | 0.2617 | 0.4041 |
| 0.0200 | 15.0000 | 1.0000 | 0.2693 | 0.3914 | 0.2981 | 0.3035 | 0.4017 |
| 0.0200 | 20.0000 | 0.0000 | 0.8223 | 0.5610 | 0.3659 | 0.2617 | 0.4041 |
| 0.0200 | 20.0000 | 1.0000 | 0.2312 | 0.3594 | 0.2702 | 0.3073 | 0.3936 |

논문의 잡음 범례 σ²와 본문의 σ 표기에 차이가 있어, 여기서는 실제 입력한 표준편차로 표기한다. COCO 부록의 원래 특이값 임계값과 본문에 서술된 분산 백분율의 대응은 저자 코드로 추가 확인할 항목이다.

출처: https://arxiv.org/html/2603.29080v2
<!-- end experiment -->

<a id="modality_gap_reproduction"></a>

<!-- experiment ./modality_gap_reproduction -->
## Chowers et al. (CVPR 2026) 재현

CIFAR-10·CIFAR-100·A-OKVQA 본문과 ImageNet·MS-COCO 부록을 대상으로 한다. 현재 완료한 계산과 데이터 접근이 필요한 항목을 구분해 기록했다.

### 원문·모델·폴더

원문: [Is the Modality Gap a Bug or a Feature? A Robustness Perspective](https://arxiv.org/html/2603.29080v2). 로컬 본문 PDF와 arXiv v2의 부록 19쪽을 대조했다. 논문은 CIFAR-10(ViT-L/14), CIFAR-100(ViT-B/16), A-OKVQA(ViT-B/16·SigLIP), ImageNet(ViT-B/16·ViT-L/14·SigLIP), MS-COCO(ViT-L/14·SigLIP)를 해당 강건성 실험에 사용한다.

산출물: `results/analysis/by_model/<데이터셋>_<모델>/modality_gap/`의 `reproduce.py`, `metrics.csv`, `figure*.png`. 임베딩은 `cache/clip/`, 원본 데이터는 `data/`, 체크포인트는 `ckpt/`에 저장한다. A-OKVQA 문장 변경 실행 코드는 `code/utils/modality_gap_rephrasing.py`이고 결과는 같은 모델 폴더에 모인다.

### 기존 형식의 3항 분해 산출물

각 모델 폴더 최상위에 `decomposition.py`, `figure1.png`, `figure2.png`, `figure3.png`를 생성했다. 기존 COCO와 같은 평균·입력 노이즈·잔차 분해, 추정량 표 2개, 히스토그램·산점도·두 평면 그림 3개이며 수치는 소수점 네 자리다.


COCO 224px 결과는 `COCO_VIT-L_14_224`, 기존 336px 결과는 `COCO_VIT-L_14`에 저장한다. 입력 노이즈 인코딩과 원본 임베딩은 cache/에 저장하며 Git 업로드에서 제외한다.

### Gaussian 결과

아래 수치는 저장된 소수점 네 자리 비율을 백분율로 표시했다. 원본과 전체 gap 이동을 비교한다.

| 모델 | 잡음 표준편차 | 원본 정확도 (%) | 이동 후 정확도 (%) | 원본 예측 유지율 (%) | 이동 후 예측 유지율 (%) |
| --- | --- | --- | --- | --- | --- |
| CIFAR10_VIT-L_14 | 0.0000 | 95.2000 | 95.2000 | 100.0000 | 100.0000 |
| CIFAR10_VIT-L_14 | 0.0225 | 59.4100 | 84.8400 | 60.2600 | 86.3800 |
| CIFAR100_VIT-B_16 | 0.0000 | 68.4000 | 68.4000 | 100.0000 | 100.0000 |
| CIFAR100_VIT-B_16 | 0.0225 | 29.2400 | 44.6900 | 32.4300 | 50.9400 |
| AOKVQA_VIT-B_16 | 0.0000 | 57.2900 | 57.2900 | 100.0000 | 100.0000 |
| AOKVQA_VIT-B_16 | 0.0225 | 39.5300 | 51.2600 | 46.1900 | 68.5000 |
| AOKVQA_SigLIP_VIT-B_16 | 0.0000 | 58.9500 | 58.9500 | 100.0000 | 100.0000 |
| AOKVQA_SigLIP_VIT-B_16 | 0.0225 | 40.1300 | 52.1900 | 47.0400 | 68.5800 |

### A-OKVQA 문장 변경

| 모델 | 원본 정확도 (%) | 이동 후 정확도 (%) |
| --- | --- | --- |
| AOKVQA_VIT-B_16 | 61.3400 | 81.5600 |
| AOKVQA_SigLIP_VIT-B_16 | 61.4400 | 85.6400 |

### MS-COCO 부록

잡음 표준편차 0.0100. threshold=0.0000은 전체 텍스트 공간에 직교하는 방향이며, full rank에서는 이동량이 수치 오차 수준이다. threshold를 키우면 더 많은 방향으로 이동하며 정확도와 강건성의 교환 관계가 생긴다.

| 모델 | 특이값 임계값 | 잡음 없는 정확도 (%) | 잡음 추가 정확도 (%) | 예측 유지율 (%) |
| --- | --- | --- | --- | --- |
| COCO_VIT-L_14_224 | 0.0000 | 56.1000 | 49.7700 | 50.2100 |
| COCO_VIT-L_14_224 | 2.0000 | 56.1200 | 51.1000 | 54.5400 |
| COCO_VIT-L_14_224 | 5.0000 | 55.1000 | 50.8400 | 55.7900 |
| COCO_SigLIP_VIT-B_16 | 0.0000 | 65.4600 | 56.2000 | 46.2500 |
| COCO_SigLIP_VIT-B_16 | 2.0000 | 64.8800 | 57.9500 | 51.4200 |
| COCO_SigLIP_VIT-B_16 | 5.0000 | 59.9400 | 55.3000 | 58.4200 |

### 결과 해석

CIFAR와 A-OKVQA의 Gaussian 실험에서는 정확한 직교 방향으로 이동할 때 잡음 없는 예측을 유지하면서 잡음 강건성이 증가했다. COCO에서는 특이값 임계값을 높여 이동량을 늘리면 강건성 상승과 함께 잡음 없는 검색 정확도가 낮아지는 구간이 나타났다. A-OKVQA 문장 변경은 전체 이동보다 중간 이동에서 정확도가 더 높을 수 있으므로, 전체 이동 결과와 전체 곡선을 함께 기록했다. 모든 실험은 인코더 가중치를 고정한 후처리 평가다.

### 재현 조건과 남은 항목

- OpenAI CLIP ViT-B/16·ViT-L/14는 224px, SigLIP은 ViT-B/16 WebLI 224px을 사용했다. 기존 COCO ViT-L/14@336px 캐시와 구분해 새로 추출했다. 저자의 정확한 pretrained 식별자는 본문에 생략되어 있다.
- 최초 임베딩만 단위 정규화한다. 이동 후 점수는 `image·text − ||text||² / 2`이며, 후보 사이에 공통인 영상 제곱 노름을 생략한 제곱 유클리드 거리 순위다.
- 본문 그림의 잡음 표기를 표준편차로 해석했다. 부록의 σ² 범례를 문자 그대로 해석하면 다른 조건이 되므로 저자 코드 확인 항목으로 남겼다.
- A-OKVQA는 질문별 PCA 및 train·validation 답변 목록을 구현 선택으로 명시했다.
- ImageNet 원본은 `data/imagenet`에 다운로드하도록 준비했다. 공식 서버 연결 시간초과, 공식 Hugging Face 저장소는 기존 계정에 403을 반환했다. 계정 접근 동의 후 `code/utils/prepare_imagenet_validation.py`로 50,000장을 받고 모델별 실행 코드에 연결한다.
- ImageNet Fig. 13·18 및 Fig. 15의 400개 원문 프롬프트 실험은 대기 상태다. ImageNet의 분산 5% 임계값 정의도 원문 그림과 추가 대조할 항목이다. Fig. 15의 정확한 프롬프트 목록은 원문에 제공되지 않았다.
- 따라서 현재 결과는 명시한 체크포인트·분할·잡음 해석에서 실행한 재현 결과다. ImageNet까지의 전체 완료 여부는 위 대기 항목과 함께 판단한다.
<!-- end experiment -->

<a id="NIH_Carzero_OnlyEnc-decomposition"></a>

<!-- experiment NIH_Carzero_OnlyEnc/decomposition -->
## NIH CARZero 인코더의 평균–노이즈 기하와 3항 분해

### 1. 분석 목적과 조건

NIH 이미지와 텍스트의 인코더 출력을 평균 방향, 노이즈 방향, 두 방향이 만드는 평면 밖 잔차로 분해한다. 평균 방향의 집중과 개별 표본의 변동을 구분하고, 노이즈 방향과 잔차의 관계를 두 인코더에서 비교한다.

| 항목 | 이미지 | 텍스트 |
|---|---|---|
| 인코더 | ViT-B/16 | BioClinicalMPBERT |
| 분석 표본 | NIH 전체 영상 112,120개 | No Finding 포함 15항목 × 10템플릿 × 긍정·부정, 총 300문장 |
| 노이즈 참조 | 1채널 균등노이즈 1,000개 | 기준 문장별 본문 토큰 수를 유지한 무작위 token 300개 |
| 분석 출력 | Fusion 전 768차원 전역 출력의 단위벡터 | Fusion 전 768차원 전역 출력의 단위벡터 |

이미지 노이즈는 1채널 U(0,1)에서 생성하고 모델 입력에 맞춰 세 채널에 동일하게 복제했다. 텍스트 노이즈는 300개 문장 각각의 본문 토큰을 tokenizer의 특수 토큰을 제외한 어휘에서 균등·복원추출했다. 원문의 특수 토큰, attention mask, padding을 유지하여 기준 문장과 노이즈의 토큰 수 분포를 정확히 맞췄다. 무작위 생성의 seed는 0이다.

각 인코더의 전체 표본과 노이즈 참조에서 각각 기준 방향을 추정했다. 결과는 원래 표본 사이의 기하를 기술한다. 입력 노이즈 강도에 따른 변화는 별도의 실험으로 구분한다.

### 2. 정의와 분해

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

### 3. 평균–노이즈 각도와 잔차 분포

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

#### 분포 그림

가로축은 평면에 투영한 방향과 노이즈 방향 사이의 부호 있는 각도이며, 다음 값을 도 단위로 표시한다.

$$
\operatorname{atan2}\!\left(\frac{c-\hat\gamma\vec u^\top\hat{\vec b}}{\sqrt{1-\hat\gamma^2}},\ \vec u^\top\hat{\vec b}\right).
$$

0°는 노이즈 방향, 세로 점선은 평균 방향이다. 산점도의 세로축은 잔차 크기 $\|\vec v\|$이다. 보조 눈금은 출력과 평면 사이 각도이며 평균–노이즈 각도 $\hat\theta$와 구분한다.

![그림 1. 평면 방향각과 잔차 크기 분포](NIH_Carzero_OnlyEnc/figure1.png)

![그림 2. 평면 방향각과 잔차 크기의 관계](NIH_Carzero_OnlyEnc/figure2.png)

### 4. 노이즈 방향과 잔차의 관계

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

### 5. 두 인코더의 관계와 점수 기여

| 방향 쌍 | 각도 (°) |
|---|---:|
| $\hat{\vec r}_I$, $\hat{\vec r}_T$ | 80.611 |
| $\hat{\vec r}_I$, $\hat{\vec b}_T$ | 87.427 |
| $\hat{\vec b}_I$, $\hat{\vec r}_T$ | 83.369 |
| $\hat{\vec b}_I$, $\hat{\vec b}_T$ | 87.274 |

![그림 3. 각 인코더의 평균–노이즈 평면과 단위초구 위 호](NIH_Carzero_OnlyEnc/figure3.png)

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

### 6. 선행연구와의 연결

[Mind the Gap]의 출력 집중과 모달리티 간 간격 관점에, 현재 분석은 별도로 추정한 노이즈 방향의 위치를 더한다. [Double-Ellipsoid]의 평균 코사인 conformity는 $C=\hat R c$에 연결되며, 현재 분해는 평균 방향 정렬에 함께 섞이는 노이즈 방향 성분과 잔차를 구분한다.

[A4D]는 공격에 따른 임베딩 이동과 텍스트별 코사인 반응을 이용한다(§3.2–3.4, Fig. 4). 현재 분해는 그 점수 변화를 평균 방향·노이즈 방향·잔차의 투영으로 나누어 기술하는 근거를 제공한다. [Whitened CLIP]의 손상 분석은 whitening 이후 크기를 사용한다(§4.2, Fig. 3). 현재의 평면 밖 잔차와 비교할 때 각각의 크기를 정의한 공간을 구분한다.

[Mind the Gap]: </D:/Oblique/reference/Theory/Mind the Gap Understanding the Modality Gap in Multi-modal Contrastive Representation Learning.pdf>
[Double-Ellipsoid]: </D:/Oblique/reference/Theory/The Double-Ellipsoid Geometry of CLIP.pdf>
[A4D]: </D:/Oblique/reference/Application/A Classifier-Agnostic Zero-Shot Adversarial Attack Dection via CLIP.pdf>
[Whitened CLIP]: </D:/Oblique/reference/Application/Whitened CLIP as a Likelihood Surrogate of Images and Captions.pdf>
<!-- end experiment -->

<a id="NIH_Carzero_OnlyEnc-uncertainty-boundary_report"></a>

<!-- experiment NIH_Carzero_OnlyEnc/uncertainty/boundary_report -->
## 고정 임베딩: 결정경계 변동 직접 재집계

저장된 CARZero 기본 이미지 임베딩, 환자 bootstrap 선형 head 5개, feature dropout head 1개를 사용했다. 추가 학습 없이 official test 25,596장 × 15항목을 다시 계산했다. MC dropout은 확률 0.2000, 50회, seed 20261129다. 이번 표는 MI·엔트로피 대신 결정경계 변동을 직접 보고한다.

### 정의

표준화 입력 z=(x−μ)/σ와 logit zᵀw+b에 대해 원래 단위 임베딩 좌표계의 경계 법선은 w/σ다. 부호 있는 거리 d=(zᵀw+b)/||w/σ||로 계산했다. 이는 임베딩 공간의 유클리드 초평면 거리다. 구면 위 호 길이와 구분한다.

MC dropout은 표본별 mask k를 적용하여 d=((z⊙k)ᵀw+b)/||(k⊙w)/σ||를 계산했다. 표본마다 mask가 다르므로 각 표본에서 발생한 유효 결정경계의 분포다.

- 거리 표준편차: 각 영상·항목의 d가 head/mask에 따라 변하는 정도.
- 판단 불일치율: 서로 다른 두 head/mask를 뽑았을 때 판단이 다른 비율 2 n+ n−/[M(M−1)].
- 소수 판단 비율: min(n+,n−)/M.
- 실제 오류: 평균 sigmoid 확률의 0.5000 판단과 실제 라벨을 비교.
- A=1−h와 E=학습 단위 잔차 방향 20-NN 코사인 거리는 이전 계산을 유지했다. No Finding의 양성은 무소견이다.

표의 상관은 항목별 Spearman을 15항목 평균했다. 그림은 영상별로 항목의 거리 표준편차를 먼저 평균했다.

### 결과

| method | distance_std_mean | distance_std_A_corr | distance_std_E_corr | distance_std_error_AUROC | pair_disagreement_mean | pair_disagreement_A_corr | pair_disagreement_E_corr | pair_disagreement_error_AUROC |
|---|---|---|---|---|---|---|---|---|
| ensemble | 0.0078 | -0.0006 | 0.0350 | 0.3790 | 0.0158 | 0.0701 | 0.0052 | 0.5579 |
| mc_dropout | 0.0102 | 0.7423 | -0.0615 | 0.5447 | 0.0148 | 0.0947 | 0.0006 | 0.5966 |

### 일치한 판단의 오류

| method | M | unanimous_count | unanimous_wrong | total_errors |
|---|---|---|---|---|
| ensemble | 5 | 371365 | 27882 | 33489 |
| mc_dropout | 50 | 360326 | 23589 | 33209 |

모든 head/mask가 같은 판단을 한 경우에도 실제 오류가 남았다. 경계의 일치는 모델들이 공유하는 표현의 정확성을 보증하는 근거와 구분해야 한다. 반대로 경계 변동과 오류가 연결되면 선택한 head 분포에서 오류 위험의 지표로 활용할 수 있다. 관측의 aleatoric 및 학습 근거 부족이라는 원인은 이 실험의 직접 측정량과 구분한다.

![경계 변동](NIH_Carzero_OnlyEnc/uncertainty/boundary.png)

항목별 결과는 boundary_metrics.csv, 표본별 결과는 cache/carzero/nih/uncertainty/boundary.npz에 저장했다. 학습 조건은 9개 가중치 학습 절에 기록했다.


### 재분석 결론

- ensemble: 전체 오류 33,489개 중 모든 판단이 일치한 오류 27,882개 (83.2572%).
- mc_dropout: 전체 오류 33,209개 중 모든 판단이 일치한 오류 23,589개 (71.0319%).

위 비율은 383,940개의 영상–항목 판단 전체에서 계산했다. 질환별 비율의 macro 평균과 집계 방식이 다르다.

MC dropout의 거리 표준편차는 A와 0.7423, E와 −0.0615의 상관을 보였다. Ensemble은 A와 −0.0006, E와 0.0350이다. 같은 고정 표현에서도 결정경계를 생성하는 방식에 따라 기하와의 관계가 크게 달랐다. 이 결과는 노이즈 평면 위치가 실제 원인이라는 인과 결론보다, dropout 기반 경계 변동이 해당 좌표와 강하게 연관된다는 관측으로 보고한다.

판단 불일치율의 오류 탐지 AUROC는 ensemble 0.5579, MC dropout 0.5966이다. 경계 거리 표준편차는 각각 0.3790, 0.5447이다. 큰 변동을 높은 오류 위험으로 읽는 방향 그대로 평가했다. Ensemble에서 0.3790이라는 결과는 거리 변동이 클수록 오류가 높다는 해석과 반대 방향이다. 지표의 부호를 사후 반전해 성능을 높이는 처리는 적용 범위에서 제외했다.

직전 MI 결과와 이번 직접 경계 결과의 차이는, MI가 확률과 sigmoid 변환의 위치까지 반영하며 경계까지의 기하 거리 변동과 다른 값을 측정한다는 점을 드러낸다. 이번 실험의 결론은 고정 표현 위 결정경계 변동이라는 측정 대상과, aleatoric·epistemic의 원인 해석을 구분해야 한다는 것이다. 기하 지표의 원인 해석 역시 관측 변화·학습 근거 변화로 검증하는 범위로 유지한다.
<!-- end experiment -->

<a id="NIH_Carzero_OnlyEnc-uncertainty-geometry_error"></a>

<!-- experiment NIH_Carzero_OnlyEnc/uncertainty/geometry_error -->
## 임베딩 기하와 실제 오류율

CARZero 기본 인코더 출력과 기존 A=1-h, E=학습 잔차 방향 20-NN 평균 코사인 거리를 사용했다. 환자 분리된 NIH 공식 테스트 25,596장, 14질환+No Finding의 383,940판단이다.

오류의 기준은 이미 학습한 선형 head 5개 중 validation BCE가 가장 낮은 단일 head 3 (0부터 번호, validation BCE 0.1564)로 고정했다. 원본 CARZero 텍스트 내적 점수와 구분하여 이 평가 규칙을 명시한다. dropout 없이 한 번 추론하고 sigmoid 0.5000을 기준으로 라벨과 비교했다. Ensemble 평균·MI를 오류 기준으로 사용한 이전 표와 구분한다.

영상당 오류율은 실제 라벨과 다른 항목 수/15다. 전체 오류율은 8.7990%다. No Finding의 양성은 무소견이다. FP·FN은 각 항목의 존재 라벨에 대해 집계한다.

각 지표를 20개의 동일 표본 수 구간으로 나누고, 각 구간의 지표 평균과 실제 오류율을 표시했다. Spearman은 구간 평균이 아닌 개별 영상 25,596개에서 계산했다. 분류 임계값과 항목 빈도를 고정한 연관 분석이다. CSV에 구간별 FP·FN, FPR·FNR, 실제 양성 비율을 함께 기록했다.

| metric | Spearman | lowest_error_pct | highest_error_pct | lowest_FPR_pct | highest_FPR_pct | lowest_FNR_pct | highest_FNR_pct |
|---|---|---|---|---|---|---|---|
| A | 0.3007 | 4.9375 | 10.3935 | 2.0066 | 2.1534 | 41.9446 | 81.0784 |
| E | 0.0609 | 6.3646 | 8.4493 | 1.6145 | 1.8337 | 56.1939 | 77.4270 |

![기하와 오류율](NIH_Carzero_OnlyEnc/uncertainty/geometry_error.png)

### 해석

노이즈 쪽 평면 위치 A가 높을수록 오류율이 증가하는 경향이 나타났다. 개별 영상 Spearman은 0.3007이며 최하위·최상위 구간 오류율은 4.9375%와 10.3935%다. 해당 두 구간 FPR은 2.0066%와 2.1534%, FNR은 41.9446%와 81.0784%다. 오류 증가에는 FN 쪽 증가가 함께 관측된다. 구간별 질환 구성과 양성 비율도 달라질 수 있어 이를 통제한 인과 효과로 확대하는 해석과 구분한다.

잔차 방향 희귀도 E와 오류율의 상관은 0.0609로 약하다. 최하위·최상위 구간은 6.3646%와 8.4493%다. 중간 구간의 비단조 변화도 함께 확인해야 한다. 현재 전체 학습 잔차 방향 20-NN 거리의 오류 연관은 A보다 약하다.
<!-- end experiment -->

<a id="NIH_CheXzero-decomposition"></a>

<!-- experiment NIH_CheXzero/decomposition -->
## NIH · CheXzero ViT-B/32 · 인코더 고정 분해 결과

### 모델과 자료

- 공식 CheXzero 단일 체크포인트: best_64_0.0001_original_35000_0.864.pt. ViT-B/32, 224px, 512차원.
- NIH 공식 test 이미지 25,596장, 기존 15항목 × 긍정·부정 × 10템플릿 = 300문장.
- 이미지 노이즈: 224px 1ch 균등노이즈 1,000개, SeedSequence([0,1101]); 모델 입력 채널에 동일 값 복제.
- 텍스트 노이즈: 300문장 각각의 본문 토큰 수를 유지한 무작위 토큰, seed 0. 특수 토큰과 패딩 유지.
- 이미지·텍스트 인코더 고정. 각 모달리티의 전체 데이터 평균 및 노이즈 평균 방향을 한 번 계산해 고정.
- 기존 code/utils/three_term_decomposition.py의 분석·표·그림 함수를 그대로 사용.
- 이미지 임베딩과 이미지 노이즈는 앞선 A/E 분석과 동일.

### 표 1. 인코더별 추정량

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

### 표 2. 두 인코더 사이 방향 관계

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

### 그림 1. 2×2 히스토그램

![그림 1](NIH_CheXzero/figure1.png)

### 그림 2. 1×2 산점도

![그림 2](NIH_CheXzero/figure2.png)

### 그림 3. 두 평면과 단위초구 위 호

![그림 3](NIH_CheXzero/figure3.png)

각 인코더의 평균–노이즈 각도를 보존하고, 네 방향의 인코더 간 내적 오차를 최소화하여 3차원에 배치했다. 표 2는 원래 임베딩 차원의 측정값이며 그림 3은 시각화를 위한 근사이다.

인코더 간 코사인 근사의 RMSE: 0.0505.

### 분포의 의미

이미지의 노이즈에서 멀어짐과 잔차크기 상관은 -0.0519, 텍스트는 -0.0455이다.

같은 산점도 위치의 출력도 서로 다른 잔차 방향을 가질 수 있다. 잔차크기는 평균·노이즈 평면으로 설명한 뒤 남는 성분의 양을 나타낸다.

$$\operatorname{tr}(\hat\Sigma)=\frac1N\sum\|\vec v\|^2-\left\|\frac1N\sum\vec v\right\|^2.$$

잔차크기의 표준편차는 이미지 0.0536, 텍스트 0.0857이며, 잔차 전체의 분산은 각각 0.3063, 0.1256이다. 전자는 길이의 변동을, 후자는 잔차 벡터 전체의 퍼짐을 나타낸다.

### 재현

`python D:\Oblique\code\analysis\NIH_CheXzero\decomposition.py`

같은 데이터의 평균·입력 노이즈 방향으로 3항을 분해하고 표 2개와 그림 3개를 생성한다. 입력 노이즈 캐시는 cache/ 아래에 저장한다.
<!-- end experiment -->

<a id="NIH_CrossAttn-decomposition"></a>

<!-- experiment NIH_CrossAttn/decomposition -->
## NIH Cross-attention의 평균–노이즈 기하와 3항 분해

### 1. 분석 목적과 조건

같은 영상–텍스트 쌍에서 T2I와 I2T가 만드는 출력의 평균 방향, 노이즈 방향, 평면 밖 잔차를 비교한다. T2I는 텍스트를 query로 한 이미지 가중합이며, I2T는 이미지를 query로 한 텍스트 가중합이다. 두 방향 모두 마지막 cross-attention 가중합을 추출하여 단위벡터로 정규화했다. 추출 위치는 query 잔차 더하기·FFN·최종 정규화·MLP 이전이다.

NIH 전체 영상 112,120장의 실제 라벨별 항목 141,537개에 각각 무작위 긍정 문장 하나와 부정 문장 하나를 대응시켰다. 다중 라벨 영상의 중복을 유지하며 No Finding을 포함한다. 두 방향에 동일한 283,074쌍을 사용한다.

노이즈는 1채널 U(0,1) 영상 1,000장과 각 영상에 대응하는 무작위 token 문장 두 개로 구성된다. 모델 입력에 맞춰 세 채널에 동일하게 복제했다. 텍스트는 선정된 긍정·부정 문장의 본문 토큰 수를 유지하고 특수 토큰을 제외한 어휘에서 무작위로 추출했다. 특수 토큰과 padding은 유지했다. T2I·I2T에 같은 노이즈 2,000쌍을 입력했다.

### 2. 정의와 분해

각 방향의 단위 출력 $\vec u$에서 데이터 평균과 노이즈 평균을 각각 계산한다.

$$
\hat{\vec\mu}=\frac1N\sum\vec u,\quad \hat R=\|\hat{\vec\mu}\|,\quad
\hat{\vec r}=\hat{\vec\mu}/\hat R,\qquad
\hat{\bar{\vec u}}=\frac1K\sum\vec u,\quad
\hat{\vec b}=\hat{\bar{\vec u}}/\|\hat{\bar{\vec u}}\|.
$$

첫 번째 합은 영상–텍스트 쌍, 두 번째 합은 노이즈 쌍에 대한 합이다. 이후 정의는 T2I와 I2T에 각각 적용한다.

$$
\hat\gamma=\hat{\vec r}^\top\hat{\vec b}=\cos\hat\theta,\qquad
c=\vec u^\top\hat{\vec r},\qquad C=\hat R c.
$$

$$
\vec u=\alpha\hat{\vec r}+\beta\hat{\vec b}+\vec v,\qquad
\vec v^\top\hat{\vec r}=\vec v^\top\hat{\vec b}=0,
$$

$$
\alpha=\frac{c-\hat\gamma\vec u^\top\hat{\vec b}}{1-\hat\gamma^2},\qquad
\beta=\frac{\vec u^\top\hat{\vec b}-\hat\gamma c}{1-\hat\gamma^2}.
$$

### 3. T2I·I2T의 추정량

| 측정량 | T2I | I2T |
|---|---:|---:|
| 데이터 집중도 $\hat R$ | 0.628 | 0.688 |
| 노이즈 집중도 $\Vert\hat{\bar{\vec u}}\Vert$ | 0.998 | 0.955 |
| 평균–노이즈 코사인 $\hat\gamma$ | -0.073 | 0.637 |
| 평균–노이즈 각도 $\hat\theta$ (°) | 94.174 | 50.447 |
| 노이즈 방향 코사인의 평균 | -0.046 | 0.438 |
| 평균 잔차 크기 $\hat L(\vec v)$ | 0.690 | 0.614 |
| 잔차 크기의 표준편차 | 0.145 | 0.173 |
| 잔차 분산 $\operatorname{tr}(\hat\Sigma)$ | 0.498 | 0.407 |
| 전체 중심화 분산 $1-\hat R^2$ | 0.606 | 0.526 |
| 전체 중심화 분산 중 잔차 비율 | 82.104% | 77.330% |

표준편차는 전체 표본 수를 분모로 계산했다. T2I의 노이즈 출력은 0.997의 집중도로 모이며 평균–노이즈 각도는 92.776°다. 데이터 평균과 노이즈 방향은 거의 직교하고, 두 방향의 내적은 음수다. I2T는 노이즈 집중도 0.956, 평균–노이즈 각도 52.434°로, 데이터 평균과 노이즈 방향 사이에 더 큰 양의 정렬을 보인다.

평균 방향을 추정한 표본과 잔차를 집계한 표본이 같아 평균 잔차는 0이다. 따라서 전체 중심화 분산은

$$
1-\hat R^2=\frac1N\sum[(c-\hat R)^2+(1-\hat\gamma^2)\beta^2]
+\operatorname{tr}(\hat\Sigma)
$$

로 분리된다. T2I의 평균 잔차 크기는 0.723, I2T는 0.618이다. 각자의 평면을 기준으로 T2I 출력이 더 큰 잔차를 갖는다. 각 방향의 전체 변동 중 잔차가 차지하는 비중은 표의 분산 비율로 읽는다.

### 4. 분포와 노이즈–잔차 관계

그림 1은 2×2 히스토그램, 그림 2는 1×2 산점도다. 가로축의 평면 방향각은

$$
\operatorname{atan2}\!\left(\frac{c-\hat\gamma\vec u^\top\hat{\vec b}}{\sqrt{1-\hat\gamma^2}},\ \vec u^\top\hat{\vec b}\right)
$$

를 도 단위로 계산하고, 그림의 표시 범위는 기존 NIH와 동일한 −10°~130°로 맞췄다. 평면 방향각의 평균·표준편차·상관은 전체 표본의 −180°~180° 수치로 계산했으며, −180°와 180°의 경계에서 값이 이어지는 각도의 특성을 함께 고려한다. 노이즈 방향이 0°, 평균 방향이 세로 점선이다. 산점도의 세로축은 $\|\vec v\|$이며 보조 눈금은 출력과 평면 사이 각도다.

![그림 1. T2I·I2T의 평면 방향각과 잔차 크기 분포](NIH_CrossAttn/figure1.png)

![그림 2. T2I·I2T의 평면 방향각과 잔차 크기 관계](NIH_CrossAttn/figure2.png)

| Pearson 상관 | T2I | I2T |
|---|---:|---:|
| 평면 방향각과 잔차 크기 | -0.298 | -0.017 |
| 노이즈 방향 코사인과 잔차 크기 | 0.213 | -0.406 |
| $\beta$와 $c$ | -0.262 | -0.148 |

T2I의 노이즈 코사인–잔차 상관은 −0.021로 선형 관계가 약하다. I2T에서는 −0.425로, 노이즈 방향 코사인이 큰 쌍일수록 잔차가 작은 경향이 관측된다. 같은 입력 쌍에서도 query와 가중합 대상에 따라 출력의 배치가 달라진다.

두 좌표와 잔차의 관계는 다음 항등식으로 정리된다.

$$
\vec u^\top\hat{\vec b}=\hat\gamma c+(1-\hat\gamma^2)\beta,\qquad
\|\vec v\|^2=1-c^2-(1-\hat\gamma^2)\beta^2.
$$

T2I에서는 $\hat\gamma<0$, I2T에서는 $\hat\gamma>0$이므로 평균 방향 정렬 $c$가 노이즈 코사인에 기여하는 부호부터 다르다. 실제 상관은 $c$와 $\beta$의 결합 분포까지 반영한다. 위 결과는 원래 영상–텍스트 쌍 사이의 관계를 요약하며, 노이즈 강도에 따른 개별 쌍의 이동은 별도의 측정 대상이다.

### 5. 두 방향의 평면과 노이즈 성분

![그림 3. T2I·I2T의 평균–노이즈 평면과 단위초구 위 호](NIH_CrossAttn/figure3.png)

그림 3은 한 3차원 좌표계에 두 평면과 호를 함께 표시한다. 각 방향 내부의 평균–노이즈 각도를 보존하고 두 방향 사이 네 내적의 오차를 최소화한 근사다. 다음 표는 원래 768차원에서 계산한 값이다.

| 방향 쌍 (T2I, I2T) | 각도 (°) |
|---|---:|
| 평균–평균 | 82.981 |
| 평균–노이즈 | 63.900 |
| 노이즈–평균 | 108.063 |
| 노이즈–노이즈 | 104.214 |

그림의 방향 간 코사인 근사 RMSE는 0.171이다.

평균 방향을 제거한 뒤에도 노이즈 방향 성분은 다음과 같이 남는다.

$$
\vec u-c\hat{\vec r}=\beta(\hat{\vec b}-\hat\gamma\hat{\vec r})+\vec v,
\qquad \|\hat{\vec b}-\hat\gamma\hat{\vec r}\|=\sin\hat\theta.
$$

T2I의 $\sin\hat\theta$는 0.997, I2T는 0.771이다. 평균 방향 제거 후 남는 노이즈 방향 성분의 크기는 각각 $|\beta|\sin\hat\theta$다. 3항 분해는 이 성분과 평면 밖 잔차를 구분한다.

현재 결과에서 T2I는 노이즈 방향과 데이터 평균이 거의 직교하면서 큰 잔차를 갖고, I2T는 두 방향이 더 가깝고 노이즈 코사인과 잔차 사이에 음의 상관을 보인다. 이 기하는 cross-attention 가중합에 해당한다. 최종 판단과 uncertainty의 연결은 이후 연산을 거친 실제 후보 점수와 함께 평가한다.
<!-- end experiment -->

<a id="NIH_CrossAttn-residual_metadata"></a>

<!-- experiment NIH_CrossAttn/residual_metadata -->
## 잔차 분산을 설명하는 메타데이터

- 전체 출력 283,074개; 학습 227,170개 / 평가 55,904개. 환자 단위 80:20 분할, seed 0.
- T2I/I2T별 원래 평균–노이즈 평면을 제거한 768차원 잔차 전체를 평가. PCA·t-SNE 축약 없이 계산.
- 각 메타데이터 그룹의 학습 잔차 평균으로 평가 잔차를 예측. 평가 R² = 1 − 예측 오차 제곱합 / 평가 잔차의 평균 중심 총 제곱합. 모든 차원을 합산.
- 전체 그룹 설명분산은 그룹 간 제곱합 / 전체 제곱합. 순위는 환자 분리 평가 R² 기준.
- 연속값은 학습 표본 분위수로 최대 10구간. 나이 120 초과는 별도 결측 그룹. 환자 ID와 이미지 ID는 분할·연결 용도로 사용.
- 실제 라벨 쌍만 포함하므로 문장 질환과 영상 질환이 연관됨. 설명분산은 연관성 측정.

### T2I

| 메타데이터 | 그룹 수 | 전체 설명분산 (%) | 환자 분리 평가 R² (%) |
|---|---:|---:|---:|
| 촬영 방향 AP/PA | 2 | 19.3147 | 19.4645 |
| 문장 전체 (질환 × 긍정부정 × 템플릿) | 300 | 17.4995 | 17.1150 |
| 추적 촬영 번호 (최대 10구간) | 8 | 15.4416 | 16.3645 |
| 영상 전체 질환 조합 | 836 | 18.7256 | 15.8288 |
| 질환 × 템플릿 | 150 | 15.7619 | 15.5273 |
| 질환 × 긍정부정 | 30 | 14.8457 | 14.6425 |
| 문장 질환 | 15 | 13.6933 | 13.5435 |
| 원본 종횡비 (10구간) | 7 | 13.0262 | 13.5391 |
| 원본 너비 (최대 10구간) | 7 | 12.7849 | 13.3220 |
| 원본 높이 (최대 10구간) | 6 | 10.3642 | 10.8192 |
| 픽셀 간격 x (최대 10구간) | 5 | 9.5061 | 9.5506 |
| 픽셀 간격 y (최대 10구간) | 5 | 9.5061 | 9.5506 |
| No Finding 여부 | 2 | 9.1049 | 9.1287 |
| 질환 개수 | 9 | 8.1282 | 8.4605 |
| 템플릿 × 긍정부정 | 20 | 1.6661 | 1.6297 |
| 문장 템플릿 번호 | 10 | 1.2769 | 1.2246 |
| 나이 (최대 10구간) | 11 | 1.0900 | 1.0866 |
| 문장 단어 수 | 6 | 0.7682 | 0.7436 |
| 성별 | 2 | 0.3292 | 0.2981 |
| 긍정/부정 | 2 | 0.2850 | 0.2558 |

### I2T

| 메타데이터 | 그룹 수 | 전체 설명분산 (%) | 환자 분리 평가 R² (%) |
|---|---:|---:|---:|
| 문장 전체 (질환 × 긍정부정 × 템플릿) | 300 | 39.2434 | 39.3244 |
| 질환 × 긍정부정 | 30 | 26.3365 | 26.8052 |
| 질환 × 템플릿 | 150 | 24.9401 | 24.7680 |
| 문장 질환 | 15 | 15.3936 | 15.5339 |
| 영상 전체 질환 조합 | 836 | 15.4949 | 14.7633 |
| 추적 촬영 번호 (최대 10구간) | 8 | 9.3677 | 10.4810 |
| 템플릿 × 긍정부정 | 20 | 8.5204 | 8.5201 |
| No Finding 여부 | 2 | 7.8217 | 7.9986 |
| 촬영 방향 AP/PA | 2 | 7.1460 | 7.4657 |
| 질환 개수 | 9 | 6.0613 | 6.2751 |
| 원본 종횡비 (10구간) | 7 | 4.7896 | 5.2446 |
| 원본 너비 (최대 10구간) | 7 | 4.6834 | 5.1232 |
| 문장 템플릿 번호 | 10 | 4.7657 | 4.5809 |
| 문장 단어 수 | 6 | 3.9190 | 3.8373 |
| 원본 높이 (최대 10구간) | 6 | 3.5155 | 3.8167 |
| 픽셀 간격 y (최대 10구간) | 5 | 3.3147 | 3.2761 |
| 픽셀 간격 x (최대 10구간) | 5 | 3.3147 | 3.2761 |
| 긍정/부정 | 2 | 3.0814 | 3.2076 |
| 나이 (최대 10구간) | 11 | 0.2635 | 0.2994 |
| 성별 | 2 | 0.0815 | 0.0170 |
<!-- end experiment -->

<a id="NIH_CrossAttn-train_weight9-report"></a>

<!-- experiment NIH_CrossAttn/train_weight9/report -->
## 인코더 학습·cross-attention 학습: 동일 데이터·loss 조건 비교

작성일: 2026-11-26

### 1. 실행 범위

Cross-attention 출력을 **112,120장 전체 × 15항목 × 긍정·부정 문장 2개**에 대해 추출하고, 인코더 실험과 같은 문장쌍·분할·loss로 9개 가중치를 학습했다. 각 방향의 출력은 3,363,600개이고, 긍정·부정 비교쌍은 1,681,800개다. 15항목은 14개 질환과 No Finding이다.

| 조건 | 인코더 학습 | cross-attention 학습 |
| --- | --- | --- |
| 점수 입력 | 이미지–텍스트 인코더 전역 출력 | 동일 영상·문장의 T2I–I2T 출력 |
| 모델 | CARZero_best_model.ckpt, 고정 | 동일 모델, 고정 |
| 자료 | 전체 영상의 15항목별 긍정·부정 쌍 | 인코더와 동일한 ids·texts·choices |
| 데이터 분할 | 학습 73,510장 / 검증 13,014장 / 테스트 25,596장 | 동일 |
| 학습 목표 | 항목 있음: 긍정 점수 우세, 항목 없음: 부정 점수 우세 | 동일 |
| loss | softplus(−y × (긍정 점수−부정 점수)), 온도 1.0000 | 동일 |
| loss 가중 | 항목별 있음·없음에 동일 총가중치 | 동일 |
| 학습 파라미터 | 공유 가중치 9개, 초기값 1.0000, bias 0.0000, 추가 페널티 0.0000 | 동일 |
| 최적화·선택 | L-BFGS-B 최대 200회, 검증 loss 최소 반복 | 동일 |
| 선택 반복 | 31 | 47 |
| 평균 방향 | 학습 영상 평균·고정 텍스트 은행 평균 | 학습 쌍의 T2I·I2T 평균 |
| 노이즈 방향 | 동일 모델의 합성 노이즈 인코더 출력 | 동일 모델의 기존 합성 노이즈 T2I·I2T 출력 |

Cross-attention은 마지막 attention 가중합이며 query 더하기·FFN·최종 정규화·MLP 이전이다. 각 출력을 단위벡터로 정규화하고 평균·노이즈·잔차로 분해했다. 9개 항 가중치가 모두 1.0000이면 원본 내적을 복원한다. 환자 단위 학습·검증·테스트는 서로 겹치지 않는다.

### 2. 동일 테스트셋의 FN·FP

테스트 25,596장에 대해 15항목 전부를 평가했다. 총 383,940개 비교쌍이다.

- **14개 질환 FN:** 해당 질환이 있는데 없다고 판단한 오류. 분모는 실제 질환 영상–항목 27,206쌍.
- **14개 질환 FP:** 해당 질환이 없는데 있다고 판단한 오류. 분모는 해당 질환이 없는 영상–항목 331,138쌍. 다른 질환이 있는 영상도 포함한다.
- **No Finding FP:** No Finding 영상에서 ‘소견이 있다’를 선택한 오류. 분모는 정상 영상 9,861장. No Finding 문장쌍으로 판정한 결과이며 위 14개 질환 FP와 별도로 표시한다.

| 학습 | 오류 | 원본 → 학습 후 | 오류율: 원본 → 학습 후 | 증감 |
| --- | --- | --- | --- | --- |
| 인코더 학습 | 14개 질환 FN | 17,364 → 12,164 | 63.8242% → 44.7107% | -5,200건 / -19.1134%p |
| 인코더 학습 | 14개 질환 FP | 106,425 → 155,546 | 32.1392% → 46.9732% | +49,121건 / +14.8340%p |
| 인코더 학습 | No Finding FP | 3,651 → 3,934 | 37.0246% → 39.8945% | +283건 / +2.8699%p |
| cross-attention 학습 | 14개 질환 FN | 14,418 → 10,528 | 52.9957% → 38.6973% | -3,890건 / -14.2983%p |
| cross-attention 학습 | 14개 질환 FP | 151,123 → 150,411 | 45.6375% → 45.4225% | -712건 / -0.2150%p |
| cross-attention 학습 | No Finding FP | 5,377 → 5,860 | 54.5279% → 59.4260% | +483건 / +4.8981%p |

| 평가 | 인코더: 원본 → 학습 후 | 증감 | cross-attention: 원본 → 학습 후 | 증감 |
| --- | --- | --- | --- | --- |
| 15항목 균형 정확도 평균 | 51.4848% → 52.9465% | +1.4616%p | 51.1461% → 57.3549% | +6.2088%p |
| 전체 정확도 | 64.1658% → 53.2562% | -10.9095%p | 53.7183% → 55.4199% | +1.7016%p |

균형 정확도는 각 항목의 있음·없음 정확도를 같은 비중으로 평균한 뒤 15항목을 같은 비중으로 평균한 값이다. 전체 정확도는 실제 표본 수로 가중한 값이다.

### 3. 해석

**인코더 학습:** 14개 질환 FN이 5,200건 감소했지만 FP는 49,121건 증가했다. No Finding FP도 283건 증가했다. 따라서 FN 감소와 함께 FP 증가가 크게 발생한 결과다.

**Cross-attention 학습:** 14개 질환 FN이 3,890건 감소했고 FP도 712건 감소했다. 질환별 판단에서는 FN·FP가 모두 줄었다. 반면 No Finding FP는 483건 증가했다. 질환별 오류 개선과 정상 영상의 No Finding 판정 악화를 함께 확인해야 한다.

학습 후 모델끼리 비교하면 cross-attention의 14개 질환 FN은 인코더보다 1,636건 적고 FP도 5,135건 적다. No Finding FP는 cross-attention이 1,926건 더 많다. 두 표현의 차이는 동일 데이터와 동일 loss 조건에서 관측된 결과다.

고정된 cross-attention 출력에서 9개 항의 가중치 조정만으로 질환별 FN·FP가 함께 감소했다. 이는 기존 출력에 판단에 활용할 정보가 있고, 원본 내적의 항 조합을 바꿔 성능을 높일 여지가 있음을 뒷받침한다. No Finding의 FP 증가는 현재 공유 가중치가 모든 항목을 동일하게 개선하는 데 남아 있는 제약을 보여준다.

### 4. 학습된 9개 가중치

왼쪽은 이미지 또는 T2I, 오른쪽은 텍스트 또는 I2T다. 학습 후 점수는 자유 가중치의 합으로 정의되며, FP·FN은 긍정·부정 두 점수의 상대적 크기로 판정한다.

| 내적 항 | 인코더 학습 | cross-attention 학습 |
| --- | --- | --- |
| 평균 × 평균 | 1.1305 | 2.1257 |
| 평균 × 노이즈 | -5.1859 | 0.2722 |
| 평균 × 잔차 | 4.0434 | 3.4229 |
| 노이즈 × 평균 | -32.1616 | -1.4108 |
| 노이즈 × 노이즈 | 174.4402 | -7.2212 |
| 노이즈 × 잔차 | 30.7101 | -3.7023 |
| 잔차 × 평균 | -9.3233 | -1.2709 |
| 잔차 × 노이즈 | 83.4768 | -0.3503 |
| 잔차 × 잔차 | 0.8956 | -0.1135 |

이번 동일 조건 학습에서 cross-attention의 잔차×잔차 가중치는 −0.1135다. 평균·노이즈 교차항도 함께 바뀌었으므로 FP·FN 변화는 9개 항의 공동 조정 결과로 해석한다. 가중치 절댓값에는 각 항의 원래 크기와 항 사이 상관이 반영된다.

### 5. 저장·검증

- 전체 112,120장에 대한 T2I·I2T 출력 추출 완료.
- 이어서 사용한 기존 출력은 같은 모델로 재계산하여 일치를 확인했다.
- 첫 추출 배치의 T2I·I2T를 원 모델 fusion 호출과 대조했다.
- 인코더와 동일한 영상 ID, 항목 순서, 긍정·부정 문장 선택 및 분할을 사용했다.
- Cross-attention의 9개 항 합과 원본 내적의 최대 차이는 1.4433×10⁻¹⁵다.
- 가중치 선택에는 검증 loss를 사용했고, 테스트 자료는 최종 평가에 사용했다.
- 이전 산점도 37,067쌍 조건 결과는 results.json의 previous_scatter_experiment에, 이전 모델은 model.npz의 previous_ 항목에 보존했다. 본 보고서의 표는 이번 전체 조건 실행 결과다.
- 현재 결과는 고정 분할·문장쌍의 단일 실행에 대한 관측값이다.

- [인코더 학습 결과](NIH_CrossAttn/train_weight9/weights9_OnlyEnc/results.json) · [가중치](NIH_CrossAttn/train_weight9/weights9_OnlyEnc/model.npz) · [코드](https://github.com/louppian/Oblique/blob/fc6a1345aefd659af11acd72d2a64bfab3efc67c/code/analysis/NIH_CrossAttn/train_weight9/weights9_OnlyEnc/train.py)
- [cross-attention 학습 결과](NIH_CrossAttn/train_weight9/weights9_CrossAttn/results.json) · [가중치](NIH_CrossAttn/train_weight9/weights9_CrossAttn/model.npz) · [코드](https://github.com/louppian/Oblique/blob/fc6a1345aefd659af11acd72d2a64bfab3efc67c/code/analysis/NIH_CrossAttn/train_weight9/weights9_CrossAttn/train.py)

### 6. 학습 후 긍정·부정 문장별 2×3 집계

테스트 25,596장 × 14개 질환 = 358,344개 영상–질환 쌍이다. 각 질환 기준으로 해당 질환 있음 / 해당 질환 없이 다른 질환만 있음 / No Finding을 구분한다. 정상 영상은 질환 14개에 각각 평가하므로 No Finding 열은 9,861장 × 14 = 138,054쌍이다. No Finding 자체의 문장쌍은 이 표에서 제외하고 실제 영상 집단으로만 사용한다.

긍정·부정 점수를 비교해 높은 문장을 선택한다. 긍정 문장은 해당 질환이 있다는 뜻이고, 부정 문장은 해당 질환이 없다는 뜻이다. 두 표는 같은 판단을 문장별로 표현한다.

#### 인코더 학습 — 긍정 문장

| 문장 선택 | 해당 질환 있음 | 다른 질환만 있음 | No Finding |
| --- | --- | --- | --- |
| 선택 | 15,042 (55.2893%) | 98,920 (51.2316%) | 56,626 (41.0173%) |
| 비선택 | 12,164 (44.7107%) | 94,164 (48.7684%) | 81,428 (58.9827%) |

#### 인코더 학습 — 부정 문장

| 문장 선택 | 해당 질환 있음 | 다른 질환만 있음 | No Finding |
| --- | --- | --- | --- |
| 선택 | 12,164 (44.7107%) | 94,164 (48.7684%) | 81,428 (58.9827%) |
| 비선택 | 15,042 (55.2893%) | 98,920 (51.2316%) | 56,626 (41.0173%) |

#### cross-attention 학습 — 긍정 문장

| 문장 선택 | 해당 질환 있음 | 다른 질환만 있음 | No Finding |
| --- | --- | --- | --- |
| 선택 | 16,678 (61.3027%) | 99,002 (51.2741%) | 51,409 (37.2383%) |
| 비선택 | 10,528 (38.6973%) | 94,082 (48.7259%) | 86,645 (62.7617%) |

#### cross-attention 학습 — 부정 문장

| 문장 선택 | 해당 질환 있음 | 다른 질환만 있음 | No Finding |
| --- | --- | --- | --- |
| 선택 | 10,528 (38.6973%) | 94,082 (48.7259%) | 86,645 (62.7617%) |
| 비선택 | 16,678 (61.3027%) | 99,002 (51.2741%) | 51,409 (37.2383%) |

### 7. 실제 라벨 141,537쌍 학습 모델의 POS·NEG·PNC AUROC

실제 라벨 쌍으로 학습한 기존 가중치를 고정하고, 공식 NIH 테스트 25,596장의 14개 질환에 대해 평가했다. POS는 AUC(y, S+), NEG는 AUC(1−y, S−), PNC는 AUC(y, (S+−S−)/2)다. 질환별 AUROC의 단순 평균을 사용했다.

| 모델 | POS AUROC | NEG AUROC | PNC AUROC | 수치 출처 |
| --- | --- | --- | --- | --- |
| CARZero | 0.8110 | 0.4290 | 0.7730 | 저장소 NIH 보고값 |
| Bi-MCQ | 0.8510 | 0.8360 | 0.8490 | 저장소 NIH 보고값 |
| Bi-EDL | 0.8540 | 0.8540 | 미기재 | 저장소 NIH 보고값 |
| 실제 라벨 쌍 9개 가중치 학습 | 0.4976 | 0.4811 | 0.4830 | 이번 계산 |

이번 계산은 저장된 영상별 무작위 문형을 사용한다. 저장소 보고값의 고정 문형·분할과 이번 평가 조건의 차이가 포함되므로 이 표는 보고값과 현재 측정값의 대조로 읽는다.

| 질환 | POS | NEG | PNC |
| --- | --- | --- | --- |
| Atelectasis | 0.4461 | 0.5355 | 0.4825 |
| Cardiomegaly | 0.4089 | 0.3971 | 0.2799 |
| Effusion | 0.5125 | 0.4329 | 0.4314 |
| Infiltration | 0.6188 | 0.3704 | 0.5258 |
| Mass | 0.4817 | 0.5643 | 0.5618 |
| Nodule | 0.4776 | 0.5438 | 0.5315 |
| Pneumonia | 0.6251 | 0.3819 | 0.5707 |
| Pneumothorax | 0.4241 | 0.5753 | 0.5173 |
| Consolidation | 0.6347 | 0.3794 | 0.5526 |
| Edema | 0.7212 | 0.2415 | 0.3696 |
| Emphysema | 0.4091 | 0.5520 | 0.4487 |
| Fibrosis | 0.3858 | 0.6318 | 0.5239 |
| Pleural Thickening | 0.4344 | 0.5681 | 0.4929 |
| Hernia | 0.3861 | 0.5615 | 0.4737 |

### 8. 실제 라벨 학습 모델의 점수·라벨·AUROC 검증

이 절은 실제 영상–라벨 141,537쌍으로 학습한 모델(previous_weights)을 점검한 결과다. 전체 15항목으로 학습한 모델과 구분하여 가중치·기준 방향을 확인했다.

#### 확인한 코드와 데이터 대응

- POS: `roc_auc_score(y, S_plus)`.
- NEG: `roc_auc_score(1-y, S_minus)`.
- PNC: `roc_auc_score(y, (S_plus-S_minus)/2)`.
- 영상 ID로 NIH 라벨을 정렬하고, 14개 질환의 라벨 순서와 문장의 질환·긍정/부정 순서를 모두 확인했다. No Finding은 14개 질환 AUROC 평균에서 제외했다.
- 저장된 실제 라벨 학습 모델의 가중치와 previous_weights가 정확히 일치했다.
- 학습·검증·테스트에서 기존 점수 차이, pair loss, 선택률을 재계산해 저장값을 재현했다. 테스트 정답 문장 선택률은 65.9589%다.
- 9개 항을 벡터로 직접 구성한 계산과 단축식 계산의 점수 차이는 최대 5.7732×10⁻¹⁵였다.
- 독립적인 순위합 AUROC 계산과 sklearn 결과의 최대 차이는 1.1102×10⁻¹⁶이었다. NEG의 정답 반전 및 PNC의 /2에 따른 순위 보존도 확인했다.
- 두 캐시에서 영상과 문장이 정확히 같은 출력 7,471개를 대조했고 최대 차이는 1.7881×10⁻⁷이었다.

#### 무엇이 변했는가

아래는 AUROC 평가에 사용한 동일 25,596장, 14개 질환에서의 전후 비교다. FP율·FN율과 점수 차이는 질환별 계산 후 단순 평균했다.

| 지표 | 학습 전 | 실제 라벨 쌍 학습 후 |
| --- | --- | --- |
| FN율 | 52.1369% | 34.2529% |
| FP율 | 45.5791% | 70.0801% |
| 질환 있음: S+−S− 평균 | -0.0225 | 0.3964 |
| 해당 질환 없음: S+−S− 평균 | -0.0393 | 0.4848 |
| POS AUROC | 0.5252 | 0.4976 |
| NEG AUROC | 0.4976 | 0.4811 |
| PNC AUROC | 0.5176 | 0.4830 |

해당 질환이 있는 영상의 FN이 줄었지만, 해당 질환이 없는 영상에서도 S+−S−가 커져 FP가 증가했다. 특히 학습 후 평균 점수 차이는 해당 질환이 없는 집단에서 더 컸다. 따라서 같은 실제 라벨 영상에서 정답 문장을 더 많이 고르면서도, 질환 있음·없음 영상 사이의 순위 구분은 약화될 수 있다.

실제 라벨 학습에서는 해당 질환이 있는 쌍에 대해 softplus(−(S+−S−))를 줄인다. 이 목표는 그 쌍의 S+−S− 증가를 보상한다. 특정 질환이 없는 영상에서 반대로 S−가 높아져야 한다는 조건은 이 실제 라벨 학습 자료에 포함된 질환별 대조와 구분된다. No Finding의 ‘소견 없음/있음’ 쌍은 포함되어 있지만, 각 질환 부재의 대조와는 문장·대상이 다르다.

관측된 행동은 질환이 있는 영상에만 선택적으로 긍정 점수를 높이는 변화보다, 질환 있음·없음 양쪽에서 긍정 점수를 우세하게 만드는 변화다. 이것이 선택률 상승과 AUROC 약 0.5000이 함께 나타난 직접적인 설명이다. 문장 표현만을 사용했는지, 영상에서 어떤 특징을 사용했는지는 이 점수 점검에서 분리하지 않았다.

#### 문형 차이 확인

기존 37,067쌍 선택률 평가와 전체 영상의 AUROC 평가는 같은 10개 문형 은행에서 각각 무작위 문형을 선택했다. 두 긍정·부정 문형이 모두 일치한 실제 라벨 쌍은 0.9388%다. 같은 영상·같은 문장의 캐시 출력은 위 대조에서 일치했다.

기존 실제 라벨 테스트쌍의 문장과 점수를 그대로 유지하고, 해당 질환이 없는 사례에만 전체 캐시 점수를 추가해 AUROC를 재계산했다.

| 조건 | POS | NEG | PNC |
| --- | --- | --- | --- |
| 학습 전 | 0.5274 | 0.4979 | 0.5220 |
| 실제 라벨 쌍 학습 후 | 0.4955 | 0.4811 | 0.4786 |

문형을 기존 선택률 평가와 맞춘 뒤에도 AUROC는 약 0.5000 수준이었다. 점수·라벨 방향과 모델 선택은 검증됐고, 문형 차이를 맞춰도 같은 현상이 확인됐다.

[검증 코드](https://github.com/louppian/Oblique/blob/fc6a1345aefd659af11acd72d2a64bfab3efc67c/code/analysis/NIH_CrossAttn/train_weight9/weights9_CrossAttn/audit.py) · 검증 수치는 results.json의 previous_scatter_experiment.audit에 저장했다.
<!-- end experiment -->

<a id="NIH_CrossAttn-train_weight9-weights9_CrossAttn-bce_report"></a>

<!-- experiment NIH_CrossAttn/train_weight9/weights9_CrossAttn/bce_report -->
## Cross-attention 질환별 9개 가중치 BCE 학습

인코더와 cross-attention을 고정하고, 질환별 9개 가중치(15 × 9)를 학습했다. 각 질환의 긍정·부정에는 같은 가중치를 사용했다. bias 없이 1로 초기화했다.

분할: {'train': 73510, 'validation': 13014, 'test': 25596}. 기존 환자 분리와 공식 test를 유지했다. 영상당 15항목 × 긍정·부정 2문장이다.

Loss: BCE(S+, y) + BCE(S-, 1-y)의 평균. 질환별 있음/없음 × AP/PA 4개 그룹에 같은 비중을 주었다. validation BCE가 가장 낮은 가중치를 질환별 선택했다. 기존 학습의 train 평균·노이즈 기준 방향을 유지했다.

POS=AUC(y,S+), NEG=AUC(1-y,S-), PNC=AUC(y,(S+-S-)/2). FP/FN은 S+ > S-를 질환 있음으로 판정했다. 전체 AUROC와 비율은 14개 질환 macro, FP/FN 건수는 합계다. No Finding은 별도 기록했다.

### 공식 test 비교

| 학습 | POS | NEG | PNC | FP | FN | FPR (%) | FNR (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| existing_shared_pair_loss | 0.5190 | 0.6046 | 0.6130 | 150,411 | 10,528 | 45.4022 | 39.7553 |
| disease9_BCE_APPA | 0.5759 | 0.6281 | 0.6497 | 131,828 | 9,613 | 39.9637 | 38.6006 |

기존 비교 모델은 전체 15항목 있음·없음으로 학습한 공유 9가중치 pair loss 모델이다. 이번 변경에는 질환별 가중치, 개별 점수 BCE, AP/PA 균형이 함께 포함된다.

### 질환별 test

| 질환 | 기존 PNC | BCE POS | BCE NEG | BCE PNC | FP 변화 | FN 변화 |
|---|---:|---:|---:|---:|---:|---:|
| Atelectasis | 0.6131 | 0.5675 | 0.5843 | 0.6084 | -711 | +126 |
| Cardiomegaly | 0.6591 | 0.6197 | 0.5956 | 0.6494 | -2,543 | +136 |
| Effusion | 0.6604 | 0.5228 | 0.7160 | 0.6773 | +91 | -261 |
| Infiltration | 0.5973 | 0.5730 | 0.6531 | 0.6533 | +1,573 | -1,007 |
| Mass | 0.6238 | 0.6570 | 0.6515 | 0.6882 | -5,760 | +241 |
| Nodule | 0.4676 | 0.5495 | 0.5401 | 0.5778 | -14,345 | +765 |
| Pneumonia | 0.5486 | 0.5349 | 0.5739 | 0.5735 | +1,164 | -42 |
| Pneumothorax | 0.6812 | 0.6603 | 0.6721 | 0.7222 | +411 | -253 |
| Consolidation | 0.6344 | 0.5547 | 0.6547 | 0.6439 | +2,788 | -260 |
| Edema | 0.6812 | 0.6477 | 0.7444 | 0.7568 | +2,569 | -246 |
| Emphysema | 0.6011 | 0.4118 | 0.7455 | 0.6734 | +1,177 | -237 |
| Fibrosis | 0.5873 | 0.6540 | 0.4879 | 0.6228 | -2,227 | +19 |
| Pleural Thickening | 0.6140 | 0.5472 | 0.6371 | 0.6720 | -4,564 | +109 |
| Hernia | 0.6128 | 0.5622 | 0.5375 | 0.5764 | +1,794 | -5 |
| No Finding | 0.5872 | 0.6312 | 0.4516 | 0.5790 | +285 | +181 |

No Finding 행의 FP/FN도 질환 있음 기준이다. 소견 없음 영상에서 질환 있음 선택은 FP, 질환 영상에서 소견 없음 선택은 FN이다.
- existing_shared_pair_loss: No Finding 영상에서 질환 있음 FP 5,860; 질환 영상에서 No Finding 선택 FN 4,362. AP PNC 0.6061, PA PNC 0.6219.
- disease9_BCE_APPA: No Finding 영상에서 질환 있음 FP 6,145; 질환 영상에서 No Finding 선택 FN 4,543. AP PNC 0.6091, PA PNC 0.6574.

### 학습 후 각 점수 평균

| 질환 | 있음 S+ | 있음 S- | 없음 S+ | 없음 S- |
|---|---:|---:|---:|---:|
| Atelectasis | -0.0485 | -0.0121 | -0.0996 | 0.0833 |
| Cardiomegaly | 0.0203 | 0.0323 | -0.1059 | 0.1892 |
| Effusion | -0.1420 | -0.2889 | -0.1951 | 0.1604 |
| Infiltration | 0.0036 | -0.3183 | -0.0688 | -0.1300 |
| Mass | 0.2444 | -0.2548 | -0.2055 | 0.0497 |
| Nodule | -0.0430 | 0.0547 | -0.0622 | 0.0679 |
| Pneumonia | 0.0098 | -0.1838 | -0.0087 | -0.1180 |
| Pneumothorax | 0.0053 | -0.1061 | -0.2837 | 0.1859 |
| Consolidation | 0.0887 | -0.3932 | -0.0202 | -0.0992 |
| Edema | 0.2023 | -0.4570 | -0.0505 | 0.0947 |
| Emphysema | -0.1768 | -0.3456 | -0.0449 | 0.0644 |
| Fibrosis | 0.0925 | -0.0200 | -0.0833 | -0.0236 |
| Pleural Thickening | -0.0668 | -0.2527 | -0.1203 | -0.0825 |
| Hernia | -0.0095 | 0.0660 | -0.0577 | 0.0998 |
| No Finding | -0.0692 | 0.0241 | -0.1644 | 0.0038 |

### 항별 긍정−부정 점수 기여

각 표의 값은 w × (긍정 항 − 부정 항)의 test 평균이다. 질환 있음에서는 양수, 없음에서는 음수가 정답 방향이다. No Finding의 있음은 소견 없음이다.

#### Atelectasis

| 항 | 가중치 | 있음 기여 | 없음 기여 |
|---|---:|---:|---:|
| mean_mean | 0.2827 | -0.0019 | -0.0060 |
| mean_noise | -0.2797 | -0.0179 | -0.0212 |
| mean_residual | 2.5103 | -0.0260 | -0.1315 |
| noise_mean | -2.1061 | 0.0029 | 0.0005 |
| noise_noise | 1.4507 | -0.0020 | -0.0026 |
| noise_residual | -1.7831 | -0.0019 | -0.0028 |
| residual_mean | -1.6656 | 0.0080 | -0.0077 |
| residual_noise | 2.3603 | -0.0011 | -0.0101 |
| residual_residual | -0.1870 | 0.0035 | -0.0015 |

#### Cardiomegaly

| 항 | 가중치 | 있음 기여 | 없음 기여 |
|---|---:|---:|---:|
| mean_mean | 0.2561 | 0.0063 | -0.0034 |
| mean_noise | -1.3706 | -0.0895 | -0.1206 |
| mean_residual | 2.8813 | -0.0141 | -0.1720 |
| noise_mean | 7.1686 | 0.0031 | -0.0041 |
| noise_noise | 7.0107 | -0.0140 | -0.0254 |
| noise_residual | 2.5200 | 0.0085 | 0.0074 |
| residual_mean | -1.3837 | 0.0042 | -0.0136 |
| residual_noise | 2.3718 | 0.0308 | 0.0140 |
| residual_residual | 1.4013 | 0.0527 | 0.0225 |

#### Effusion

| 항 | 가중치 | 있음 기여 | 없음 기여 |
|---|---:|---:|---:|
| mean_mean | 1.0525 | 0.0112 | -0.0088 |
| mean_noise | -1.0390 | -0.0551 | -0.0781 |
| mean_residual | 4.9880 | 0.1006 | -0.3151 |
| noise_mean | -2.1323 | 0.0039 | 0.0029 |
| noise_noise | 9.2709 | -0.0102 | -0.0116 |
| noise_residual | -2.6540 | -0.0069 | -0.0042 |
| residual_mean | 2.2438 | 0.0642 | 0.0439 |
| residual_noise | -1.1883 | 0.0049 | 0.0026 |
| residual_residual | -0.4274 | 0.0343 | 0.0128 |

#### Infiltration

| 항 | 가중치 | 있음 기여 | 없음 기여 |
|---|---:|---:|---:|
| mean_mean | 1.2431 | 0.0028 | -0.0072 |
| mean_noise | 0.7387 | 0.0618 | 0.0831 |
| mean_residual | 2.1808 | -0.0143 | -0.1512 |
| noise_mean | -2.6026 | 0.0040 | 0.0049 |
| noise_noise | -2.1862 | 0.0083 | 0.0015 |
| noise_residual | 12.3462 | 0.1176 | 0.0061 |
| residual_mean | 0.3131 | 0.0037 | -0.0003 |
| residual_noise | 0.8991 | -0.0038 | -0.0078 |
| residual_residual | -0.7863 | 0.1418 | 0.1321 |

#### Mass

| 항 | 가중치 | 있음 기여 | 없음 기여 |
|---|---:|---:|---:|
| mean_mean | -1.1513 | 0.0113 | 0.0062 |
| mean_noise | 1.3746 | 0.0816 | 0.1133 |
| mean_residual | 7.1300 | 0.2764 | -0.0846 |
| noise_mean | -4.4016 | 0.0131 | 0.0081 |
| noise_noise | 15.1966 | 0.0296 | -0.0180 |
| noise_residual | -44.0371 | 0.2166 | -0.1450 |
| residual_mean | -0.3536 | 0.0060 | 0.0033 |
| residual_noise | -3.9766 | -0.0029 | -0.0377 |
| residual_residual | 1.1589 | -0.1325 | -0.1007 |

#### Nodule

| 항 | 가중치 | 있음 기여 | 없음 기여 |
|---|---:|---:|---:|
| mean_mean | -0.7785 | 0.0033 | 0.0009 |
| mean_noise | -0.9870 | -0.0662 | -0.0744 |
| mean_residual | -0.2757 | -0.0057 | -0.0077 |
| noise_mean | -1.1115 | 0.0006 | 0.0003 |
| noise_noise | 5.7345 | 0.0026 | -0.0061 |
| noise_residual | -2.1250 | -0.0036 | -0.0075 |
| residual_mean | -0.2495 | 0.0032 | 0.0019 |
| residual_noise | -0.8176 | -0.0068 | -0.0114 |
| residual_residual | 0.3906 | -0.0252 | -0.0260 |

#### Pneumonia

| 항 | 가중치 | 있음 기여 | 없음 기여 |
|---|---:|---:|---:|
| mean_mean | -2.4344 | 0.0113 | 0.0126 |
| mean_noise | 0.5220 | 0.0191 | 0.0202 |
| mean_residual | 3.8328 | 0.1016 | 0.0429 |
| noise_mean | -3.0492 | -0.0066 | -0.0038 |
| noise_noise | -2.5820 | 0.0069 | 0.0006 |
| noise_residual | 2.9209 | 0.0196 | 0.0041 |
| residual_mean | 0.0300 | -0.0001 | -0.0001 |
| residual_noise | 0.3357 | -0.0005 | -0.0005 |
| residual_residual | -0.4098 | 0.0422 | 0.0334 |

#### Pneumothorax

| 항 | 가중치 | 있음 기여 | 없음 기여 |
|---|---:|---:|---:|
| mean_mean | 1.2086 | 0.0023 | 0.0019 |
| mean_noise | -1.7699 | 0.0439 | 0.0429 |
| mean_residual | 7.4973 | -0.1051 | -0.4957 |
| noise_mean | 14.5885 | 0.0209 | 0.0153 |
| noise_noise | -14.3873 | -0.0010 | -0.0121 |
| noise_residual | -30.3479 | 0.0868 | -0.0317 |
| residual_mean | -0.4400 | 0.0004 | 0.0005 |
| residual_noise | -0.0466 | 0.0002 | -0.0001 |
| residual_residual | -0.9010 | 0.0630 | 0.0093 |

#### Consolidation

| 항 | 가중치 | 있음 기여 | 없음 기여 |
|---|---:|---:|---:|
| mean_mean | -1.4366 | -0.0034 | 0.0091 |
| mean_noise | 1.8223 | 0.1418 | 0.1614 |
| mean_residual | 6.6850 | 0.1434 | -0.2317 |
| noise_mean | 0.9583 | 0.0005 | 0.0003 |
| noise_noise | 0.8180 | -0.0037 | -0.0015 |
| noise_residual | 1.4228 | 0.0148 | 0.0040 |
| residual_mean | -0.2896 | -0.0010 | 0.0007 |
| residual_noise | 0.1937 | -0.0002 | -0.0003 |
| residual_residual | -1.2830 | 0.1895 | 0.1370 |

#### Edema

| 항 | 가중치 | 있음 기여 | 없음 기여 |
|---|---:|---:|---:|
| mean_mean | -1.7803 | -0.0113 | 0.0304 |
| mean_noise | -0.9238 | -0.0646 | -0.0975 |
| mean_residual | 4.1837 | -0.0404 | -0.3217 |
| noise_mean | 20.4063 | 0.1368 | 0.0568 |
| noise_noise | -13.7126 | 0.1268 | 0.0625 |
| noise_residual | 29.2292 | 0.4519 | 0.1689 |
| residual_mean | -2.9661 | 0.0156 | -0.0193 |
| residual_noise | 5.4491 | -0.0046 | -0.0492 |
| residual_residual | 0.5781 | 0.0490 | 0.0239 |

#### Emphysema

| 항 | 가중치 | 있음 기여 | 없음 기여 |
|---|---:|---:|---:|
| mean_mean | 1.4841 | 0.0282 | 0.0041 |
| mean_noise | -0.4654 | 0.0193 | 0.0116 |
| mean_residual | 2.2107 | -0.0686 | -0.1394 |
| noise_mean | -6.1953 | 0.0079 | 0.0045 |
| noise_noise | -22.0667 | 0.0388 | -0.0118 |
| noise_residual | -13.7647 | 0.0165 | -0.0346 |
| residual_mean | 0.0724 | -0.0001 | -0.0001 |
| residual_noise | -2.4507 | 0.0103 | 0.0085 |
| residual_residual | -0.8639 | 0.1165 | 0.0479 |

#### Fibrosis

| 항 | 가중치 | 있음 기여 | 없음 기여 |
|---|---:|---:|---:|
| mean_mean | 0.6197 | 0.0008 | 0.0034 |
| mean_noise | 1.2060 | 0.0503 | 0.0610 |
| mean_residual | 2.6723 | 0.0201 | -0.0492 |
| noise_mean | -4.4283 | 0.0060 | 0.0051 |
| noise_noise | 3.0285 | 0.0021 | -0.0040 |
| noise_residual | -4.7835 | 0.0075 | -0.0134 |
| residual_mean | -0.7874 | 0.0174 | 0.0089 |
| residual_noise | -4.2578 | 0.0121 | -0.0081 |
| residual_residual | 1.3844 | -0.0038 | -0.0635 |

#### Pleural Thickening

| 항 | 가중치 | 있음 기여 | 없음 기여 |
|---|---:|---:|---:|
| mean_mean | -0.0791 | -0.0002 | 0.0004 |
| mean_noise | 0.1104 | 0.0031 | 0.0050 |
| mean_residual | 2.3356 | 0.0819 | 0.0275 |
| noise_mean | 1.4124 | -0.0000 | 0.0000 |
| noise_noise | 15.2180 | 0.0036 | -0.0165 |
| noise_residual | -15.7298 | 0.0415 | -0.0597 |
| residual_mean | -0.0345 | 0.0002 | 0.0001 |
| residual_noise | -3.2289 | -0.0022 | -0.0249 |
| residual_residual | -0.3917 | 0.0578 | 0.0303 |

#### Hernia

| 항 | 가중치 | 있음 기여 | 없음 기여 |
|---|---:|---:|---:|
| mean_mean | 1.0000 | -0.0195 | -0.0242 |
| mean_noise | 1.0000 | 0.0006 | -0.0045 |
| mean_residual | 1.0000 | -0.0491 | -0.1156 |
| noise_mean | 1.0000 | -0.0014 | 0.0004 |
| noise_noise | 1.0000 | -0.0000 | -0.0008 |
| noise_residual | 1.0000 | -0.0007 | 0.0071 |
| residual_mean | 1.0000 | 0.0106 | 0.0120 |
| residual_noise | 1.0000 | 0.0037 | -0.0019 |
| residual_residual | 1.0000 | -0.0195 | -0.0300 |

#### No Finding

| 항 | 가중치 | 있음 기여 | 없음 기여 |
|---|---:|---:|---:|
| mean_mean | -0.1005 | -0.0002 | -0.0003 |
| mean_noise | 1.2878 | -0.1021 | -0.1025 |
| mean_residual | 2.9218 | -0.0300 | -0.0839 |
| noise_mean | 2.6429 | -0.0027 | -0.0027 |
| noise_noise | 14.7550 | 0.0077 | -0.0105 |
| noise_residual | -6.3299 | 0.0051 | 0.0055 |
| residual_mean | -0.5384 | 0.0055 | 0.0040 |
| residual_noise | -1.4973 | 0.0052 | -0.0009 |
| residual_residual | 0.2922 | 0.0182 | 0.0230 |

### 확인 사항

- 기존 공유 모델 FP 150,411 / FN 10,528을 기존 저장 결과와 대조해 일치를 확인했다.
- 문장 질환 순서·긍정부정 순서, 환자 분할 독립성, 공식 test 영상 일치를 확인했다.
- 9개 항의 합이 T2I–I2T 내적을 재구성함을 확인했다(오차 < 1e-10).
- NEG 라벨 반전과 AUROC 방향, 질환별 validation 최저 loss 선택, 저장 가중치 일치를 확인했다.
- Hernia는 validation에서 초기 가중치가 선택됐다.
- 14개 질환 중 PNC 상승 11개, 하락 3개. No Finding PNC도 하락했다.

### 9개 항의 긍정·부정 점수 학습 전후

기준: 기존 전체 15항목 공유 9가중치 → 이번 질환별 BCE. 같은 공식 test 영상·문장·분해 기준에서 계산. 항 표기 순서는 T2I × I2T. 값은 항별 가중 내적의 표본 평균. Δ는 학습 후 − 학습 전.

#### Atelectasis · 해당 라벨 있음

| 항 | S+ 전 | S+ 후 | ΔS+ | S− 전 | S− 후 | ΔS− |
|---|---:|---:|---:|---:|---:|---:|
| mean_mean | 0.0977 | 0.0130 | -0.0847 | 0.1120 | 0.0149 | -0.0971 |
| mean_noise | 0.0235 | -0.0241 | -0.0476 | 0.0060 | -0.0062 | -0.0122 |
| mean_residual | -0.0027 | -0.0020 | 0.0007 | 0.0327 | 0.0240 | -0.0087 |
| noise_mean | 0.0049 | 0.0073 | 0.0024 | 0.0029 | 0.0044 | 0.0014 |
| noise_noise | 0.0029 | -0.0006 | -0.0034 | -0.0070 | 0.0014 | 0.0084 |
| noise_residual | 0.0059 | 0.0028 | -0.0030 | 0.0098 | 0.0047 | -0.0051 |
| residual_mean | -0.0238 | -0.0312 | -0.0074 | -0.0300 | -0.0393 | -0.0093 |
| residual_noise | 0.0001 | -0.0010 | -0.0011 | -0.0000 | 0.0001 | 0.0002 |
| residual_residual | -0.0077 | -0.0127 | -0.0050 | -0.0098 | -0.0162 | -0.0063 |
| 합계 | 0.1007 | -0.0485 | -0.1492 | 0.1167 | -0.0121 | -0.1288 |
#### Atelectasis · 해당 라벨 없음

| 항 | S+ 전 | S+ 후 | ΔS+ | S− 전 | S− 후 | ΔS− |
|---|---:|---:|---:|---:|---:|---:|
| mean_mean | 0.0836 | 0.0111 | -0.0725 | 0.1284 | 0.0171 | -0.1114 |
| mean_noise | 0.0230 | -0.0236 | -0.0466 | 0.0023 | -0.0024 | -0.0047 |
| mean_residual | -0.0779 | -0.0571 | 0.0208 | 0.1013 | 0.0743 | -0.0270 |
| noise_mean | 0.0058 | 0.0087 | 0.0029 | 0.0055 | 0.0082 | 0.0027 |
| noise_noise | 0.0091 | -0.0018 | -0.0109 | -0.0040 | 0.0008 | 0.0048 |
| noise_residual | 0.0089 | 0.0043 | -0.0046 | 0.0147 | 0.0071 | -0.0076 |
| residual_mean | -0.0093 | -0.0121 | -0.0029 | -0.0034 | -0.0045 | -0.0011 |
| residual_noise | 0.0016 | -0.0109 | -0.0125 | 0.0001 | -0.0008 | -0.0009 |
| residual_residual | -0.0110 | -0.0181 | -0.0071 | -0.0100 | -0.0165 | -0.0065 |
| 합계 | 0.0339 | -0.0996 | -0.1335 | 0.2350 | 0.0833 | -0.1517 |
#### Cardiomegaly · 해당 라벨 있음

| 항 | S+ 전 | S+ 후 | ΔS+ | S− 전 | S− 후 | ΔS− |
|---|---:|---:|---:|---:|---:|---:|
| mean_mean | 0.1181 | 0.0142 | -0.1038 | 0.0656 | 0.0079 | -0.0577 |
| mean_noise | 0.0210 | -0.1057 | -0.1267 | 0.0032 | -0.0162 | -0.0194 |
| mean_residual | 0.0960 | 0.0808 | -0.0152 | 0.1128 | 0.0949 | -0.0178 |
| noise_mean | 0.0061 | -0.0312 | -0.0374 | 0.0068 | -0.0343 | -0.0411 |
| noise_noise | 0.0141 | -0.0137 | -0.0278 | -0.0004 | 0.0004 | 0.0007 |
| noise_residual | -0.0049 | 0.0033 | 0.0082 | 0.0076 | -0.0052 | -0.0128 |
| residual_mean | -0.0365 | -0.0398 | -0.0032 | -0.0404 | -0.0440 | -0.0036 |
| residual_noise | -0.0079 | 0.0536 | 0.0615 | -0.0034 | 0.0228 | 0.0262 |
| residual_residual | -0.0048 | 0.0587 | 0.0635 | -0.0005 | 0.0060 | 0.0064 |
| 합계 | 0.2013 | 0.0203 | -0.1810 | 0.1514 | 0.0323 | -0.1191 |
#### Cardiomegaly · 해당 라벨 없음

| 항 | S+ 전 | S+ 후 | ΔS+ | S− 전 | S− 후 | ΔS− |
|---|---:|---:|---:|---:|---:|---:|
| mean_mean | 0.0974 | 0.0117 | -0.0856 | 0.1253 | 0.0151 | -0.1102 |
| mean_noise | 0.0326 | -0.1642 | -0.1969 | 0.0087 | -0.0436 | -0.0523 |
| mean_residual | -0.0076 | -0.0064 | 0.0012 | 0.1968 | 0.1656 | -0.0311 |
| noise_mean | 0.0054 | -0.0274 | -0.0327 | 0.0046 | -0.0233 | -0.0279 |
| noise_noise | 0.0271 | -0.0263 | -0.0535 | 0.0010 | -0.0010 | -0.0020 |
| noise_residual | -0.0084 | 0.0057 | 0.0141 | 0.0025 | -0.0017 | -0.0042 |
| residual_mean | 0.0026 | 0.0028 | 0.0002 | 0.0151 | 0.0165 | 0.0013 |
| residual_noise | -0.0026 | 0.0177 | 0.0203 | -0.0005 | 0.0036 | 0.0042 |
| residual_residual | -0.0065 | 0.0805 | 0.0870 | -0.0047 | 0.0580 | 0.0627 |
| 합계 | 0.1400 | -0.1059 | -0.2458 | 0.3488 | 0.1892 | -0.1595 |
#### Effusion · 해당 라벨 있음

| 항 | S+ 전 | S+ 후 | ΔS+ | S− 전 | S− 후 | ΔS− |
|---|---:|---:|---:|---:|---:|---:|
| mean_mean | 0.0891 | 0.0441 | -0.0450 | 0.0664 | 0.0329 | -0.0335 |
| mean_noise | 0.0126 | -0.0481 | -0.0607 | -0.0019 | 0.0071 | 0.0089 |
| mean_residual | -0.0959 | -0.1398 | -0.0439 | -0.1650 | -0.2404 | -0.0754 |
| noise_mean | 0.0037 | 0.0056 | 0.0019 | 0.0011 | 0.0016 | 0.0006 |
| noise_noise | 0.0084 | -0.0108 | -0.0192 | 0.0004 | -0.0006 | -0.0010 |
| noise_residual | -0.0053 | -0.0038 | 0.0015 | 0.0044 | 0.0032 | -0.0012 |
| residual_mean | -0.0297 | 0.0525 | 0.0822 | 0.0067 | -0.0118 | -0.0184 |
| residual_noise | 0.0011 | 0.0036 | 0.0025 | -0.0004 | -0.0014 | -0.0010 |
| residual_residual | -0.0120 | -0.0452 | -0.0332 | -0.0211 | -0.0795 | -0.0584 |
| 합계 | -0.0281 | -0.1420 | -0.1139 | -0.1094 | -0.2889 | -0.1796 |
#### Effusion · 해당 라벨 없음

| 항 | S+ 전 | S+ 후 | ΔS+ | S− 전 | S− 후 | ΔS− |
|---|---:|---:|---:|---:|---:|---:|
| mean_mean | 0.1337 | 0.0662 | -0.0675 | 0.1515 | 0.0750 | -0.0765 |
| mean_noise | 0.0135 | -0.0516 | -0.0651 | -0.0069 | 0.0265 | 0.0334 |
| mean_residual | -0.1165 | -0.1698 | -0.0533 | 0.0997 | 0.1453 | 0.0456 |
| noise_mean | 0.0047 | 0.0071 | 0.0024 | 0.0028 | 0.0042 | 0.0014 |
| noise_noise | 0.0078 | -0.0100 | -0.0178 | -0.0012 | 0.0016 | 0.0028 |
| noise_residual | -0.0031 | -0.0022 | 0.0009 | 0.0027 | 0.0019 | -0.0008 |
| residual_mean | 0.0025 | -0.0044 | -0.0069 | 0.0274 | -0.0483 | -0.0756 |
| residual_noise | 0.0007 | 0.0022 | 0.0016 | -0.0001 | -0.0003 | -0.0002 |
| residual_residual | -0.0087 | -0.0326 | -0.0239 | -0.0121 | -0.0454 | -0.0334 |
| 합계 | 0.0346 | -0.1951 | -0.2297 | 0.2637 | 0.1604 | -0.1033 |
#### Infiltration · 해당 라벨 있음

| 항 | S+ 전 | S+ 후 | ΔS+ | S− 전 | S− 후 | ΔS− |
|---|---:|---:|---:|---:|---:|---:|
| mean_mean | 0.0780 | 0.0456 | -0.0324 | 0.0732 | 0.0428 | -0.0304 |
| mean_noise | 0.0117 | 0.0317 | 0.0200 | -0.0111 | -0.0301 | -0.0190 |
| mean_residual | -0.1183 | -0.0754 | 0.0429 | -0.0959 | -0.0611 | 0.0348 |
| noise_mean | 0.0055 | 0.0101 | 0.0046 | 0.0033 | 0.0061 | 0.0028 |
| noise_noise | 0.0160 | 0.0048 | -0.0112 | -0.0112 | -0.0034 | 0.0078 |
| noise_residual | -0.0129 | 0.0431 | 0.0561 | 0.0223 | -0.0745 | -0.0968 |
| residual_mean | -0.0108 | 0.0027 | 0.0135 | 0.0040 | -0.0010 | -0.0050 |
| residual_noise | 0.0028 | -0.0071 | -0.0099 | 0.0013 | -0.0033 | -0.0046 |
| residual_residual | -0.0075 | -0.0520 | -0.0445 | -0.0280 | -0.1938 | -0.1658 |
| 합계 | -0.0356 | 0.0036 | 0.0392 | -0.0421 | -0.3183 | -0.2762 |
#### Infiltration · 해당 라벨 없음

| 항 | S+ 전 | S+ 후 | ΔS+ | S− 전 | S− 후 | ΔS− |
|---|---:|---:|---:|---:|---:|---:|
| mean_mean | 0.1244 | 0.0728 | -0.0517 | 0.1367 | 0.0800 | -0.0568 |
| mean_noise | 0.0096 | 0.0259 | 0.0164 | -0.0211 | -0.0572 | -0.0361 |
| mean_residual | -0.2253 | -0.1436 | 0.0818 | 0.0120 | 0.0076 | -0.0044 |
| noise_mean | 0.0033 | 0.0061 | 0.0028 | 0.0006 | 0.0012 | 0.0005 |
| noise_noise | -0.0006 | -0.0002 | 0.0004 | -0.0054 | -0.0016 | 0.0038 |
| noise_residual | -0.0038 | 0.0127 | 0.0165 | -0.0020 | 0.0066 | 0.0086 |
| residual_mean | 0.0063 | -0.0015 | -0.0078 | 0.0050 | -0.0012 | -0.0062 |
| residual_noise | 0.0028 | -0.0071 | -0.0098 | -0.0003 | 0.0007 | 0.0010 |
| residual_residual | -0.0049 | -0.0339 | -0.0290 | -0.0240 | -0.1660 | -0.1420 |
| 합계 | -0.0883 | -0.0688 | 0.0196 | 0.1016 | -0.1300 | -0.2316 |
#### Mass · 해당 라벨 있음

| 항 | S+ 전 | S+ 후 | ΔS+ | S− 전 | S− 후 | ΔS− |
|---|---:|---:|---:|---:|---:|---:|
| mean_mean | 0.0703 | -0.0381 | -0.1083 | 0.0912 | -0.0494 | -0.1405 |
| mean_noise | 0.0205 | 0.1037 | 0.0832 | 0.0044 | 0.0221 | 0.0177 |
| mean_residual | -0.0150 | -0.0312 | -0.0162 | -0.1477 | -0.3076 | -0.1599 |
| noise_mean | -0.0013 | -0.0041 | -0.0028 | -0.0055 | -0.0172 | -0.0117 |
| noise_noise | -0.0232 | 0.0489 | 0.0721 | -0.0092 | 0.0193 | 0.0285 |
| noise_residual | 0.0077 | 0.0918 | 0.0841 | -0.0105 | -0.1248 | -0.1143 |
| residual_mean | -0.0038 | -0.0010 | 0.0027 | -0.0252 | -0.0070 | 0.0182 |
| residual_noise | 0.0007 | 0.0078 | 0.0071 | 0.0009 | 0.0107 | 0.0097 |
| residual_residual | -0.0065 | 0.0667 | 0.0732 | -0.0195 | 0.1992 | 0.2187 |
| 합계 | 0.0493 | 0.2444 | 0.1950 | -0.1211 | -0.2548 | -0.1337 |
#### Mass · 해당 라벨 없음

| 항 | S+ 전 | S+ 후 | ΔS+ | S− 전 | S− 후 | ΔS− |
|---|---:|---:|---:|---:|---:|---:|
| mean_mean | 0.1235 | -0.0669 | -0.1903 | 0.1349 | -0.0731 | -0.2080 |
| mean_noise | 0.0174 | 0.0876 | 0.0703 | -0.0051 | -0.0257 | -0.0206 |
| mean_residual | -0.1124 | -0.2342 | -0.1218 | -0.0718 | -0.1496 | -0.0778 |
| noise_mean | 0.0043 | 0.0135 | 0.0091 | 0.0017 | 0.0054 | 0.0037 |
| noise_noise | 0.0057 | -0.0121 | -0.0178 | -0.0028 | 0.0060 | 0.0088 |
| noise_residual | -0.0045 | -0.0541 | -0.0496 | 0.0076 | 0.0909 | 0.0833 |
| residual_mean | 0.0038 | 0.0011 | -0.0027 | -0.0081 | -0.0022 | 0.0058 |
| residual_noise | -0.0027 | -0.0304 | -0.0277 | 0.0006 | 0.0073 | 0.0067 |
| residual_residual | -0.0088 | 0.0900 | 0.0988 | -0.0187 | 0.1907 | 0.2094 |
| 합계 | 0.0262 | -0.2055 | -0.2317 | 0.0384 | 0.0497 | 0.0112 |
#### Nodule · 해당 라벨 있음

| 항 | S+ 전 | S+ 후 | ΔS+ | S− 전 | S− 후 | ΔS− |
|---|---:|---:|---:|---:|---:|---:|
| mean_mean | 0.1127 | -0.0413 | -0.1540 | 0.1218 | -0.0446 | -0.1664 |
| mean_noise | 0.0092 | -0.0332 | -0.0423 | -0.0091 | 0.0330 | 0.0421 |
| mean_residual | -0.0577 | 0.0047 | 0.0624 | -0.1281 | 0.0103 | 0.1384 |
| noise_mean | -0.0016 | -0.0013 | 0.0003 | -0.0024 | -0.0019 | 0.0005 |
| noise_noise | -0.0004 | 0.0003 | 0.0007 | 0.0029 | -0.0023 | -0.0052 |
| noise_residual | -0.0055 | -0.0031 | 0.0023 | 0.0008 | 0.0005 | -0.0003 |
| residual_mean | -0.0018 | -0.0004 | 0.0015 | -0.0184 | -0.0036 | 0.0148 |
| residual_noise | -0.0005 | -0.0013 | -0.0007 | 0.0024 | 0.0055 | 0.0032 |
| residual_residual | -0.0095 | 0.0326 | 0.0420 | -0.0168 | 0.0578 | 0.0746 |
| 합계 | 0.0448 | -0.0430 | -0.0878 | -0.0468 | 0.0547 | 0.1015 |
#### Nodule · 해당 라벨 없음

| 항 | S+ 전 | S+ 후 | ΔS+ | S− 전 | S− 후 | ΔS− |
|---|---:|---:|---:|---:|---:|---:|
| mean_mean | 0.1318 | -0.0483 | -0.1801 | 0.1343 | -0.0492 | -0.1835 |
| mean_noise | 0.0109 | -0.0395 | -0.0504 | -0.0096 | 0.0349 | 0.0446 |
| mean_residual | -0.0149 | 0.0012 | 0.0161 | -0.1101 | 0.0089 | 0.1190 |
| noise_mean | 0.0026 | 0.0020 | -0.0005 | 0.0022 | 0.0017 | -0.0005 |
| noise_noise | 0.0074 | -0.0059 | -0.0133 | -0.0003 | 0.0002 | 0.0005 |
| noise_residual | -0.0026 | -0.0015 | 0.0011 | 0.0105 | 0.0061 | -0.0045 |
| residual_mean | 0.0056 | 0.0011 | -0.0045 | -0.0040 | -0.0008 | 0.0032 |
| residual_noise | -0.0034 | -0.0078 | -0.0045 | 0.0015 | 0.0036 | 0.0020 |
| residual_residual | -0.0106 | 0.0365 | 0.0471 | -0.0182 | 0.0625 | 0.0806 |
| 합계 | 0.1268 | -0.0622 | -0.1890 | 0.0063 | 0.0679 | 0.0615 |
#### Pneumonia · 해당 라벨 있음

| 항 | S+ 전 | S+ 후 | ΔS+ | S− 전 | S− 후 | ΔS− |
|---|---:|---:|---:|---:|---:|---:|
| mean_mean | 0.0645 | -0.0739 | -0.1385 | 0.0744 | -0.0852 | -0.1596 |
| mean_noise | 0.0174 | 0.0333 | 0.0159 | 0.0074 | 0.0141 | 0.0068 |
| mean_residual | 0.0485 | 0.0544 | 0.0058 | -0.0422 | -0.0473 | -0.0051 |
| noise_mean | 0.0034 | 0.0073 | 0.0039 | 0.0064 | 0.0138 | 0.0074 |
| noise_noise | 0.0182 | 0.0065 | -0.0117 | -0.0011 | -0.0004 | 0.0007 |
| noise_residual | 0.0063 | -0.0049 | -0.0112 | 0.0312 | -0.0246 | -0.0558 |
| residual_mean | -0.0301 | 0.0007 | 0.0308 | -0.0325 | 0.0008 | 0.0332 |
| residual_noise | 0.0020 | -0.0019 | -0.0040 | 0.0015 | -0.0015 | -0.0030 |
| residual_residual | -0.0032 | -0.0115 | -0.0083 | -0.0149 | -0.0536 | -0.0388 |
| 합계 | 0.1271 | 0.0098 | -0.1172 | 0.0302 | -0.1838 | -0.2140 |
#### Pneumonia · 해당 라벨 없음

| 항 | S+ 전 | S+ 후 | ΔS+ | S− 전 | S− 후 | ΔS− |
|---|---:|---:|---:|---:|---:|---:|
| mean_mean | 0.1144 | -0.1310 | -0.2455 | 0.1254 | -0.1436 | -0.2690 |
| mean_noise | 0.0149 | 0.0286 | 0.0137 | 0.0044 | 0.0085 | 0.0041 |
| mean_residual | 0.1041 | 0.1165 | 0.0125 | 0.0658 | 0.0736 | 0.0079 |
| noise_mean | 0.0009 | 0.0020 | 0.0011 | 0.0027 | 0.0058 | 0.0031 |
| noise_noise | -0.0072 | -0.0026 | 0.0046 | -0.0088 | -0.0031 | 0.0056 |
| noise_residual | 0.0046 | -0.0037 | -0.0083 | 0.0099 | -0.0078 | -0.0176 |
| residual_mean | -0.0117 | 0.0003 | 0.0119 | -0.0146 | 0.0003 | 0.0149 |
| residual_noise | 0.0011 | -0.0011 | -0.0022 | 0.0005 | -0.0005 | -0.0011 |
| residual_residual | -0.0049 | -0.0178 | -0.0128 | -0.0142 | -0.0512 | -0.0370 |
| 합계 | 0.2163 | -0.0087 | -0.2250 | 0.1711 | -0.1180 | -0.2891 |
#### Pneumothorax · 해당 라벨 있음

| 항 | S+ 전 | S+ 후 | ΔS+ | S− 전 | S− 후 | ΔS− |
|---|---:|---:|---:|---:|---:|---:|
| mean_mean | 0.0521 | 0.0296 | -0.0225 | 0.0481 | 0.0273 | -0.0207 |
| mean_noise | 0.0253 | -0.1642 | -0.1894 | 0.0320 | -0.2081 | -0.2400 |
| mean_residual | 0.0430 | 0.0942 | 0.0512 | 0.0910 | 0.1992 | 0.1083 |
| noise_mean | -0.0047 | 0.0485 | 0.0532 | -0.0027 | 0.0276 | 0.0303 |
| noise_noise | -0.0287 | -0.0572 | -0.0285 | -0.0282 | -0.0562 | -0.0280 |
| noise_residual | 0.0119 | 0.0976 | 0.0857 | 0.0013 | 0.0108 | 0.0095 |
| residual_mean | 0.0047 | 0.0016 | -0.0031 | 0.0034 | 0.0012 | -0.0022 |
| residual_noise | 0.0012 | 0.0002 | -0.0010 | -0.0002 | -0.0000 | 0.0002 |
| residual_residual | -0.0057 | -0.0450 | -0.0394 | -0.0136 | -0.1080 | -0.0944 |
| 합계 | 0.0991 | 0.0053 | -0.0938 | 0.1311 | -0.1061 | -0.2372 |
#### Pneumothorax · 해당 라벨 없음

| 항 | S+ 전 | S+ 후 | ΔS+ | S− 전 | S− 후 | ΔS− |
|---|---:|---:|---:|---:|---:|---:|
| mean_mean | 0.0824 | 0.0469 | -0.0356 | 0.0790 | 0.0449 | -0.0341 |
| mean_noise | 0.0358 | -0.2325 | -0.2683 | 0.0424 | -0.2754 | -0.3178 |
| mean_residual | -0.0300 | -0.0658 | -0.0358 | 0.1963 | 0.4299 | 0.2336 |
| noise_mean | 0.0022 | -0.0230 | -0.0253 | 0.0037 | -0.0384 | -0.0421 |
| noise_noise | 0.0109 | 0.0218 | 0.0108 | 0.0170 | 0.0338 | 0.0169 |
| noise_residual | 0.0012 | 0.0100 | 0.0087 | 0.0051 | 0.0417 | 0.0366 |
| residual_mean | 0.0018 | 0.0006 | -0.0012 | 0.0005 | 0.0002 | -0.0003 |
| residual_noise | 0.0006 | 0.0001 | -0.0005 | 0.0013 | 0.0002 | -0.0011 |
| residual_residual | -0.0052 | -0.0416 | -0.0363 | -0.0064 | -0.0509 | -0.0445 |
| 합계 | 0.0997 | -0.2837 | -0.3833 | 0.3388 | 0.1859 | -0.1529 |
#### Consolidation · 해당 라벨 있음

| 항 | S+ 전 | S+ 후 | ΔS+ | S− 전 | S− 후 | ΔS− |
|---|---:|---:|---:|---:|---:|---:|
| mean_mean | 0.0647 | -0.0437 | -0.1085 | 0.0597 | -0.0403 | -0.1000 |
| mean_noise | 0.0203 | 0.1359 | 0.1156 | -0.0009 | -0.0059 | -0.0050 |
| mean_residual | 0.0290 | 0.0566 | 0.0276 | -0.0445 | -0.0868 | -0.0424 |
| noise_mean | 0.0054 | -0.0037 | -0.0091 | 0.0062 | -0.0042 | -0.0105 |
| noise_noise | 0.0270 | -0.0031 | -0.0300 | -0.0053 | 0.0006 | 0.0059 |
| noise_residual | -0.0076 | 0.0029 | 0.0106 | 0.0309 | -0.0119 | -0.0428 |
| residual_mean | -0.0209 | -0.0048 | 0.0162 | -0.0167 | -0.0038 | 0.0129 |
| residual_noise | 0.0011 | -0.0006 | -0.0018 | 0.0008 | -0.0005 | -0.0013 |
| residual_residual | -0.0045 | -0.0509 | -0.0464 | -0.0213 | -0.2404 | -0.2191 |
| 합계 | 0.1145 | 0.0887 | -0.0258 | 0.0090 | -0.3932 | -0.4023 |
#### Consolidation · 해당 라벨 없음

| 항 | S+ 전 | S+ 후 | ΔS+ | S− 전 | S− 후 | ΔS− |
|---|---:|---:|---:|---:|---:|---:|
| mean_mean | 0.1223 | -0.0827 | -0.2050 | 0.1358 | -0.0918 | -0.2276 |
| mean_noise | 0.0159 | 0.1062 | 0.0904 | -0.0082 | -0.0552 | -0.0469 |
| mean_residual | -0.0036 | -0.0071 | -0.0035 | 0.1150 | 0.2247 | 0.1096 |
| noise_mean | 0.0031 | -0.0021 | -0.0051 | 0.0035 | -0.0024 | -0.0059 |
| noise_noise | 0.0052 | -0.0006 | -0.0057 | -0.0083 | 0.0009 | 0.0093 |
| noise_residual | -0.0008 | 0.0003 | 0.0011 | 0.0097 | -0.0037 | -0.0135 |
| residual_mean | -0.0002 | -0.0000 | 0.0002 | -0.0033 | -0.0007 | 0.0025 |
| residual_noise | 0.0006 | -0.0004 | -0.0010 | 0.0001 | -0.0000 | -0.0001 |
| residual_residual | -0.0030 | -0.0339 | -0.0309 | -0.0151 | -0.1709 | -0.1558 |
| 합계 | 0.1394 | -0.0202 | -0.1596 | 0.2292 | -0.0992 | -0.3283 |
#### Edema · 해당 라벨 있음

| 항 | S+ 전 | S+ 후 | ΔS+ | S− 전 | S− 후 | ΔS− |
|---|---:|---:|---:|---:|---:|---:|
| mean_mean | 0.0575 | -0.0482 | -0.1057 | 0.0440 | -0.0369 | -0.0809 |
| mean_noise | 0.0242 | -0.0820 | -0.1062 | 0.0051 | -0.0174 | -0.0226 |
| mean_residual | 0.0968 | 0.1184 | 0.0215 | 0.1299 | 0.1588 | 0.0289 |
| noise_mean | 0.0141 | -0.2041 | -0.2182 | 0.0236 | -0.3409 | -0.3645 |
| noise_noise | 0.0812 | 0.1542 | 0.0730 | 0.0144 | 0.0274 | 0.0130 |
| noise_residual | -0.0314 | 0.2482 | 0.2797 | 0.0258 | -0.2037 | -0.2295 |
| residual_mean | -0.0272 | -0.0634 | -0.0363 | -0.0339 | -0.0791 | -0.0452 |
| residual_noise | -0.0004 | 0.0063 | 0.0067 | -0.0007 | 0.0109 | 0.0116 |
| residual_residual | -0.0143 | 0.0729 | 0.0872 | -0.0047 | 0.0239 | 0.0286 |
| 합계 | 0.2005 | 0.2023 | 0.0019 | 0.2036 | -0.4570 | -0.6606 |
#### Edema · 해당 라벨 없음

| 항 | S+ 전 | S+ 후 | ΔS+ | S− 전 | S− 후 | ΔS− |
|---|---:|---:|---:|---:|---:|---:|
| mean_mean | 0.0927 | -0.0776 | -0.1704 | 0.1290 | -0.1081 | -0.2371 |
| mean_noise | 0.0397 | -0.1349 | -0.1746 | 0.0110 | -0.0373 | -0.0483 |
| mean_residual | 0.0500 | 0.0611 | 0.0111 | 0.3131 | 0.3827 | 0.0696 |
| noise_mean | 0.0062 | -0.0892 | -0.0954 | 0.0101 | -0.1461 | -0.1562 |
| noise_noise | 0.0371 | 0.0705 | 0.0334 | 0.0042 | 0.0080 | 0.0038 |
| noise_residual | -0.0151 | 0.1192 | 0.1343 | 0.0063 | -0.0496 | -0.0559 |
| residual_mean | 0.0027 | 0.0062 | 0.0036 | 0.0109 | 0.0255 | 0.0146 |
| residual_noise | 0.0032 | -0.0499 | -0.0531 | 0.0000 | -0.0006 | -0.0007 |
| residual_residual | -0.0087 | 0.0441 | 0.0528 | -0.0040 | 0.0202 | 0.0241 |
| 합계 | 0.2078 | -0.0505 | -0.2583 | 0.4807 | 0.0947 | -0.3861 |
#### Emphysema · 해당 라벨 있음

| 항 | S+ 전 | S+ 후 | ΔS+ | S− 전 | S− 후 | ΔS− |
|---|---:|---:|---:|---:|---:|---:|
| mean_mean | 0.1126 | 0.0786 | -0.0340 | 0.0722 | 0.0504 | -0.0218 |
| mean_noise | -0.0091 | 0.0155 | 0.0246 | 0.0022 | -0.0038 | -0.0060 |
| mean_residual | -0.1880 | -0.1214 | 0.0666 | -0.0818 | -0.0528 | 0.0290 |
| noise_mean | -0.0020 | -0.0087 | -0.0067 | -0.0038 | -0.0166 | -0.0129 |
| noise_noise | 0.0006 | 0.0018 | 0.0012 | -0.0121 | -0.0370 | -0.0249 |
| noise_residual | -0.0088 | -0.0328 | -0.0240 | -0.0133 | -0.0493 | -0.0360 |
| residual_mean | 0.0135 | -0.0008 | -0.0143 | 0.0119 | -0.0007 | -0.0126 |
| residual_noise | 0.0011 | 0.0080 | 0.0069 | -0.0003 | -0.0023 | -0.0020 |
| residual_residual | -0.0154 | -0.1170 | -0.1017 | -0.0307 | -0.2335 | -0.2028 |
| 합계 | -0.0954 | -0.1768 | -0.0814 | -0.0556 | -0.3456 | -0.2900 |
#### Emphysema · 해당 라벨 없음

| 항 | S+ 전 | S+ 후 | ΔS+ | S− 전 | S− 후 | ΔS− |
|---|---:|---:|---:|---:|---:|---:|
| mean_mean | 0.1691 | 0.1181 | -0.0510 | 0.1632 | 0.1140 | -0.0493 |
| mean_noise | -0.0117 | 0.0199 | 0.0316 | -0.0049 | 0.0083 | 0.0132 |
| mean_residual | -0.2351 | -0.1519 | 0.0833 | -0.0192 | -0.0124 | 0.0068 |
| noise_mean | 0.0062 | 0.0271 | 0.0210 | 0.0051 | 0.0226 | 0.0175 |
| noise_noise | -0.0053 | -0.0162 | -0.0109 | -0.0015 | -0.0044 | -0.0030 |
| noise_residual | -0.0001 | -0.0003 | -0.0002 | 0.0092 | 0.0343 | 0.0251 |
| residual_mean | 0.0054 | -0.0003 | -0.0057 | 0.0044 | -0.0002 | -0.0046 |
| residual_noise | -0.0001 | -0.0006 | -0.0005 | -0.0013 | -0.0091 | -0.0078 |
| residual_residual | -0.0054 | -0.0408 | -0.0354 | -0.0116 | -0.0886 | -0.0770 |
| 합계 | -0.0769 | -0.0449 | 0.0320 | 0.1435 | 0.0644 | -0.0791 |
#### Fibrosis · 해당 라벨 있음

| 항 | S+ 전 | S+ 후 | ΔS+ | S− 전 | S− 후 | ΔS− |
|---|---:|---:|---:|---:|---:|---:|
| mean_mean | 0.1730 | 0.0504 | -0.1226 | 0.1704 | 0.0497 | -0.1207 |
| mean_noise | -0.0061 | -0.0271 | -0.0210 | -0.0175 | -0.0774 | -0.0600 |
| mean_residual | -0.0389 | -0.0304 | 0.0085 | -0.0646 | -0.0504 | 0.0142 |
| noise_mean | -0.0019 | -0.0060 | -0.0041 | -0.0038 | -0.0121 | -0.0082 |
| noise_noise | -0.0032 | 0.0013 | 0.0045 | 0.0018 | -0.0007 | -0.0025 |
| noise_residual | 0.0069 | 0.0089 | 0.0020 | 0.0011 | 0.0014 | 0.0003 |
| residual_mean | -0.0068 | -0.0042 | 0.0026 | -0.0349 | -0.0216 | 0.0133 |
| residual_noise | 0.0016 | 0.0193 | 0.0177 | 0.0006 | 0.0071 | 0.0065 |
| residual_residual | -0.0066 | 0.0803 | 0.0869 | -0.0069 | 0.0841 | 0.0910 |
| 합계 | 0.1180 | 0.0925 | -0.0254 | 0.0461 | -0.0200 | -0.0661 |
#### Fibrosis · 해당 라벨 없음

| 항 | S+ 전 | S+ 후 | ΔS+ | S− 전 | S− 후 | ΔS− |
|---|---:|---:|---:|---:|---:|---:|
| mean_mean | 0.1617 | 0.0471 | -0.1145 | 0.1500 | 0.0437 | -0.1063 |
| mean_noise | 0.0016 | 0.0069 | 0.0053 | -0.0122 | -0.0541 | -0.0419 |
| mean_residual | -0.3027 | -0.2363 | 0.0664 | -0.2397 | -0.1872 | 0.0526 |
| noise_mean | 0.0068 | 0.0212 | 0.0145 | 0.0051 | 0.0161 | 0.0110 |
| noise_noise | 0.0028 | -0.0012 | -0.0039 | -0.0068 | 0.0029 | 0.0097 |
| noise_residual | 0.0116 | 0.0150 | 0.0034 | 0.0220 | 0.0284 | 0.0064 |
| residual_mean | 0.0090 | 0.0056 | -0.0034 | -0.0054 | -0.0034 | 0.0021 |
| residual_noise | 0.0008 | 0.0097 | 0.0089 | 0.0015 | 0.0178 | 0.0163 |
| residual_residual | -0.0040 | 0.0488 | 0.0528 | -0.0092 | 0.1123 | 0.1215 |
| 합계 | -0.1126 | -0.0833 | 0.0293 | -0.0949 | -0.0236 | 0.0713 |
#### Pleural Thickening · 해당 라벨 있음

| 항 | S+ 전 | S+ 후 | ΔS+ | S− 전 | S− 후 | ΔS− |
|---|---:|---:|---:|---:|---:|---:|
| mean_mean | 0.1110 | -0.0041 | -0.1151 | 0.1069 | -0.0040 | -0.1108 |
| mean_noise | 0.0021 | 0.0009 | -0.0013 | -0.0056 | -0.0023 | 0.0033 |
| mean_residual | -0.0691 | -0.0471 | 0.0219 | -0.1892 | -0.1291 | 0.0601 |
| noise_mean | -0.0044 | 0.0044 | 0.0089 | -0.0044 | 0.0045 | 0.0089 |
| noise_noise | 0.0002 | -0.0004 | -0.0006 | 0.0019 | -0.0041 | -0.0060 |
| noise_residual | -0.0023 | -0.0096 | -0.0074 | -0.0120 | -0.0511 | -0.0391 |
| residual_mean | 0.0028 | 0.0001 | -0.0027 | -0.0049 | -0.0001 | 0.0048 |
| residual_noise | 0.0003 | 0.0028 | 0.0025 | 0.0005 | 0.0050 | 0.0045 |
| residual_residual | -0.0040 | -0.0137 | -0.0097 | -0.0207 | -0.0715 | -0.0508 |
| 합계 | 0.0367 | -0.0668 | -0.1035 | -0.1276 | -0.2527 | -0.1251 |
#### Pleural Thickening · 해당 라벨 없음

| 항 | S+ 전 | S+ 후 | ΔS+ | S− 전 | S− 후 | ΔS− |
|---|---:|---:|---:|---:|---:|---:|
| mean_mean | 0.1384 | -0.0051 | -0.1435 | 0.1481 | -0.0055 | -0.1537 |
| mean_noise | 0.0034 | 0.0014 | -0.0020 | -0.0090 | -0.0037 | 0.0054 |
| mean_residual | -0.0615 | -0.0420 | 0.0195 | -0.1018 | -0.0695 | 0.0323 |
| noise_mean | 0.0024 | -0.0024 | -0.0048 | 0.0024 | -0.0024 | -0.0049 |
| noise_noise | 0.0086 | -0.0180 | -0.0266 | 0.0007 | -0.0015 | -0.0022 |
| noise_residual | -0.0029 | -0.0124 | -0.0095 | 0.0111 | 0.0474 | 0.0362 |
| residual_mean | 0.0139 | 0.0004 | -0.0136 | 0.0087 | 0.0002 | -0.0085 |
| residual_noise | -0.0022 | -0.0201 | -0.0179 | 0.0005 | 0.0049 | 0.0043 |
| residual_residual | -0.0064 | -0.0221 | -0.0157 | -0.0152 | -0.0523 | -0.0372 |
| 합계 | 0.0937 | -0.1203 | -0.2140 | 0.0457 | -0.0825 | -0.1281 |
#### Hernia · 해당 라벨 있음

| 항 | S+ 전 | S+ 후 | ΔS+ | S− 전 | S− 후 | ΔS− |
|---|---:|---:|---:|---:|---:|---:|
| mean_mean | 0.1380 | 0.0649 | -0.0731 | 0.1795 | 0.0845 | -0.0951 |
| mean_noise | -0.0138 | -0.0505 | -0.0368 | -0.0139 | -0.0511 | -0.0372 |
| mean_residual | -0.1539 | -0.0449 | 0.1089 | 0.0143 | 0.0042 | -0.0101 |
| noise_mean | 0.0024 | -0.0017 | -0.0041 | 0.0005 | -0.0003 | -0.0008 |
| noise_noise | -0.0087 | 0.0012 | 0.0099 | -0.0090 | 0.0013 | 0.0103 |
| noise_residual | -0.0044 | 0.0012 | 0.0056 | -0.0071 | 0.0019 | 0.0090 |
| residual_mean | 0.0553 | -0.0435 | -0.0988 | 0.0687 | -0.0541 | -0.1228 |
| residual_noise | -0.0083 | 0.0237 | 0.0320 | -0.0070 | 0.0200 | 0.0270 |
| residual_residual | -0.0046 | 0.0401 | 0.0447 | -0.0068 | 0.0597 | 0.0665 |
| 합계 | 0.0022 | -0.0095 | -0.0117 | 0.2192 | 0.0660 | -0.1532 |
#### Hernia · 해당 라벨 없음

| 항 | S+ 전 | S+ 후 | ΔS+ | S− 전 | S− 후 | ΔS− |
|---|---:|---:|---:|---:|---:|---:|
| mean_mean | 0.1184 | 0.0557 | -0.0627 | 0.1697 | 0.0798 | -0.0899 |
| mean_noise | -0.0021 | -0.0075 | -0.0055 | -0.0008 | -0.0031 | -0.0022 |
| mean_residual | -0.4582 | -0.1339 | 0.3243 | -0.0626 | -0.0183 | 0.0443 |
| noise_mean | 0.0064 | -0.0045 | -0.0109 | 0.0070 | -0.0050 | -0.0120 |
| noise_noise | 0.0041 | -0.0006 | -0.0046 | -0.0016 | 0.0002 | 0.0019 |
| noise_residual | -0.0226 | 0.0061 | 0.0287 | 0.0035 | -0.0010 | -0.0045 |
| residual_mean | 0.0093 | -0.0073 | -0.0166 | 0.0245 | -0.0193 | -0.0438 |
| residual_noise | -0.0004 | 0.0012 | 0.0016 | -0.0011 | 0.0031 | 0.0042 |
| residual_residual | -0.0038 | 0.0332 | 0.0369 | -0.0072 | 0.0632 | 0.0703 |
| 합계 | -0.3489 | -0.0577 | 0.2912 | 0.1314 | 0.0998 | -0.0317 |
#### No Finding · 해당 라벨 있음

| 항 | S+ 전 | S+ 후 | ΔS+ | S− 전 | S− 후 | ΔS− |
|---|---:|---:|---:|---:|---:|---:|
| mean_mean | 0.1708 | -0.0081 | -0.1789 | 0.1657 | -0.0078 | -0.1735 |
| mean_noise | -0.0240 | -0.1133 | -0.0894 | -0.0024 | -0.0112 | -0.0088 |
| mean_residual | -0.0294 | -0.0251 | 0.0043 | 0.0058 | 0.0050 | -0.0008 |
| noise_mean | 0.0020 | -0.0038 | -0.0058 | 0.0006 | -0.0011 | -0.0017 |
| noise_noise | -0.0064 | 0.0130 | 0.0194 | -0.0026 | 0.0053 | 0.0079 |
| noise_residual | 0.0085 | 0.0144 | 0.0060 | 0.0054 | 0.0093 | 0.0039 |
| residual_mean | -0.0043 | -0.0018 | 0.0025 | -0.0172 | -0.0073 | 0.0099 |
| residual_noise | 0.0021 | 0.0088 | 0.0067 | 0.0008 | 0.0036 | 0.0027 |
| residual_residual | -0.0181 | 0.0466 | 0.0648 | -0.0110 | 0.0284 | 0.0394 |
| 합계 | 0.1012 | -0.0692 | -0.1704 | 0.1451 | 0.0241 | -0.1210 |
#### No Finding · 해당 라벨 없음

| 항 | S+ 전 | S+ 후 | ΔS+ | S− 전 | S− 후 | ΔS− |
|---|---:|---:|---:|---:|---:|---:|
| mean_mean | 0.0900 | -0.0043 | -0.0942 | 0.0831 | -0.0039 | -0.0870 |
| mean_noise | -0.0087 | -0.0410 | -0.0323 | 0.0130 | 0.0615 | 0.0485 |
| mean_residual | -0.2374 | -0.2027 | 0.0348 | -0.1391 | -0.1188 | 0.0204 |
| noise_mean | -0.0009 | 0.0017 | 0.0025 | -0.0023 | 0.0043 | 0.0066 |
| noise_noise | -0.0018 | 0.0037 | 0.0055 | -0.0069 | 0.0142 | 0.0211 |
| noise_residual | 0.0066 | 0.0114 | 0.0047 | 0.0034 | 0.0058 | 0.0024 |
| residual_mean | -0.0073 | -0.0031 | 0.0042 | -0.0169 | -0.0072 | 0.0097 |
| residual_noise | 0.0010 | 0.0044 | 0.0034 | 0.0012 | 0.0053 | 0.0040 |
| residual_residual | -0.0255 | 0.0655 | 0.0910 | -0.0165 | 0.0425 | 0.0591 |
| 합계 | -0.1839 | -0.1644 | 0.0196 | -0.0811 | 0.0038 | 0.0849 |
<!-- end experiment -->

<a id="NIH_MedKLIP-comparison_audit"></a>

<!-- experiment NIH_MedKLIP/comparison_audit -->
## 기존 임베딩 분석과 MedKLIP 코드 대조

### 적용 기준

사용자 선택: MedKLIP 원래 T2I만 추출하고 I2T·양방향 내적 비교는 보류한다.

| 항목 | 기존 NIH_CrossAttn | 수정한 NIH_MedKLIP |
|---|---|---|
| 입력 영상·라벨 | 전체 NIH 112,120장, 실제 영상–라벨 141,537개 | 원본 pairs.npz 그대로 복사·배열별 동일성 검사 |
| 문장 | 15항목, 긍정·부정 10문형 은행에서 쌍별 무작위 선택 | 동일 texts·choices·ids·image_index·disease 재사용 |
| query 수 | 영상–문장당 query 1개 | 영상–문장당 query 1개 |
| 추출 위치 | 마지막 multihead_attn 결과 | 마지막 multihead_attn 결과 |
| 추출 시점 | query 잔차 더하기·FFN·최종 정규화 이전 | 동일 |
| 출력 정규화 | 출력별 L2 단위정규화 | 동일 |
| 방향 | T2I, I2T | T2I; 사용자 선택에 따라 역방향 보류 |
| 차원 | 768 | 공식 모델의 256 |
| 영상 전처리 | CARZero 공식 전처리 | MedKLIP 공식 전처리 |
| 텍스트 표현 | CARZero 학습 인코더 | MedKLIP Bio_ClinicalBERT CLS + 학습된 disease_embedding_layer |
| 영상 노이즈 | 현재 캐시: 224px 균등 그레이스케일 1,000장, seed 0, uint8 floor | 같은 생성 규칙·순서 |
| 노이즈 문장 | 원본 noise_tokens.npz의 선택 문장 2,000개 | 같은 choices, MedKLIP 어휘·본문 길이로 랜덤 토큰 생성 |
| 평균 방향 | 전체 단위 attention 출력 평균 | 동일 |
| 노이즈 방향 | 단위 noise attention 출력 평균 | 동일 |
| 분해 | u = alpha r + beta b + v | 공통 three_term_decomposition.analyze 사용 |
| 추가 성분 가중치 | 원본은 모두 1 | 모두 1 |
| 분류기 | 임베딩 분석과 분리 | 호출 시 오류를 내는 검증 hook 적용 |
| 그림 1 | 방향별 평면 방향각·잔차크기 히스토그램 | T2I의 같은 두 분포 |
| 그림 2 | 방향별 긍정·부정 공통 잔차 PC1, 평면 방향각 | T2I의 같은 좌표·PC1 정의·긍정/부정 분리 |
| 그림 3 | T2I·I2T 두 평면 | T2I 한 평면과 측정 호각 |
| 주 출력 | decomposition.py, figure1~3.png | 같은 파일명 |

MedKLIP은 원래 decoder의 self-attention과 FFN을 그대로 거친다. CARZero와 모델 내부 계산은 각각의 공식 구조를 유지하며, 추출하는 마지막 cross-attention 출력의 위치와 분석 정의를 맞춘다. MedKLIP decoder는 원래 T2I 방향으로만 호출한다.

### 이전 작업에서 바로잡은 내용

앞선 evaluate.py는 25,596장 × 14개 공식 질환 설명에 대한 최종 decoder 출력과 분류기 logit을 사용했다. 현재 요청의 긍정·부정 문장별 attention 임베딩 실험과 입력·추출 위치·정규화·노이즈·지표가 달랐다. 해당 코드와 결과는 `D:/Oblique/tmp/medklip_logit_superseded_20261204/`로 이동했고, 캐시는 `D:/Oblique/cache/medklip/nih_test_logit_superseded/`로 옮겼다. 앞선 선택률·logit 기여는 이번 임베딩 비교 결과에서 제외한다.

### 기존 CARZero 문서와 캐시의 차이

NIH_CrossAttn 분해 절와 decomposition.py의 보고서 문자열에는 Gaussian 설명이 남아 있다. 현재 추출 코드의 data.noise.uniform 호출, noise.noise.json 및 complete.json은 uniform_gray를 명시한다. 이번 추출은 현재 캐시 메타데이터를 기준으로 맞췄다. 원본 CARZero 분석 파일과 기존 가중치 학습 결과는 보존했다.

### 검증

- 원본과 복사된 pairs.npz의 모든 배열과 SHA256 대조.
- 배치 처리와 단일 영상–문장 decoder 호출의 attention 출력 대조.
- classifier 호출 차단; 지표 계산 경로에서 classifier logit·classifier bias 사용 제외.
- 단위벡터 3항 노름 항등식 및 잔차의 r·b 직교성 검사.
- 전체 추출·유한값·단위 노름 검사 후 complete.json 기록. 3항분해 검증은 분석 단계에서 실행.
- 최종 메타데이터와 그림은 실제 완료된 T2I 캐시에서 생성.

### 완료 검증 결과

- 전체 112,120장, 영상–라벨 141,537개, T2I 283,074개, 노이즈 2,000쌍 추출 완료.
- 원본·복사 pairs.npz SHA256 일치: `6daa323819de02985a108ce00fc865658a80314ec3e26a24b66e844cce341469`.
- 단일 쌍·배치 출력 최대 차이: 1.49e-8. 전체 단위 노름 최대 오차: 1.79e-7.
- 잔차 직교성 최대 오차: 1.30e-15. 3항 노름 항등식 검사 통과.
- figure1~3.png 생성 후 축·범례·T2I 한 방향 표시 확인.
<!-- end experiment -->

<a id="NIH_MedKLIP-decomposition"></a>

<!-- experiment NIH_MedKLIP/decomposition -->
## NIH · MedKLIP T2I 임베딩 3항분해

### 비교 조건

- CARZero의 pairs.npz를 그대로 재사용: NIH 112,120장, 실제 영상–라벨 141,537개, 긍정·부정 출력 총 283,074개. No Finding 포함.
- 각 영상–문장 쌍을 하나의 query로 decoder에 입력. 기존 CARZero와 같은 문장 내용·문형 선택·순서.
- 추출 위치: 마지막 multihead_attn의 출력. query 잔차 더하기·FFN·최종 정규화 이전. 각 출력 L2 단위정규화.
- MedKLIP의 원래 T2I만 추출. 사용자 선택에 따라 I2T와 양방향 내적 비교는 보류.
- 공식 체크포인트의 attention 출력을 사용하며 분류기 logit과 분류기 bias는 분석에서 제외. 평균·노이즈·잔차의 추가 재가중 계수는 (1, 1, 1).
- 노이즈: 기존 CARZero 캐시 메타데이터와 같은 224px 균등 그레이스케일 1,000장, seed 0, uint8 floor. 문장 선택은 원본 noise_tokens.npz 재사용. 토큰은 MedKLIP 어휘에서 본문 길이를 유지해 무작위화.
- 모델별 공식 영상 전처리와 텍스트 인코더를 유지. MedKLIP 256차원, CARZero 768차원.

$$u=\alpha r+\beta b+v,\quad \alpha=\frac{u^Tr-\gamma u^Tb}{1-\gamma^2},\quad\beta=\frac{u^Tb-\gamma u^Tr}{1-\gamma^2},\quad\gamma=r^Tb.$$

### 추정량

| 항목 | 값 |
|---|---:|
| 출력 수 | 283074 |
| 데이터 집중도 R | 0.82543467 |
| 노이즈 집중도 | 0.99992613 |
| 평균–노이즈 코사인 | 0.90230754 |
| 평균–노이즈 각도 (°) | 25.53694 |
| 노이즈 방향 코사인의 평균 | 0.74479592 |
| 평균 잔차크기 | 0.38768647 |
| 잔차크기 표준편차 | 0.13260898 |
| 평균 alpha | 0.82543467 |
| 평균 beta | -3.9002866e-15 |
| 평균 h | 0.91271733 |
| 잔차 전체 분산 | 0.16788594 |
| 전체 중심화 분산 | 0.31865761 |
| 전체 중심화 분산 중 잔차 비율 | 0.52685371 |
| 잔차 PC1 설명분산 | 0.21338981 |
| 직교성 최대 오차 | 1.2988742e-15 |

### 그림 1. 평면 방향각·잔차크기 분포

![그림 1](NIH_MedKLIP/figure1.png)

### 그림 2. 긍정·부정 문장별 잔차 PC1과 평면 방향각

![그림 2](NIH_MedKLIP/figure2.png)

### 그림 3. T2I 평균–노이즈 평면

![그림 3](NIH_MedKLIP/figure3.png)

그림 2의 PC1은 긍정·부정을 합쳐 계산하고 같은 부호와 원점을 사용한다. 그림 3은 측정한 한 평면의 각도를 그대로 표시한다. 양방향 내적·선택률 및 두 평면 간 각도는 I2T 비교 보류에 따라 계산 대상에서 제외했다.

재현: `D:\Oblique\code\analysis\NIH_MedKLIP\decomposition.py`
<!-- end experiment -->

<a id="NIH_MedKLIP_OnlyEnc-decomposition"></a>

<!-- experiment NIH_MedKLIP_OnlyEnc/decomposition -->
## NIH · MedKLIP · cross-attention 이전 · 이미지/텍스트 256차원 분해 결과

### 모델과 자료

- 공식 MedKLIP 체크포인트 고정. cross-attention 이전의 영상·텍스트 표현을 사용.
- 영상: image_encoder의 196 × 256차원 패치를 산술평균한 뒤 L2 단위정규화. 텍스트: Bio_ClinicalBERT CLS 768차원 → 학습된 disease_embedding_layer 256차원 → L2 단위정규화.
- NIH 공식 test 25,596장, 기존 CARZero의 300문장 은행과 실제 라벨별 동일 긍정·부정 문장 선택.
- 원본 점수: 영상 단위벡터와 문장 단위벡터의 내적. 긍정 점수 > 부정 점수의 비율을 질환별 양성 영상에서 계산.
- 분해 기준: test 이미지 평균·300문장 평균 및 각각 입력 노이즈 평균. 영상 균등 그레이스케일 1,000개, 문장 무작위 토큰 300개, seed 0.
- 평균·노이즈·잔차의 추가 가중치 (1,1,1), 내적 9항 가중치 모두 1. 잔차 코사인은 양쪽 잔차를 각각 다시 단위정규화.
- 이번 점수는 투영·패치 평균으로 정의한 cross-attention 이전 코사인 진단이다. 원문 분류 확률은 별도 계산 경로다.

### 표 1. 인코더별 추정량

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

### 표 2. 두 인코더 사이 방향 관계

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

### 그림 1. 2×2 히스토그램

![그림 1](NIH_MedKLIP_OnlyEnc/figure1.png)

### 그림 2. 1×2 산점도

![그림 2](NIH_MedKLIP_OnlyEnc/figure2.png)

### 그림 3. 두 평면과 단위초구 위 호

![그림 3](NIH_MedKLIP_OnlyEnc/figure3.png)

각 인코더의 평균–노이즈 각도를 보존하고, 네 방향의 인코더 간 내적 오차를 최소화하여 3차원에 배치했다. 표 2는 원래 임베딩 차원의 측정값이며 그림 3은 시각화를 위한 근사이다.

인코더 간 코사인 근사의 RMSE: 0.0827.

### 분포의 의미

이미지의 노이즈에서 멀어짐과 잔차크기 상관은 0.2327, 텍스트는 -0.3474이다.

같은 산점도 위치의 출력도 서로 다른 잔차 방향을 가질 수 있다. 잔차크기는 평균·노이즈 평면으로 설명한 뒤 남는 성분의 양을 나타낸다.

$$\operatorname{tr}(\hat\Sigma)=\frac1N\sum\|\vec v\|^2-\left\|\frac1N\sum\vec v\right\|^2.$$

잔차크기의 표준편차는 이미지 0.1206, 텍스트 0.0722이며, 잔차 전체의 분산은 각각 0.2802, 0.0745이다. 전자는 길이의 변동을, 후자는 잔차 벡터 전체의 퍼짐을 나타낸다.

### 재현

`python D:\Oblique\code\analysis\NIH_MedKLIP_OnlyEnc\decomposition.py`

같은 데이터의 평균·입력 노이즈 방향으로 3항을 분해하고 표 2개와 그림 3개를 생성한다. 입력 노이즈 캐시는 cache/ 아래에 저장한다.

### 질환별 결과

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
<!-- end experiment -->

<a id="NIH_MedKLIP_OnlyEnc-encoder_comparison"></a>

<!-- experiment NIH_MedKLIP_OnlyEnc/encoder_comparison -->
## Cross-attention 이전 코사인 질환별 비교

NIH 공식 test 25,596장. 세 모델에 같은 영상·실제 라벨 항목·동일한 긍정/부정 문장 선택을 적용했다. 표의 순위는 No Finding을 포함한 15항목 기준.

CheXzero 512차원, CARZero 768차원은 기존 전역 임베딩을 사용했다. MedKLIP 256차원은 공식 image_encoder의 투영된 196패치 평균과 disease_embedding_layer의 투영된 텍스트를 사용했다. 각 벡터를 L2 단위정규화한 뒤 코사인을 계산했다.

선택률: $P(i^Tt^+>i^Tt^-\mid y_d=1)$. 집단 차이: $E[i^T\hat w_d\mid y_d=1]-E[i^T\hat w_d\mid y_d=0]$; $\hat w_d$는 긍정 10문장 평균 − 부정 10문장 평균의 단위 방향.

| 질환 | CheXzero 있음 선택률 (순위) | CARZero attention 이전 (순위) | MedKLIP attention 이전 (순위) |
|---|---:|---:|---:|
| Atelectasis | 61.18% (11) | 49.28% (3) | 21.44% (12) |
| Cardiomegaly | 69.50% (7) | 31.99% (11) | 23.20% (11) |
| Effusion | 83.43% (3) | 36.69% (9) | 25.08% (5) |
| Infiltration | 73.51% (6) | 45.27% (4) | 24.35% (7) |
| Mass | 76.66% (5) | 34.50% (10) | 23.28% (10) |
| Nodule | 66.05% (10) | 41.22% (6) | 21.07% (13) |
| Pneumonia | 79.46% (4) | 38.56% (7) | 25.77% (2) |
| Pneumothorax | 68.41% (8) | 44.92% (5) | 24.09% (9) |
| Consolidation | 87.38% (1) | 37.96% (8) | 25.51% (3) |
| Edema | 84.86% (2) | 27.68% (14) | 24.11% (8) |
| Emphysema | 49.50% (14) | 23.15% (15) | 19.03% (14) |
| Fibrosis | 51.72% (12) | 31.49% (12) | 24.83% (6) |
| Pleural Thickening | 67.63% (9) | 28.35% (13) | 25.11% (4) |
| Hernia | 50.00% (13) | 54.65% (2) | 15.12% (15) |
| No Finding | 46.80% (15) | 58.70% (1) | 72.04% (1) |

CARZero의 기존 폐부종 78.38%, 심비대 69.78%는 attention 이후 T2I·I2T 내적이다. 위 표의 CARZero 열은 attention 이전 영상·텍스트 코사인으로, 추출 위치를 맞춰 별도로 계산했다. MedKLIP 원문의 점수 경로는 decoder 이후 선형 분류기이며, 위 표는 요청한 attention 이전 코사인 진단이다.
<!-- end experiment -->

<a id="NIH_VIT-L_14_224-comparison-decomposition"></a>

<!-- experiment NIH_VIT-L_14_224/comparison/decomposition -->
## NIH와 자연영상: 동일 CLIP 비교

OpenAI CLIP ViT-L/14, 224px, 동일 체크포인트·전처리·정규화. NIH 공식 test 25,596장, CIFAR-10 test 10,000장, COCO val2017 5,000장을 사용했다. NIH 회색조 영상을 RGB 세 채널로 변환한 뒤 동일 전처리를 적용했다. 이미지 노이즈 기준은 같은 모델의 균등 픽셀 노이즈 1,000개를 공유한다.

| dataset | N | mean_concentration | noise_concentration | mean_noise_angle | mean_noise_cos | alpha_std | beta_std | residual_mean | residual_std | residual_variance | own_angle_std | coco_plane_angle_mean | coco_plane_residual_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CIFAR-10 | 10000 | 0.8712 | 0.9948 | 49.1829 | 0.5694 | 0.0551 | 0.0452 | 0.4823 | 0.0732 | 0.2379 | 2.3130 | 41.1326 | 0.6516 |
| COCO | 5000 | 0.7035 | 0.9948 | 54.4152 | 0.4093 | 0.0645 | 0.0538 | 0.7033 | 0.0632 | 0.4986 | 3.6892 | 54.5468 | 0.7033 |
| NIH | 25596 | 0.9576 | 0.9948 | 61.5350 | 0.4564 | 0.0240 | 0.0418 | 0.2803 | 0.0528 | 0.0814 | 2.2140 | 47.0880 | 0.7407 |

### 데이터 평균 방향 사이 각도

| pair | mean_direction_angle |
| --- | --- |
| CIFAR-10 / COCO | 32.3913 |
| CIFAR-10 / NIH | 49.7546 |
| COCO / NIH | 46.0868 |

### 그림 1: 분포

![분포](NIH_VIT-L_14_224/comparison/figure1.png)

### 그림 2: 각 데이터의 평면

![개별 평면](NIH_VIT-L_14_224/comparison/figure2.png)

### 그림 3: 공통 COCO 평면

![공통 평면](NIH_VIT-L_14_224/comparison/figure3.png)

점선은 그림 2에서 각 데이터의 평균 방향, 그림 3에서 COCO 평균 방향이다. 공통 평면의 잔차는 데이터 자체의 퍼짐과 COCO 평면에서 벗어난 평균 방향을 함께 반영한다. 이 비교는 NIH 흉부 X-ray와 두 자연영상 데이터셋 사이의 관측이며, 의료영상 전체로 일반화할 때는 다른 영상 종류의 확인이 필요하다.
<!-- end experiment -->

<a id="NIH_VIT-L_14_224-comparison-plane_residual"></a>

<!-- experiment NIH_VIT-L_14_224/comparison/plane_residual -->
## 평균–노이즈 평면과 잔차를 함께 고려한 인코더 분석

outline §3.3–3.6, §5.3, §5.5를 기준으로 기존 7조건 캐시를 다시 집계했다. 노이즈→평균 평면 좌표는 관측 정보·모호함과 연결하고, 잔차 방향은 개별 내용과 학습 근거를 읽는 기준이다. 이번 계산은 기하와 정답–오답 점수 기여를 측정한다.

### 자료와 계산

CIFAR-10·100은 각각 테스트 10,000장, COCO는 val2017 5,000장·25,014캡션, A-OKVQA는 validation 1,145질문·질문당 보기 4개, NIH는 공식 테스트 25,596장이다. A-OKVQA에는 동일 이미지의 여러 질문이 포함된다. NIH는 기하 통계를 집계했다.

노이즈 기준은 기존 7조건 산출물의 RGB 균등분포 입력 1,000개다. outline §4.1의 X-ray 흑백 Gaussian 기준과 구분하여 이 조건을 명시한다. 각 평가 집합 전체에서 계산한 평균·노이즈 평면을 사용한 기술 통계다.

h=(1+α−β)/2이며 노이즈 방향점은 0, 평균 방향점은 1이다. 같은 조건에서 h와 u·m의 순서는 같다. 평면의 평균 제곱 크기와 잔차의 평균 제곱 크기의 합은 1이다. 평균·노이즈 성분의 비직교 교차항까지 포함한다.

점수 분해는 outline §3.5의 공통 평면 조건을 적용했다. 이미지와 후보 텍스트에 해당 조건의 **이미지 평균–노이즈 평면 Q**를 동일하게 적용한다. 이때 텍스트 잔차는 앞선 텍스트 자기 평면 잔차와 기준이 다르다.

Δs = uᵀ(t정답−t오답) = (Qu)ᵀQ(t정답−t오답) + vᵀP(t정답−t오답).

COCO는 해당 영상의 캡션 중 최고 점수와 다른 영상의 캡션 중 최고 점수를 비교한다. CIFAR·A-OKVQA는 실제 정답과 최고 점수 오답을 비교한다. 정확도는 전체 후보 argmax이며 동점은 첫 후보를 선택한다. 단위 정규화 후 분해 재구성 오차가 1e-10 미만임을 확인했고 원본 정확도는 기존 결과와 소수점 네 자리에서 일치했다.

잔차 방향 정렬 차이는 q영상ᵀq정답−q영상ᵀq오답이다. 잔차 크기를 나누어 방향을 비교한다.

### 평면과 잔차의 전체 구성

| condition | N | h_mean | h_std | plane_energy | residual_energy | accuracy_pct | plane_margin | residual_margin | residual_direction_margin |
|---|---|---|---|---|---|---|---|---|---|
| CIFAR-10 · CLIP L/14 | 10000 | 0.9356 | 0.0450 | 0.7621 | 0.2379 | 95.2000 | -0.0042 | 0.0427 | 0.0917 |
| CIFAR-100 · CLIP B/16 | 10000 | 0.9446 | 0.0606 | 0.7943 | 0.2057 | 68.4000 | -0.0028 | 0.0149 | 0.0331 |
| COCO · CLIP L/14 | 5000 | 0.8517 | 0.0445 | 0.5014 | 0.4986 | 56.1000 | -0.0053 | 0.0144 | 0.0200 |
| COCO · SigLIP B/16 | 5000 | 0.8537 | 0.0561 | 0.5050 | 0.4950 | 65.4600 | -0.0120 | 0.0263 | 0.0377 |
| A-OKVQA · CLIP B/16 | 1145 | 0.8459 | 0.0567 | 0.4857 | 0.5143 | 57.2900 | -0.0017 | 0.0073 | 0.0106 |
| A-OKVQA · SigLIP B/16 | 1145 | 0.8532 | 0.0546 | 0.5033 | 0.4967 | 58.9500 | -0.0026 | 0.0093 | 0.0134 |
| NIH · CLIP L/14 | 25596 | 0.9788 | 0.0303 | 0.9186 | 0.0814 | — | — | — | — |

### 평면 좌표 5분위별 정확도 (%)

각 조건 안에서 u·m 순서로 같은 수의 표본을 나눴다. Q1이 노이즈 쪽, Q5가 평균 쪽이다.

| condition | m_Q1 | m_Q2 | m_Q3 | m_Q4 | m_Q5 |
|---|---|---|---|---|---|
| A-OKVQA · CLIP B/16 | 59.3900 | 55.9000 | 59.8300 | 55.9000 | 55.4600 |
| A-OKVQA · SigLIP B/16 | 65.0700 | 57.6400 | 55.0200 | 59.8300 | 57.2100 |
| CIFAR-10 · CLIP L/14 | 93.4500 | 93.8500 | 95.4000 | 96.2000 | 97.1000 |
| CIFAR-100 · CLIP B/16 | 66.2500 | 66.2000 | 68.7500 | 70.0000 | 70.8000 |
| COCO · CLIP L/14 | 66.1000 | 60.1000 | 55.1000 | 52.2000 | 47.0000 |
| COCO · SigLIP B/16 | 68.0000 | 64.9000 | 64.7000 | 63.3000 | 66.4000 |

CIFAR와 COCO CLIP에서 평면 좌표와 정확도의 변화 방향이 반대이며, COCO SigLIP과 A-OKVQA는 비단조 변화가 나타난다. 평면 좌표는 관측 정보의 위치를 읽는 기준으로 두고, 해당 조건에서 잔차 방향의 의미 정렬을 함께 해석한다.

6조건 × 5구간의 30구간 모두 정답 집단의 잔차 방향 정렬 차이가 오답 집단보다 높았다. 차이 범위는 0.0370–0.1239다. 정오답은 원래 점수로 나눈 집단이므로 이 관계에는 점수 분해 자체의 구조가 포함된다. 구간화한 비교이며 관측 내용까지 일치시킨 인과 비교는 후속 검증 범위다. CSV에 구간별 표본 수·평면 좌표·정오답 집계를 함께 기록했다.

### 현재 결과로 읽는 좋은 인코더의 특성

COCO의 평면 성분 제곱 크기는 CLIP 0.5014, SigLIP 0.5050으로 비슷하다. 잔차 정답–오답 점수 기여는 0.0144 대 0.0263, 잔차 방향 정렬 차이는 0.0200 대 0.0377이다. 평면 점수 기여는 −0.0053 대 −0.0120으로 SigLIP에서 오답 쪽 기여가 더 크다. 둘을 합친 점수 차이는 0.0091 대 0.0142이며 정확도는 56.1000% 대 65.4600%다. 비슷한 평면·잔차 크기 배분에서도 잔차의 의미 정렬이 달라진다는 관측이다.

NIH CLIP은 h 평균 0.9788·표준편차 0.0303, 평면 성분 제곱 크기 0.9186, 잔차 제곱 크기 0.0814다. 평균 방향점 근처의 좁은 영역에 모이고 평면에 큰 크기를 배분한다. 작은 잔차에 질환 정보가 얼마나 보존되는지가 다음 판단 대상이다.

outline에 따른 좋은 인코더의 목표는 관측 정보 변화가 평면 좌표에 일관되게 반영되고, 비슷한 관측 조건에서도 잔차 방향에 해당 영상의 의미가 보존되며, 그 방향 주변 학습 자료가 판단을 뒷받침하는 것이다. 이번 계산은 잔차의 점수·방향 정렬을 직접 측정했다. Aleatoric에 연결하는 손상·모호함 검증과 epistemic에 연결하는 학습 근거 증가 실험은 outline의 해당 검증으로 구분한다.

![평면 좌표와 잔차](NIH_VIT-L_14_224/comparison/plane_residual.png)

계산 코드: plane_residual.py. 전체 집계: plane_residual.csv. 표시 실수는 소수점 네 자리.
<!-- end experiment -->

<a id="NIH_VIT-L_14_224-decomposition"></a>

<!-- experiment NIH_VIT-L_14_224/decomposition -->
## NIH test - ViT-L-14 224px 분해 결과

### 모델과 자료

- 모델: ViT-L-14, OpenAI CLIP, 224px, 출력 768차원.
- 표본: NIH test, 이미지 출력 25,596개, 텍스트 출력 300개. 각 출력을 단위 정규화한다.
- 이미지 노이즈: 224×224 1ch grayscale 균등분포 [0,1) 1,000개, SeedSequence([0,1101]). 모델의 이미지 정규화를 적용한다.
- 텍스트 노이즈: 본문 token 수를 각각 맞춘 random token 300개, seed 0. 특수 token 위치와 padding을 유지하고 특수 ID를 제외한 어휘에서 추출한다. 평균 본문 길이 8.0633.
- CIFAR는 클래스 프롬프트 각각 한 개, A-OKVQA는 질문–보기 4개씩, COCO는 전체 캡션을 사용한다. NIH는 기존 NIH 분해와 동일한 15항목 × 긍정·부정 × 10템플릿의 300문장을 사용한다. A-OKVQA 이미지 출력은 질문별 표본이므로 같은 영상이 반복될 수 있다.
- 각 모달리티의 전체 표본으로 평균 방향을, 같은 인코더의 입력 노이즈 출력으로 노이즈 방향을 구한다. 기존 COCO와 같은 비직교 3항 분해를 적용한다.
- 소수점 네 자리, 표준편차는 전체 표본 수 기준. 그림은 전체 표본을 표시한다.
- 데이터 캐시: `cache\clip\nih_test_vitl14_224/embeddings.npz`. 이미지 노이즈: `cache\clip\decomposition_noise_vit-l-14_gray\image_noise.npy`. 텍스트 노이즈: `cache\clip\nih_test_vitl14_224\random_token_noise.npy`.
- 체크포인트 SHA-256: `b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836`.

### 표 1. 인코더별 추정량

| 추정모수(의미) | 추정량 | 이미지 | 텍스트 |
|---|---|---:|---:|
| 데이터 집중도 | $\hat R=\|\hat{\vec\mu}\|$ | 0.9576 | 0.8789 |
| 노이즈 집중도 | $\|\hat{\bar{\vec u}}\|$ | 0.9918 | 0.6597 |
| 평균–노이즈 방향 코사인 | $\hat\gamma=\hat{\vec r}^\top\hat{\vec b}$ | 0.4038 | 0.8407 |
| 평균–노이즈 방향 각도 (°) | $\hat\theta$ | 66.1816 | 32.7879 |
| 단위초구 위 호의 길이 (rad) | $\hat\theta$ | 1.1551 | 0.5723 |
| Conformity–imageness 각도 (°) | $\arccos(\hat{\vec r}^\top\hat{\vec m})$ | 56.9092 | 73.6060 |
| 평균 방향 좌표의 평균 | $\frac1N\sum\alpha$ | 0.9576 | 0.8789 |
| 평균 방향 좌표의 표준편차 | $\alpha$의 표준편차 | 0.0204 | 0.1612 |
| 노이즈 방향 좌표의 평균 | $\frac1N\sum\beta$ | 0.0000 | 0.0000 |
| 노이즈 방향 좌표의 표준편차 | $\beta$의 표준편차 | 0.0344 | 0.1714 |
| 평균 방향 정렬의 평균 | $\frac1N\sum\vec u^\top\hat{\vec r}$ | 0.9576 | 0.8789 |
| 노이즈 방향 코사인의 평균 | $\frac1N\sum\vec u^\top\hat{\vec b}$ | 0.3867 | 0.7389 |
| Conformity 평균 | $\frac1N\sum C$ | 0.9170 | 0.7725 |
| Imageness 평균 | $\frac1N\sum h$ | 0.9788 | 0.9395 |
| Imageness 표준편차 | $h$의 표준편차 | 0.0240 | 0.1658 |
| 개별 잔차크기의 평균 | $\hat L(\vec v)$ | 0.2810 | 0.4642 |
| 개별 잔차크기의 표준편차 | $\|\vec v\|$의 표준편차 | 0.0529 | 0.0502 |
| 평균 잔차의 크기 | $\hat R(\vec v)$ | 0.0000 | 0.0000 |
| 잔차 크기로 가중한 방향 집중도 | $\hat\kappa$ | 0.0000 | 0.0000 |
| 잔차 크기로 가중한 방향 분산 | $\hat V$ | 1.0000 | 1.0000 |
| 잔차 전체의 분산 | $\operatorname{tr}(\hat\Sigma)$ | 0.0817 | 0.2180 |
| 노이즈에서 멀어짐 평균 (°) | $s$의 평균 | 66.1888 | 32.6973 |
| 노이즈에서 멀어짐 표준편차 (°) | $s$의 표준편차 | 1.8951 | 6.1451 |
| 노이즈에서 멀어짐과 잔차크기 상관 | Pearson 상관계수 | 0.2105 | -0.4333 |

전체 평균 방향을 추정한 표본과 잔차 집계 표본이 같으므로 평균 잔차는 수치 오차 수준에서 0이다. 따라서 가중 방향 집중도는 0, 가중 방향 분산은 1이다.

### 표 2. 두 인코더 사이 방향 관계

| 추정모수(의미) | 추정량 | 이미지 | 텍스트 | 각도 (°) |
|---|---|---|---|---:|
| 평균–평균 | $\arccos(\hat{\vec r}_I^\top\hat{\vec r}_T)$ | $\hat{\vec r}_I$ | $\hat{\vec r}_T$ | 73.3241 |
| 평균–노이즈 | $\arccos(\hat{\vec r}_I^\top\hat{\vec b}_T)$ | $\hat{\vec r}_I$ | $\hat{\vec b}_T$ | 79.8586 |
| 평균–Imageness | $\arccos(\hat{\vec r}_I^\top\hat{\vec m}_T)$ | $\hat{\vec r}_I$ | $\hat{\vec m}_T$ | 78.6719 |
| 노이즈–평균 | $\arccos(\hat{\vec b}_I^\top\hat{\vec r}_T)$ | $\hat{\vec b}_I$ | $\hat{\vec r}_T$ | 80.2014 |
| 노이즈–노이즈 | $\arccos(\hat{\vec b}_I^\top\hat{\vec b}_T)$ | $\hat{\vec b}_I$ | $\hat{\vec b}_T$ | 78.5939 |
| 노이즈–Imageness | $\arccos(\hat{\vec b}_I^\top\hat{\vec m}_T)$ | $\hat{\vec b}_I$ | $\hat{\vec m}_T$ | 92.8001 |
| Imageness–평균 | $\arccos(\hat{\vec m}_I^\top\hat{\vec r}_T)$ | $\hat{\vec m}_I$ | $\hat{\vec r}_T$ | 83.8611 |
| Imageness–노이즈 | $\arccos(\hat{\vec m}_I^\top\hat{\vec b}_T)$ | $\hat{\vec m}_I$ | $\hat{\vec b}_T$ | 91.1379 |
| Imageness–Imageness | $\arccos(\hat{\vec m}_I^\top\hat{\vec m}_T)$ | $\hat{\vec m}_I$ | $\hat{\vec m}_T$ | 77.0190 |

두 평면의 비교에는 다음 행렬식 기반 코사인 정의를 사용한다.

$$\frac{|(\hat{\vec r}_I^\top\hat{\vec r}_T)(\hat{\vec b}_I^\top\hat{\vec b}_T)-(\hat{\vec r}_I^\top\hat{\vec b}_T)(\hat{\vec b}_I^\top\hat{\vec r}_T)|}{\sqrt{1-\hat\gamma_I^2}\sqrt{1-\hat\gamma_T^2}}.$$

값은 **0.0541**, 이 정의에 대응하는 각도는 **86.9009°**이다.

### 그림 1. 2×2 히스토그램

![그림 1](NIH_VIT-L_14_224/figure1.png)

### 그림 2. 1×2 산점도

![그림 2](NIH_VIT-L_14_224/figure2.png)

### 그림 3. 두 평면과 단위초구 위 호

![그림 3](NIH_VIT-L_14_224/figure3.png)

각 인코더의 평균–노이즈 각도를 보존하고, 네 방향의 인코더 간 내적 오차를 최소화하여 3차원에 배치했다. 표 2는 원래 임베딩 차원의 측정값이며 그림 3은 시각화를 위한 근사이다.

인코더 간 코사인 근사의 RMSE: 0.1180.

### 분포의 의미

이미지의 노이즈에서 멀어짐과 잔차크기 상관은 0.2105, 텍스트는 -0.4333이다.

같은 산점도 위치의 출력도 서로 다른 잔차 방향을 가질 수 있다. 잔차크기는 평균·노이즈 평면으로 설명한 뒤 남는 성분의 양을 나타낸다.

$$\operatorname{tr}(\hat\Sigma)=\frac1N\sum\|\vec v\|^2-\left\|\frac1N\sum\vec v\right\|^2.$$

잔차크기의 표준편차는 이미지 0.0529, 텍스트 0.0502이며, 잔차 전체의 분산은 각각 0.0817, 0.2180이다. 전자는 길이의 변동을, 후자는 잔차 벡터 전체의 퍼짐을 나타낸다.

### 재현

`python D:\Oblique\code\analysis\NIH_VIT-L_14_224\decomposition.py`

같은 데이터의 평균·입력 노이즈 방향으로 3항을 분해하고 표 2개와 그림 3개를 생성한다. 입력 노이즈 캐시는 cache/ 아래에 저장한다.
<!-- end experiment -->
