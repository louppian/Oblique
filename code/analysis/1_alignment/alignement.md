# NIH·COCO 추정량과 노이즈–잔차 관계

각 인코더의 전체 참조 표본으로 평균 방향과 노이즈 방향을 추정한다. 아래 표는 같은 참조 표본의 기술 통계다.

- NIH: CARZero, 이미지 `cache/carzero/nih/all_image.npz`, 텍스트 `text.npz`, 노이즈 `noise.npz`. 이미지 노이즈는 grayscale Gaussian, 텍스트 노이즈는 기존 문자·단어 기준이다.
- COCO: CLIP, 이미지 `cache/clip/coco/image.npz`, 텍스트 `text.npz`. 이미지 노이즈는 `noise.npz`의 RGB 균등분포, 텍스트 노이즈는 `random_token_noise.npz`의 캡션 길이에 맞춘 Random token이다.
- COCO는 저장된 분석 그림과 같은 이미지 5,000개·캡션 25,014개 기준이다. outline의 기존 텍스트 노이즈 1,000개 표와는 노이즈 참조가 다르다.

$$\hat{\vec\mu}=\frac1N\sum\vec u,\quad\hat R=\|\hat{\vec\mu}\|,\quad\hat{\vec r}=\hat{\vec\mu}/\hat R,\quad\hat{\vec b}=\hat{\bar{\vec u}}/\|\hat{\bar{\vec u}}\|.$$

$$\hat\gamma=\cos\hat\theta=\hat{\vec r}^{\top}\hat{\vec b},\qquad\hat\phi=\arccos\sqrt{(1-\hat\gamma)/2}.$$

## 추정량

| 측정량 | NIH 이미지 | NIH 텍스트 | COCO 이미지 | COCO 텍스트 |
|---|---:|---:|---:|---:|
| 데이터 표본 수 $N$ | 112120 | 300 | 5000 | 25014 |
| 노이즈 표본 수 $K$ | 1000 | 1000 | 1000 | 25014 |
| 데이터 집중도 $\hat R$ | 0.730 | 0.628 | 0.684 | 0.716 |
| 노이즈 집중도 $\Vert \hat{\bar{\vec u}}\Vert $ | 0.999 | 0.865 | 0.994 | 0.841 |
| 평균–노이즈 각도 $\hat\theta$ (°) | 81.968 | 59.636 | 52.321 | 32.796 |
| 평균–노이즈 코사인 $\hat\gamma$ | 0.140 | 0.505 | 0.611 | 0.841 |
| 두 축의 각도 $\hat\phi$ (°) | 49.016 | 60.182 | 63.839 | 73.602 |

## 평균 위치

| 측정량 | NIH 이미지 | NIH 텍스트 | COCO 이미지 | COCO 텍스트 |
|---|---:|---:|---:|---:|
| $\frac1N\sum\vec u^\top\hat{\vec b}=\hat R\hat\gamma$ | 0.102 | 0.317 | 0.418 | 0.602 |

## 집중도와 잔차 크기

| 측정량 | NIH 이미지 | NIH 텍스트 | COCO 이미지 | COCO 텍스트 |
|---|---:|---:|---:|---:|
| $1-\hat R^2$ | 0.467 | 0.606 | 0.532 | 0.487 |
| $\frac1N\sum\Vert \vec v\Vert ^2$ | 0.450 | 0.584 | 0.525 | 0.469 |
| $\hat L(\vec v)$ | 0.661 | 0.761 | 0.722 | 0.679 |

## 관측된 상관

| 측정량 | NIH 이미지 | NIH 텍스트 | COCO 이미지 | COCO 텍스트 |
|---|---:|---:|---:|---:|
| $\beta$와 $c$ | -0.445 | 0.163 | 0.193 | 0.649 |
| $\vec u^\top\hat{\vec b}$와 $\Vert \vec v\Vert $ | 0.179 | -0.609 | -0.754 | -0.930 |

## 수식의 연결

$$\vec u=\alpha\hat{\vec r}+\beta\hat{\vec b}+\vec v,\qquad c=\alpha+\hat\gamma\beta.$$

$$\vec u^\top\hat{\vec b}=\hat\gamma c+(1-\hat\gamma^2)\beta,\qquad\|\vec v\|^2=1-c^2-(1-\hat\gamma^2)\beta^2.$$

$$\frac1N\sum\|\vec v\|^2=1-\hat R^2-\frac1N\sum[(c-\hat R)^2+(1-\hat\gamma^2)\beta^2].$$

집중도는 평균 밖에 남는 변동의 크기를, 평균–노이즈 각도는 두 방향의 정렬이 섞이는 정도를 설명한다. 실제 상관의 부호는 이 기준에 대한 표본 배치와 함께 해석한다.
NIH 이미지는 β와 c의 음의 상관, 나머지 세 조건은 양의 상관을 보인다. 노이즈 방향 코사인과 잔차 크기의 상관은 NIH 이미지에서 양수, 나머지 세 조건에서 음수다. 이 표는 입력 노이즈 강도를 단계적으로 바꾼 결과와 구분되는 고정 표본의 기하 통계다.

## 실행

`C:/Users/USER/anaconda3/envs/torch_env/python.exe code/analysis/1_alignment/alignment.py`
