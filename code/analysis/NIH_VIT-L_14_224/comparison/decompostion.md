# NIH와 자연영상: 동일 CLIP 비교

OpenAI CLIP ViT-L/14, 224px, 동일 체크포인트·전처리·정규화. NIH 공식 test 25,596장, CIFAR-10 test 10,000장, COCO val2017 5,000장을 사용했다. NIH 회색조 영상을 RGB 세 채널로 변환한 뒤 동일 전처리를 적용했다. 이미지 노이즈 기준은 같은 모델의 균등 픽셀 노이즈 1,000개를 공유한다.

| dataset | N | mean_concentration | noise_concentration | mean_noise_angle | mean_noise_cos | alpha_std | beta_std | residual_mean | residual_std | residual_variance | own_angle_std | coco_plane_angle_mean | coco_plane_residual_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CIFAR-10 | 10000 | 0.8712 | 0.9948 | 49.1829 | 0.5694 | 0.0551 | 0.0452 | 0.4823 | 0.0732 | 0.2379 | 2.3130 | 41.1326 | 0.6516 |
| COCO | 5000 | 0.7035 | 0.9948 | 54.4152 | 0.4093 | 0.0645 | 0.0538 | 0.7033 | 0.0632 | 0.4986 | 3.6892 | 54.5468 | 0.7033 |
| NIH | 25596 | 0.9576 | 0.9948 | 61.5350 | 0.4564 | 0.0240 | 0.0418 | 0.2803 | 0.0528 | 0.0814 | 2.2140 | 47.0880 | 0.7407 |

## 데이터 평균 방향 사이 각도

| pair | mean_direction_angle |
| --- | --- |
| CIFAR-10 / COCO | 32.3913 |
| CIFAR-10 / NIH | 49.7546 |
| COCO / NIH | 46.0868 |

## 그림 1: 분포

![분포](figure1.png)

## 그림 2: 각 데이터의 평면

![개별 평면](figure2.png)

## 그림 3: 공통 COCO 평면

![공통 평면](figure3.png)

점선은 그림 2에서 각 데이터의 평균 방향, 그림 3에서 COCO 평균 방향이다. 공통 평면의 잔차는 데이터 자체의 퍼짐과 COCO 평면에서 벗어난 평균 방향을 함께 반영한다. 이 비교는 NIH 흉부 X-ray와 두 자연영상 데이터셋 사이의 관측이며, 의료영상 전체로 일반화할 때는 다른 영상 종류의 확인이 필요하다.
