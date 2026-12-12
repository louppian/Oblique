# 기존 임베딩 분석과 MedKLIP 코드 대조

## 적용 기준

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
| 주 출력 | decomposition.py, decompostion.md, figure1~3.png | 같은 파일명 |

MedKLIP은 원래 decoder의 self-attention과 FFN을 그대로 거친다. CARZero와 모델 내부 계산은 각각의 공식 구조를 유지하며, 추출하는 마지막 cross-attention 출력의 위치와 분석 정의를 맞춘다. MedKLIP decoder는 원래 T2I 방향으로만 호출한다.

## 이전 작업에서 바로잡은 내용

앞선 evaluate.py는 25,596장 × 14개 공식 질환 설명에 대한 최종 decoder 출력과 분류기 logit을 사용했다. 현재 요청의 긍정·부정 문장별 attention 임베딩 실험과 입력·추출 위치·정규화·노이즈·지표가 달랐다. 해당 코드와 결과는 `D:/Oblique/tmp/medklip_logit_superseded_20261204/`로 이동했고, 캐시는 `D:/Oblique/cache/medklip/nih_test_logit_superseded/`로 옮겼다. 앞선 선택률·logit 기여는 이번 임베딩 비교 결과에서 제외한다.

## 기존 CARZero 문서와 캐시의 차이

NIH_CrossAttn/decompostion.md와 decomposition.py의 보고서 문자열에는 Gaussian 설명이 남아 있다. 현재 추출 코드의 data.noise.uniform 호출, noise.noise.json 및 complete.json은 uniform_gray를 명시한다. 이번 추출은 현재 캐시 메타데이터를 기준으로 맞췄다. 원본 CARZero 분석 파일과 기존 가중치 학습 결과는 보존했다.

## 검증

- 원본과 복사된 pairs.npz의 모든 배열과 SHA256 대조.
- 배치 처리와 단일 영상–문장 decoder 호출의 attention 출력 대조.
- classifier 호출 차단; 지표 계산 경로에서 classifier logit·classifier bias 사용 제외.
- 단위벡터 3항 노름 항등식 및 잔차의 r·b 직교성 검사.
- 전체 추출·유한값·단위 노름 검사 후 complete.json 기록. 3항분해 검증은 분석 단계에서 실행.
- 최종 메타데이터와 그림은 실제 완료된 T2I 캐시에서 생성.

## 완료 검증 결과

- 전체 112,120장, 영상–라벨 141,537개, T2I 283,074개, 노이즈 2,000쌍 추출 완료.
- 원본·복사 pairs.npz SHA256 일치: `6daa323819de02985a108ce00fc865658a80314ec3e26a24b66e844cce341469`.
- 단일 쌍·배치 출력 최대 차이: 1.49e-8. 전체 단위 노름 최대 오차: 1.79e-7.
- 잔차 직교성 최대 오차: 1.30e-15. 3항 노름 항등식 검사 통과.
- figure1~3.png 생성 후 축·범례·T2I 한 방향 표시 확인.
