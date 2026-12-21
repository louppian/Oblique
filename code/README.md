# MICCAI2027

[논문 개요 모음](../outlines/) · [V4.3 개요](../outlines/outline_v4.3.md)

## 현재 실험

[main/](main/)에는 네 폴더가 있다.

| 폴더 | 내용 |
|---|---|
| [experiments/](main/experiments/) | 본 실험 코드와 그림·표 생성 코드 |
| [outputs/](main/outputs/) | 본 분석의 CSV와 설정. Train 추정값은 `cache/train_estimation/<모델>/`에 저장한다. |
| [figures/](main/figures/) | [make_figures.py](main/experiments/make_figures.py)가 만든 그림 |
| [tables/](main/tables/) | [makes_tables.py](main/experiments/makes_tables.py)가 만든 표 |

### 실행 순서

Oblique 최상위에서 실행한다. 원본과 캐시가 준비된 단계는 건너뛸 수 있다.

| 순서 | 코드 | 역할 |
|---|---|---|
| 1 | [1_mimic_to_parquet.py](utils/1_mimic_to_parquet.py) | 원본 JPG와 `metadata.zip`, `reports.zip`, `SHA256SUMS.txt`에서 누락된 p10–p19 JXL Parquet 생성 |
| 2 | [2_data_validation.py](utils/2_data_validation.py) | MIMIC AP·PA Train/Test의 복원 JPG와 NIH Test PNG를 원본 SHA-256 기준값과 대조 |
| 3 | [3_preprocess.py](utils/3_preprocess.py) | 4번이 불러오는 공통 이미지 전처리 |
| 4 | [4_embedding_cache.py](utils/4_embedding_cache.py) | 모델별 원본 이미지, 독립 노이즈, 손상 이미지와 두 Test의 텍스트 임베딩 생성 |
| 5 | [5_train_estimation.py](utils/5_train_estimation.py) | MIMIC Train 이미지 임베딩으로 평균과 공분산, 손상별 궤적 추정 |

MIMIC Train 임베딩이 준비된 서버에서는 5번만 실행한다.

```sh
python code/utils/5_train_estimation.py
```

모델별로 `cache/train_estimation/<모델>/geometry.npz`와 `trajectories.npz`를 로컬의 같은 경로로 복사한다. 5번은 두 파일이 모두 있는 모델을 건너뛴다.

로컬 분석은 5.1에서 Train 추정 파일을, 5.2에서 독립 노이즈를 읽는다. 5.3.1에서 프롬프트를 적용해 사전 점수를 고정한다. 5.3.2와 5.5는 MIMIC Test·NIH Test에서 한 번 계산한 영상별 마진을 공유한다. 5.4에서는 손상별 순위 변화와 공통·고유 소견 전이를 비교한다. 데이터셋 통계는 MIMIC `metadata.zip`과 NIH `test_list.txt`, `Data_Entry_2017.csv`에서 집계한다. 실행 결과는 `main/outputs/`에 저장한다.

```sh
python code/main/experiments/analysis.py
```

분석 후 필요한 명령을 실행한다. 두 스크립트는 `outputs/`에 저장된 데이터와 설정만 읽어 각각 `figures/`와 `tables/`에 산출물을 저장한다.

```powershell
python code/main/experiments/make_figures.py
python code/main/experiments/makes_tables.py
```

## 이전 실험

| 구분 | 코드와 문서 | 결과 |
|---|---|---|
| V3 | [개요](../outlines/outline_v3.6.md) · [코드](main_v3/code/) | [결과](main_v3/results/) · [그림](main_v3/figure/) |
| V2 NIH 실험 01–07 | [실험 안내](main_v2/README.md) · [코드](main_v2/experiments/) · [공통 설정](main_v2/Settings.md) · [NIH 도구](main_v2/tools/) | [결과 문서](main_v2/results.md) · [CSV](main_v2/outputs/) |
| V1 실험 01–10 | [실험 안내](main_v1/README.md) · [코드](main_v1/experiments/) | [산출물](main_v1/outputs/) |

## 입력과 임베딩

NIH 실험의 공통 기준은 [Settings.md](main_v2/Settings.md)에 정리했다.

- `utils/3_preprocess.py`: 원본 회색조 혼합, uint8 변환, Lanczos 리사이즈, 0–1 변환과 3채널 복제.
- [noise.py](utils/noise.py)에서 손상 경로 순서, 강도, 기준 입력과 노이즈를 정의한다.
- [4_embedding_cache.py](utils/4_embedding_cache.py)에서 임베딩을 생성하고 읽는다. 완성된 파일은 건너뛰고 미완성 파일은 이어서 생성한다.
- [geometry.py](utils/geometry.py)에서 벡터 정규화, 각도, RMS와 평면 투영을 계산한다.
- [common.py](main/experiments/common.py)는 실험 CSV를, 5번은 Train 추정 NPZ를 저장한다.
- [dataset.py](dataloader/dataset.py)에서 공통 모델 순서, 소견 목록과 프롬프트를 정의한다. [데이터별 경로와 호출](dataloader/README.md)을 참고한다.
- `models/`: CheXzero·BioViL·CLIP·SigLIP·CARZero·BI_MCQ·Bi-EDL·MedKLIP 이미지 인코더.
- [V1 실험 01–10](main_v1/experiments/) · [V2 실험 01–07](main_v2/experiments/). 캐시 생성·읽기는 `utils/4_embedding_cache.py`를 사용한다.

실험별 추정 방법과 평가 기준은 해당 실험 코드에 둔다. 기존 결과 문서와 산출물은 기록으로 보존한다. 캐시 생성은 사용자 실행 지시에 따라 수행한다.

`models/image_encoder.py`의 `load_encoder(model, device)`가 공통 입력 텐서를 받아 float32 단위 임베딩을 반환한다. 입력 크기는 `SIZES`, 출력 차원은 `DIMS`에 등록한다. 모델 이름은 대소문자를 구분하지 않는다.

| 모델 이름 | 입력 크기 | 출력 차원 | 이미지 출력 |
|---|---:|---:|---|
| CheXzero | 224 | 512 | visual projection |
| BioViL | 480 | 128 | projected_global_embedding |
| CLIP / CLIP-ViT-B-32 | 224 | 512 | OpenAI visual projection |
| CLIP-ViT-B-16 | 224 | 512 | OpenAI visual projection |
| CLIP-ViT-L-14 | 224 | 768 | OpenAI visual projection |
| CLIP-ViT-L-14-336px | 336 | 768 | OpenAI visual projection |
| CLIP-OpenCLIP-ViT-B-32 | 224 | 512 | OpenCLIP quickgelu visual projection |
| SigLIP | 224 | 768 | visual output |
| CARZero / BI_MCQ / Bi-EDL | 224 | 768 | 각 체크포인트의 attention 이전 global image output |
| MedKLIP | 224 | 256 | res_l2 패치 출력 평균 |

CARZero 계열은 각 third_party 소스의 이미지 backbone과 해당 모델의 체크포인트를 사용한다. 이미지 인코더 가중치는 strict 로딩으로 확인한다. MedKLIP은 공식 image_encoder의 res_features → res_l1 → ReLU → res_l2 계산과 기존 패치 평균을 사용한다.

모델 등록 목록과 실행 대상은 분리한다. CLIP 로더는 `clip`, OpenCLIP·SigLIP 및 CARZero 원본 모듈은 `open_clip`, BioViL 원본 패키지는 `SimpleITK` 등의 설치 의존성이 있다.

캐시 생성은 `torch_ev` 환경에서 실행한다. MIMIC은 64장 배치로 모델별 CUDA 스트림을 사용한다. NIH는 기본 32장, 해상도 감소는 64장 배치를 사용한다. 텍스트는 모델별 tokenizer와 길이 제한을 적용해 64문장씩 추론한다. 공통 생성 함수는 호출자가 지정한 경로에 임베딩을 저장한다.
