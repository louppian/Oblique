# MICCAI2027

[논문 개요 모음](../outlines/) · [V4.3 개요](../outlines/outline_v4.3.md)

## 현재 실험

[main/](main/)에는 네 폴더가 있다.

| 폴더 | 내용 |
|---|---|
| [experiments/](main/experiments/) | V4.3 본 실험 코드 10개와 그림·표 생성 코드 2개 |
| [outputs/](main/outputs/) | 본 분석의 CSV와 설정. Train 추정값은 `cache/train_estimation/<모델>/`에 저장한다. |
| [figures/](main/figures/) | [make_figures.py](main/experiments/make_figures.py)가 만든 그림 |
| [tables/](main/tables/) | [makes_tables.py](main/experiments/makes_tables.py)가 만든 표 |

### 실행 순서

Oblique 최상위에서 실행한다. 원본과 캐시가 준비된 단계는 건너뛸 수 있다.

| 순서 | 코드 | 역할 |
|---|---|---|
| 1 | [1_mimic_to_parquet.py](utils/1_mimic_to_parquet.py) | 원본 JPG와 `metadata.zip`, `reports.zip`, `SHA256SUMS.txt`에서 누락된 p10–p19 JXL Parquet 생성 |
| 2 | [2_data_validation.py](utils/2_data_validation.py) | MIMIC AP·PA Train/Test의 JPG 복원 후 공식 SHA-256과 대조. NIH Test PNG는 `data/NIH/SHA256SUMS.txt`와 대조 |
| 3 | [3_preprocess.py](utils/3_preprocess.py) | 4번이 불러오는 공통 이미지 전처리 |
| 4 | [4_embedding_cache.py](utils/4_embedding_cache.py) | 모델별 이미지, 독립 노이즈, 이미지+노이즈와 텍스트 생성. `cache/<모델>/SHA256SUMS_<데이터셋>.txt`에 기록 |
| 5 | [5_cache_validation.py](utils/5_cache_validation.py) | 모델 5개와 데이터셋 3개의 파일 목록, 메타데이터, SHA-256 검증 |
| 6 | [6_train_estimation.py](utils/6_train_estimation.py) | MIMIC Train에서 추정하고 두 평가 데이터셋의 소견별 점수와 SHA-256 저장 |

각 스크립트의 기본 실행은 전체 대상에 적용된다. 서버와 로컬을 나누면 아래처럼 데이터셋을 지정한다. 두 경우 모두 모델별 독립 노이즈를 공유한다. 서버에서는 두 Test의 텍스트만 추가로 준비한다.

```sh
# 서버에서 MIMIC Train을 준비하고 추정
python -c "import sys, importlib as i; sys.path.insert(0,'code'); i.import_module('utils.4_embedding_cache').build(('mimic_train',))"
python -c "import sys, importlib as i; sys.path.insert(0,'code'); i.import_module('utils.5_cache_validation').main(('mimic_train',))"
python code/utils/6_train_estimation.py
```

모델별 `cache/train_estimation/<모델>/`에서 `SHA256SUMS.txt`와 목록에 포함된 `geometry.npz`, `trajectories.npz`, `sampling.npz`, `scores/*.npz`를 같은 상대 경로로 복사한다. `paths/`는 서버에서 중간 계산을 재개할 때 사용한다.

```sh
# 로컬에서 두 Test를 준비하고 동결한 추정값으로 분석
python -c "import sys, importlib as i; sys.path.insert(0,'code'); i.import_module('utils.4_embedding_cache').build(('mimic_test','nih_test'))"
python -c "import sys, importlib as i; sys.path.insert(0,'code'); i.import_module('utils.5_cache_validation').main(('mimic_test','nih_test'))"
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
- [4_embedding_cache.py](utils/4_embedding_cache.py)에서 임베딩을 읽고 검증한다. V4.3 본 분석은 완성된 캐시를 읽기 전용으로 사용한다.
- [geometry.py](utils/geometry.py)에서 벡터 정규화, 각도, RMS와 평면 투영을 계산한다.
- [common.py](main/experiments/common.py)는 실험 CSV를, 6번은 Train 추정 NPZ를 저장한다.
- `dataloader/`: 실제 `data/`의 6개 데이터셋 폴더에 대응하는 로더. [데이터별 경로와 호출](dataloader/README.md).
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
