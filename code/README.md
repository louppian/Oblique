# MICCAI2027 입력과 임베딩

기준: [Settings.md](MICCAI2027/Settings.md).

- `utils/preprocess.py`: 원본 회색조 혼합, uint8 변환, Lanczos 리사이즈, 0–1 변환과 3채널 복제.
- `utils/noise.py`: 행별 seed의 uniform·clipped Gaussian 영상 노이즈와 본문 토큰 노이즈.
- `utils/embedding_cache.py`: 배치 임베딩 추출과 NPY 저장·읽기.
- `data/`: 실제 `data/`의 6개 데이터셋 폴더에 대응하는 로더. [데이터별 경로와 호출](data/README.md).
- `models/`: CheXzero·BioViL·CLIP·SigLIP·CARZero·BI_MCQ·Bi-EDL·MedKLIP 이미지 인코더.
- `MICCAI2027/code/`: 1~10 실험 코드. 캐시 생성·읽기는 `utils/embedding_cache.py`를 사용한다.

MICCAI2027의 기하 계산은 각 실험 코드에 둔다. 기존 결과 문서와 산출물은 기록으로 보존한다. 캐시 생성은 사용자 실행 지시에 따라 수행한다.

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

현재 생성된 NIH 캐시는 CheXzero·BioViL이다. 모델 등록 목록과 실행 대상은 분리한다. CLIP 로더는 `clip`, OpenCLIP·SigLIP 및 CARZero 원본 모듈은 `open_clip`, BioViL 원본 패키지는 `SimpleITK` 등의 설치 의존성이 있다.

캐시 생성은 `torch_ev` 환경에서 실행한다. 영상 읽기·전처리는 8개 스레드와 2배치 미리 읽기, GPU 추론은 32장 배치, CPU 기록은 별도 스레드로 처리한다. 텍스트는 모델별 tokenizer와 길이 제한을 적용해 64문장씩 추론한다. 공통 생성 함수는 호출자가 지정한 경로에 임베딩을 저장한다.
