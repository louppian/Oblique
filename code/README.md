# 모델·데이터셋 공통 구조

- `data/`: 데이터셋별 ID·경로·라벨·문장, 노이즈 생성, 캐시 저장.
- `models/`: 모델별 체크포인트·전처리·토큰화·인코딩. CLIP의 224 OpenCLIP과 336 OpenAI 입력 조건을 구분한다.
- `utils/build_embedding_cache.py`: 공통 모델·데이터셋 캐시 생성. `image`, `text`, `noise`에 원본·단위 임베딩과 입력 ID·설정을 저장한다.
- `utils/fixed_encoder_analysis.py`: main의 고정 인코더 분석. 모델은 models, 데이터는 data를 호출한다.
- `analysis/`: 실험별 계산·표·그림. 모델별 출력 종류(전역 임베딩·CrossAttn·MedKLIP)를 유지한다.
- `old/`: 이전 실험 및 호환 진입점.

기준 이미지 노이즈는 X-ray 1채널 U(0,1), 자연영상 3개 독립 채널 U(0,1)이다. X-ray의 3채널 복제는 모델 입력 변환이다. 별도로 요청한 Gaussian 손상 비교는 해당 실험에서 명시적으로 호출한다.

텍스트 노이즈는 원문을 해당 모델 tokenizer로 변환한 뒤 본문 토큰만 uniform으로 추출한다. 특수 토큰·padding·attention mask와 토큰 길이를 유지한다. data/token_cache.py가 공통 생성 규칙을 제공한다.

main/01–04는 집중도·평면·손상 반응·기준점 대조를 실행한다. main/05는 `u = alpha*rhat + beta*bhat + v`의 3항 분해와 긍정 문장 점수를 분석한다. 글로벌 잔차와 표본별 로컬 평면은 각각 utils/geometry.py와 utils/sample_geometry.py의 정의를 사용한다.

MICCAI2027은 별도 제출 패키지다.

## 캐시 생성 코드

공통 생성 구현은 `data/embedding_cache.py`에 있다. `collect`는 배치 추출·배열 수집, `get_arrays`는 NPZ 생성·재사용, `get_array`는 행 순서를 보존하는 NPY 추출·정규화·완료 후 교체를 담당한다. `open_array`와 `write_rows`는 CrossAttn·손상 비율별 출력처럼 재개 지점이 있는 생성기에 사용한다. 실제 NPZ 저장은 `data/cache.py`를 호출한다.

| 모델·데이터셋 | 공통 생성 코드 연결 |
|---|---|
| CLIP B/32·CARZero 전역 × NIH/COCO | models/encoders → collect, utils/build_embedding_cache → data/cache |
| CLIP B/16 × CIFAR-100/A-OKVQA/ImageNet | get_arrays, collect |
| CLIP L/14 224 × NIH/COCO/CIFAR-10/ImageNet | get_arrays, collect |
| CLIP L/14 336 × COCO | get_array |
| SigLIP B/16 × COCO/A-OKVQA/ImageNet | get_arrays, collect |
| CheXzero × NIH | get_arrays, save_array; 손상 출력은 open_array/write_rows |
| BioViL × NIH 손상 출력 | open_array, write_rows |
| CARZero CrossAttn × NIH | open_array, write_rows, data/cache |
| MedKLIP 인코더·CrossAttn × NIH | open_array, write_rows, data/cache |

모델·데이터셋별 입력과 출력 선택은 각 어댑터가 맡는다. 캐시 생성은 사용자가 실행을 지시한 단계에서 수행한다.
