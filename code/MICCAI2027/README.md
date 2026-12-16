# MICCAI2027

[공통 실험 세팅](Settings.md)

현재 생성 대상은 NIH 공식 test의 CheXzero·BioViL 이미지와 300문장 임베딩이다. 공통 영상 전처리와 고정 인코더를 사용한다. `code/`에는 1~10 실험 코드를 둔다.

- [전처리](../utils/preprocess.py): 전체 시야를 유지하는 Lanczos 리사이즈, uint8 → float32 / 255, 회색조 3채널 복제.
- [노이즈](../utils/noise.py): SeedSequence([seed, row]), 기준 seed 0·평가 seed 1, 원본 해상도의 uniform·clipped Gaussian, 본문 토큰 교체.
- [임베딩 생성](../utils/embedding_cache.py): 모델별 단위 출력의 배치 추출과 저장.
- 캐시 생성: `utils/embedding_cache.py`의 `build_images`, `build_image_sweep`, `build_texts`. 순수 노이즈 추정은 `utils/noise.py`의 `estimate`를 사용한다.
- 캐시 읽기: `utils/embedding_cache.py`의 `read_cache(path)`, `load_cache(folder, names, expected)`. 데이터셋·모델 경로와 ID·문장 순서 검증 기준은 실험 코드에서 전달한다.

`outputs_common/`에 현재 공통 전처리·autocast 설정으로 생성한 실험 결과를 보관한다. 새 캐시는 images.npy, texts.npy, image_ids.npy, prompts.npy, labels.npy, metadata.json으로 구성한다.

10번은 원본 1024 기준과 해상도 감소 16조건만 계산한다. 평면 분해의 고정 노이즈 기준 방향은 기존 `noise/gaussian_reference.npy`에서 읽으며, 산출 표에는 해상도 경로만 기록한다.

CheXzero·BioViL의 이미지·텍스트 인코딩은 CUDA autocast(float16), 출력 정규화와 캐시는 float32로 통일한다.
