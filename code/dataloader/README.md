# 데이터 로더

[dataset.py](dataset.py)는 MIMIC과 NIH의 소견 목록, 프롬프트와 분석 모델 순서를 정의한다. `from dataloader.dataset import MODELS, CLASSES, TRAIN, prompts`로 불러온다.

`from dataloader import load_dataset`의 이름은 `D:/Oblique/data`의 폴더명과 동일하다. 반환값은 해당 데이터 모듈이다. 영상 변환은 호출자가 전달한다.

| 폴더 이름 | 코드 | 입력과 호출 |
|---|---|---|
| NIH | nih.py | `ids('test' 또는 'train_val')`, `paths()`, `labels(ids)`, `prompts300()` |
| coco | coco.py | captions JSON + train2017/val2017 JPG; `records(splits)`, `inputs(splits)` |
| cifar | cifar.py | test Parquet; `load('cifar10' 또는 'cifar100', transform)` → (영상, 라벨) |
| aokvqa | aokvqa.py | split JSON; `records(split)`, `paths(rows)`로 COCO 영상 연결, `prompts(rows)` |
| imagenet | imagenet.py | `validation(transform)`; 현재 폴더는 비어 있으며 val/클래스/영상 구조 필요 |
| mimic-cxr-jpg-2.1.0-archives | mimic_cxr.py | p10–p19 JXL Parquet; `batches(split)`, `image('p10', row)`, `official_split()` |

COCO는 지정한 split 순서 안에서 image ID와 caption ID를 각각 정렬한다. CIFAR는 Parquet 행 순서를 유지한다. AOKVQA test JSON에는 정답이 없으며 영상 경로는 로컬 COCO 파일과 대조한다. 현재 train·val 영상은 모두 연결되며 test에서 참조하는 영상 6,030개는 로컬 COCO에 추가가 필요하다.

MIMIC의 `image_path`는 원본 JPG의 기록이다. 실제 영상은 Parquet의 `jxl` 열에 있다. `batches()`는 기본적으로 영상 바이트를 제외한 열을 64행씩 읽으며, split 이름은 공식 `train`, `validate`, `test`를 사용한다. `image(part, row)`의 row는 해당 Parquet 내 0부터 시작하는 물리 행 번호다. JXL 디코딩에는 `imagecodecs`가 필요하다. 공식 split은 metadata.zip 내부 2.0.0 이름의 CSV를 읽는다.
