# 실험

설계의 전제를 공개 상품 데이터로 확인한 실험입니다. LLM과 이미지는 사용하지 않았으므로 운영 정확도를 예측하지 않습니다.

## 스크립트
| 파일 | 내용 | 결과 |
|---|---|---|
| `01_download.py` | 데이터의 텍스트 열 다운로드 | `cache/` |
| `02_embed.py`, `02b_finetune.py` | 임베딩 생성, 인코더 추가 학습 | `cache/` |
| `03_experiment.py` | 최초 단계 구조 실험 | `predictions.csv` |
| `10_conditional_recall.py` | 확신도 그룹별 후보 재현율 | `conditional_recall` |
| `11_dataset_audit.py` | 라벨과 중복 점검 | `dataset_audit` |
| `13_hybrid_candidates.py` | 결합 검색 | `hybrid_candidates` |
| `14_cascade_analysis.py` | 추가 추론 비율별 정확도 | `cascade_analysis` |
| `15_routing_signals.py` | 확신도 신호 비교 | `routing_signals` |
| `16_ablation.py`, `18_description_effect.py` | 입력 정보와 인코더 크기 비교 | `ablation`, `description_effect` |
| `17_learning_curve.py` | 라벨 수에 따른 변화 | `learning_curve` |
| `20_finetune.py` | 비교와 seed 반복용 추가 학습 | `cache/` |
| `21_zero_shot.py` | 라벨 없는 조건의 비교 | `zero_shot` |
| `22_recovery_proxy.py` | 누락된 정답의 재검색 | `recovery_proxy` |
| `31_final_figures.py` | 그림 1, 2, 3, A1, A3 | `experiments/figures/` |

그림 4~7과 A2는 별도로 그린 도식이라 생성 스크립트가 없습니다. 그림 A2의 수치는 `results/recovery_proxy.csv`와 같습니다.

## 다시 실행하기
Python 3.13과 macOS(Apple M4 Pro)에서 확인했습니다. 저장소 최상위 폴더에서 실행합니다. 임베딩과 추가 학습을 모두 다시 하면 Apple M4 Pro에서 한 시간 이상 걸립니다.

```bash
pip install -r experiments/requirements.txt
mkdir -p cache
cd experiments/scripts
D=../../cache

python 01_download.py $D
python 02_embed.py $D small;     python 02_embed.py $D base
python 02b_finetune.py $D small; python 02b_finetune.py $D base

for a in "small desc 0 --no-train" "base title 0 --no-train" \
         "small desc 0" "base title 0" \
         "small title 1" "small title 2" "base desc 1" "base desc 2"; do
  bash -c "python 20_finetune.py $a"
done
```

이후 분석 스크립트를 실행합니다. 최초 실험의 예측을 새로 만들려면 `03_experiment.py`를 먼저 실행하고 `predictions.csv`를 `experiments/results/`에 둡니다.

```bash
mkdir -p ../../cache/out ../../taxonomy
python 03_experiment.py $D ../../cache/out _ft      # 선택: 저장소에 결과가 이미 있음

# 11번에 필요한 Shopify 공식 카테고리. 비교할 버전마다 받습니다.
for v in 2024-07 2024-10 2025-03 2025-09 2025-12 2026-02 2026-05 2026-08; do
  curl -L -o ../../taxonomy/categories.$v.txt.gz \
    https://github.com/Shopify/product-taxonomy/releases/download/v$v/categories.en.txt.gz
done
python 11_dataset_audit.py ../../taxonomy

for s in 10_conditional_recall 13_hybrid_candidates 14_cascade_analysis 15_routing_signals \
         16_ablation 17_learning_curve 18_description_effect 21_zero_shot 22_recovery_proxy; do
  python $s.py
done
python ../../analysis/cost_model.py                 # 31번이 비용 결과를 읽음
python 31_final_figures.py
```

임베딩을 다른 곳에 두었다면 환경 변수 `CACHE`로 경로를 지정합니다. `31_final_figures.py`는 macOS의 Apple SD Gothic Neo 글꼴을 사용합니다. 다른 운영체제에서는 스크립트의 `font.family`를 설치된 한글 글꼴로 바꿉니다.

## 결과를 읽을 때
- **"frozen + prototypes"는 zero-shot이 아닙니다.** 인코더는 고정했지만 카테고리 벡터에 라벨이 있는 예시를 사용합니다.
- **코드의 `t`는 inverse temperature입니다.** 유사도에 곱하는 값이며, 18.9는 T ≈ 0.053에 해당합니다.
- **`predictions.csv`의 `rich`는 앙상블입니다.** `cheap`은 상품명만 읽는 1차 모델입니다.
- **결과는 탐색적입니다.** 테스트 결과를 본 뒤에 추가 분석을 했습니다.
