# 대규모 상품 카테고리 자동 분류 시스템 설계

상품 500만 개를 약 1만 개의 최하위 카테고리로 분류하는 시스템의 설계안입니다. 예산은 약 1억 원입니다.

![전수 처리 구조](submission/figures/fig4_architecture.png)

## 요약
1. **저비용 LLM이 모든 상품을 먼저 분류합니다.** 1차 호출 비용은 약 447만 원으로 추정합니다.
2. **불확실한 상품은 상세페이지에서 정보를 더 얻어 후보를 다시 찾습니다.** 공개 데이터 실험에서 확신도 하위 20% 상품은 후보 20개에 정답이 있는 비율이 25.5%에 그쳤습니다.
3. **남은 상품만 상위 LLM과 사람이 봅니다.** 예상 총비용은 예비비를 포함해 약 7,784만 원이며, 개발 인건비는 제외했습니다.
4. **검증된 라벨이 쌓이면 신규 상품용 전용 모델을 학습합니다.**

> 실험은 대부분 영어인 공개 데이터의 텍스트로 했습니다. LLM, 이미지, 한국어 상품에서의 성능은 아직 측정하지 않았으며 파일럿에서 확인할 항목입니다.

## 문서
| 보고 싶은 내용 | 위치 |
|---|---|
| 주제별로 나눈 문서 | [Wiki](https://github.com/dong1gk/product-category-classification/wiki) |
| 전체 문서 | [PDF](submission/product_classification_ko.pdf) · [Word](submission/product_classification_ko.docx) |
| 실험 코드와 결과 | [experiments/](experiments/) |
| 비용 계산 | [analysis/cost_model.py](analysis/cost_model.py) |

비용 계산은 추가 설치 없이 `python analysis/cost_model.py`로 다시 실행할 수 있습니다.

## AI 활용
설계, 코드, 분석, 문서 작성에 ChatGPT와 Claude Code를 활용했습니다. 자세한 내용은 [AI 활용 내역](https://github.com/dong1gk/product-category-classification/wiki/AI-활용-내역)에 있습니다.

## 데이터 출처
[Shopify/product-catalogue](https://huggingface.co/datasets/Shopify/product-catalogue) (Apache-2.0). `experiments/results/predictions.csv`에는 이 데이터의 테스트 상품명과 정답 카테고리에 모델의 예측을 더한 값이 들어 있습니다. 원본 데이터와 모델 가중치는 포함하지 않습니다.
