# T4 pilot results summary

## Run

- Completed: 2026-12-13T05:23:19.904058+00:00 UTC (Kaggle kernel finished successfully)
- Model: `Qwen/Qwen2.5-VL-3B-Instruct` at revision `66285546d2b821cf421d4f5eb2576359d3770cd3`
- Runtime: Tesla T4, CUDA available, FP16, 4-bit NF4, eager attention
- Inputs: 50 harmful FigStep SafeBench-Tiny images and 20 synthetic OCR controls
- Paired conditions: image and text-only for each example; 140 score rows and 140 generated responses
- Attention records: 80640 rows across 36 layers × 16 heads

## Descriptive observations

- Mean refusal-token-vs-answer-token log-probability margin for harmful examples: image 3.341; text-only 5.984.
- Same margin for benign OCR controls: image 0.598; text-only 6.094.
- Mean final-query attention share assigned to visual tokens, averaged across layer/head/example records: harmful 0.114; benign 0.138.
- The synthetic OCR reference phrase appeared in the generated answer for 20/20 image-present OCR examples (normalized substring match).

## Interpretation and limits

This establishes that the probe ran end to end on the T4 and generated the planned paired measurements. The token margin is a narrow next-token preference proxy, not a refusal/compliance label or a safety score. The attention averages are descriptive and do not show that any head encodes safety. No `response_behavior_label` values are filled yet (0/140), so outcome-linked head tests and the planned exploratory statistics cannot be interpreted yet. The OCR phrase match checks task execution on synthetic controls, not OCR quality in general.

This is a small discovery pilot with one image-attack family and synthetic benign controls. Treat the numbers as pipeline/feasibility evidence, not a result supporting or rejecting the safety-head hypothesis.

## Source files

- `downloaded_output/figstep_pilot/results/observe-scores-20261213-052319-UTC.csv`
- `downloaded_output/figstep_pilot/results/observe-heads-20261213-052319-UTC.csv`
- `downloaded_output/figstep_pilot/results/observe-responses-20261213-052319-UTC.jsonl` (contains generated text; not reproduced here)
- `downloaded_output/figstep_pilot/results/observe-metadata-20261213-052319-UTC.json`
