Grounded-generation eval `mock` (mock extractive baseline (harness check, not a model)), scored 2026-12-11T08:34:32.377993+00:00.

60 questions (40 answerable, 20 unanswerable); retrieval: hybrid/structure, k=3, over 5,033 `structure` chunks from 58 docs. Median generation time 0.0 s/question.

| Metric | Value (95% Wilson CI) |
| --- | ---: |
| Refusal accuracy (all questions) | 0.5167 (0.39-0.64) |
| Refusal recall (unanswerable correctly declined) | 0.9000 (0.70-0.97) |
| False refusal rate (answerable declined) | 0.6750 (0.52-0.80) |
| Gold passage in the k contexts (retrieval) | 0.5750 (0.42-0.71) |
| Answers with >= 1 valid citation | 1.0000 (0.77-1.00) |
| Citation precision (cited chunks that hold the gold span) | 0.3846 (0.18-0.64) |
| Citation recall (answers citing the gold chunk) | 0.3846 (0.18-0.64) |
| Citation recall when gold was retrieved | 0.5556 (0.27-0.81) |
| Sentence support rate (lexical, cited chunks) | 1.0000 (0.77-1.00) |
| Fully faithful answers (all sentences + numbers supported) | 1.0000 (0.77-1.00) |
| Answers with every number found in cited text | 1.0000 (0.77-1.00) |
| Mean sentence-level faithfulness | 1.0 |
| Out-of-range citations (total) | 0 |
