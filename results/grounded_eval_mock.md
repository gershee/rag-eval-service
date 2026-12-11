Grounded-generation eval `mock` (mock extractive baseline (harness check, not a model)), scored 2026-12-11T07:58:47.403293+00:00.

60 questions (40 answerable, 20 unanswerable); retrieval: hybrid/structure, k=5, over 5,033 `structure` chunks from 58 docs. Median generation time 0.0 s/question.

| Metric | Value (95% Wilson CI) |
| --- | ---: |
| Refusal accuracy (all questions) | 0.5333 (0.41-0.65) |
| Refusal recall (unanswerable correctly declined) | 0.9000 (0.70-0.97) |
| False refusal rate (answerable declined) | 0.6500 (0.50-0.78) |
| Gold passage in the k contexts (retrieval) | 0.7250 (0.57-0.84) |
| Answers with >= 1 valid citation | 1.0000 (0.78-1.00) |
| Citation precision (cited chunks that hold the gold span) | 0.3571 (0.16-0.61) |
| Citation recall (answers citing the gold chunk) | 0.3571 (0.16-0.61) |
| Citation recall when gold was retrieved | 0.5000 (0.24-0.76) |
| Sentence support rate (lexical, cited chunks) | 1.0000 (0.78-1.00) |
| Fully faithful answers (all sentences + numbers supported) | 1.0000 (0.78-1.00) |
| Answers with every number found in cited text | 1.0000 (0.78-1.00) |
| Mean sentence-level faithfulness | 1.0 |
| Out-of-range citations (total) | 0 |
