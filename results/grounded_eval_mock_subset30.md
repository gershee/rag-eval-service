Grounded-generation eval `mock` (mock extractive baseline on the same 30-question subset (harness check, not a model)), scored 2026-12-11T09:43:29.136039+00:00.

30 questions (20 answerable, 10 unanswerable); retrieval: hybrid/structure, k=3, over 5,033 `structure` chunks from 58 docs. Median generation time 0.0 s/question.

| Metric | Value (95% Wilson CI) |
| --- | ---: |
| Refusal accuracy (all questions) | 0.5333 (0.36-0.70) |
| Refusal recall (unanswerable correctly declined) | 0.8000 (0.49-0.94) |
| False refusal rate (answerable declined) | 0.6000 (0.39-0.78) |
| Gold passage in the k contexts (retrieval) | 0.7500 (0.53-0.89) |
| Answers with >= 1 valid citation | 1.0000 (0.68-1.00) |
| Citation precision (cited chunks that hold the gold span) | 0.6250 (0.31-0.86) |
| Citation recall (answers citing the gold chunk) | 0.6250 (0.31-0.86) |
| Citation recall when gold was retrieved | 0.7143 (0.36-0.92) |
| Sentence support rate (lexical, cited chunks) | 1.0000 (0.68-1.00) |
| Fully faithful answers (all sentences + numbers supported) | 1.0000 (0.68-1.00) |
| Answers with every number found in cited text | 1.0000 (0.68-1.00) |
| Mean sentence-level faithfulness | 1.0 |
| Out-of-range citations (total) | 0 |
