\# Emoji Dataset — Crawl \& Processing (Subset 500)

Author: <Quỳnh Anh> | Date: <14/10>



\## What’s included

\- Images: processed at 32/48/64/96/128 px (subset 500)

\- Metadata: index.csv, attributes.jsonl, prompts.jsonl, splits.json, qc\_issues.txt

\- Scripts: run\_all.py (+ make\_subset.py nếu dùng)

\- Logs: logs/run\_all\_log.txt

\- License: LICENSE\_OpenMoji.txt



\## Data summary

\- Total images (128px): 500

\- Split: xem metadata/splits.json

\- QC issues: 0 (xem metadata/qc\_issues.txt)



\## Processing steps

1\) Index \& dedup → metadata/index.csv  

2\) Normalize RGBA + multi-size → dataset/processed/{sizes}/  

3\) Extract attributes (palette, outline…) → metadata/attributes.jsonl  

4\) Auto prompts → metadata/prompts.jsonl  

5\) Split 80/10/10 → metadata/splits.json  

6\) QC → metadata/qc\_issues.txt



\## How to reproduce

(Optionally) create 500-subset:





