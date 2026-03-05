import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import json
import pandas as pd
from tools.filtering import filter_jobs
from tools.ranking import rank_jobs

df = pd.read_csv("data/jobs_output.csv")

with open("data/candidate_profile.json", "r") as f:
    candidate = json.load(f)

filtered, trace = filter_jobs(df, candidate)
ranked = rank_jobs(filtered, candidate, top_k=10)

filtered.to_csv("artifacts/filtered_jobs.csv", index=False)
ranked.to_csv("artifacts/ranked_jobs.csv", index=False)

with open("artifacts/tool_trace.jsonl", "w") as f:
    f.write(json.dumps(trace) + "\n")

print("Done. Wrote artifacts/filtered_jobs.csv, artifacts/ranked_jobs.csv, artifacts/tool_trace.jsonl")
