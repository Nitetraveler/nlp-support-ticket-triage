import sys
import json
from pathlib import Path

sys.argv = sys.argv[:1]

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from similarity import df, X_tfidf

S = cosine_similarity(X_tfidf)

ii, jj = np.where(np.triu(S >= 0.9, k=1))

print(f"Near-duplicate pairs (cos >= 0.9): {len(ii)}")

examples = []
conflicts = 0

for i, j in zip(ii, jj):
    if df.loc[i, "category"] != df.loc[j, "category"]:
        conflicts += 1

        if len(examples) < 3:
            print(f"  {S[i,j]:.3f} [{df.loc[i, 'category']}] {df.loc[i, 'text'][:70]}")
            print(f"        [{df.loc[j, 'category']}] {df.loc[j, 'text'][:70]}")

            examples.append({
                "score": float(S[i,j]),
                "category_a": df.loc[i, "category"],
                "category_b": df.loc[j, "category"],
                "text_a": df.loc[i, "text"],
                "text_b": df.loc[j, "text"]
            })

Path("reports/near_dupes.json").write_text(json.dumps({
    "threshold": 0.9,
    "pair_count": len(ii),
    "conflicting_pairs": conflicts,
    "examples": examples
}, indent=2))

print("Conflicting near-duplicate pairs:", conflicts)
