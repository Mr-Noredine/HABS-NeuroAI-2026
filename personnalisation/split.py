"""Locked participant split (run once; commit split.csv).  Seeded hash of the participant ID -> reproducible, no random state.
 - population: participants with >=1 clean trial in labels_train.csv (TESTSUBJECT participants excluded entirely)
 - ~20% of each cohort -> 'test' (lowest hash first); everyone else -> 'dev' with a CV fold 0-4 (hash order within cohort)
 - the 19 participants whose signals were explored in the pilot are forced into 'dev'
 - test participants are NEVER used to fit, tune or select anything; their labels are opened once, after the model is frozen (see PREREG.md)."""
import hashlib, os
import numpy as np, pandas as pd
D = os.environ.get("HABS_DATA", "D:/dev/habs-data"); SALT = "habs-split-v1"
S = ["self_reported_emotion_1", "self_reported_emotion_2", "self_reported_emotion_3"]
L = pd.read_csv(f"{D}/labels_train.csv" if os.path.exists(f"{D}/labels_train.csv") else f"{D}/labels.csv", low_memory=False)
bad = (L.final_emotion_label == "TESTSUBJECT") | (L[S] == "TESTSUBJECT").any(axis=1); L = L[~bad]
P = L.groupby("participant_id").cohort.first().reset_index()
P["h"] = [int(hashlib.sha256(f"{SALT}|{p}".encode()).hexdigest()[:12], 16) for p in P.participant_id]
pilot = {p.strip() for p in open("D:/dev/habs-eda/participants.txt") if p.strip()}
P["set"] = "dev"; P["fold"] = -1
for c, g in P.groupby("cohort"):
    g = g.sort_values("h"); n_test = int(round(0.2 * len(g))); elig = g[~g.participant_id.isin(pilot)]
    P.loc[elig.index[:n_test], "set"] = "test"
    dev = P.loc[g.index][P.loc[g.index, "set"] == "dev"].sort_values("h"); P.loc[dev.index, "fold"] = np.arange(len(dev)) % 5
P[["participant_id", "cohort", "set", "fold"]].sort_values("participant_id").to_csv("split.csv", index=False)
print(P.groupby(["cohort", "set"]).size().unstack(fill_value=0)); print("dev folds:", P[P.set == "dev"].fold.value_counts().sort_index().to_dict(), "| pilot in test:", int(P[P.participant_id.isin(pilot)].set.eq("test").sum()))
