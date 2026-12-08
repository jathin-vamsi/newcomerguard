import numpy as np
import pandas as pd
from collections import defaultdict
from sentence_transformers import SentenceTransformer
from config import WORK

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DOMAIN_THRESHOLD = 0.53

class TopicInferencer:
    def __init__(self):
        q = pd.read_parquet(WORK / "questions.parquet").reset_index(drop=True)

        with np.load(WORK / "question_embeddings_minilm.npz") as z:
            roots = z["roots"].astype(np.int64)
            E = z["embeddings"].astype(np.float32)

        root_to_row = {int(root): i for i, root in enumerate(roots)}
        qroots = pd.to_numeric(q["root"]).to_numpy(dtype=np.int64)

        missing = [int(r) for r in qroots if int(r) not in root_to_row]
        if missing:
            raise ValueError(f"{len(missing)} question IDs missing from embedding cache")

        positions = [root_to_row[int(r)] for r in qroots]
        self.E = E[positions]
        self.tags = q["tags"].fillna("").astype(str).tolist()
        self.titles = q["title"].fillna("").astype(str).tolist()

        self.model = SentenceTransformer(MODEL_NAME, device="cpu")

    def predict(self, title, body, top_k=30, max_tags=5):
        text = f"{title}. {body}".strip()
        if len(text.replace(".", "").strip()) < 5:
            raise ValueError("Please enter a more descriptive question.")

        qv = self.model.encode(
            [text],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False
        )[0].astype(np.float32)

        similarities = self.E @ qv
        nearest = np.argsort(similarities)[::-1][:min(top_k, len(similarities))]
        best_similarity = float(similarities[nearest[0]]) if len(nearest) else 0.0

        neighbors = [
            {
                "title": self.titles[i],
                "similarity": round(float(similarities[i]), 3),
                "tags": self.tags[i]
            }
            for i in nearest[:5]
        ]

        # Reject questions outside the supported Data Science corpus
        if best_similarity < DOMAIN_THRESHOLD:
            return {
                "in_domain": False,
                "max_similarity": round(best_similarity, 3),
                "threshold": DOMAIN_THRESHOLD,
                "tags": [],
                "scores": [],
                "neighbors": []
            }

        votes = defaultdict(float)

        for rank, i in enumerate(nearest):
            tag_list = [
                t.strip()
                for t in self.tags[i].strip("|").split("|")
                if t.strip()
            ]
            if not tag_list:
                continue

            weight = max(float(similarities[i]), 0.0) ** 4
            weight /= len(tag_list)

            for tag in tag_list:
                votes[tag] += weight

        ranked = sorted(votes.items(), key=lambda x: x[1], reverse=True)
        if not ranked:
            raise RuntimeError("Could not infer a topic from the historical questions.")

        top = ranked[:max_tags]
        max_vote = top[0][1] or 1.0

        return {
            "in_domain": True,
            "max_similarity": round(best_similarity, 3),
            "threshold": DOMAIN_THRESHOLD,
            "tags": [tag for tag, _ in top],
            "scores": [
                {"tag": tag, "relative_similarity_vote": round(score / max_vote, 3)}
                for tag, score in top
            ],
            "neighbors": neighbors
        }
