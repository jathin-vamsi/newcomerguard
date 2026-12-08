from pathlib import Path
ROOT = Path(__file__).parent
RAW = ROOT / "data" / "raw"          # put Posts.xml, Comments.xml, Users.xml here (or a subfolder)
WORK = ROOT / "data" / "work"        # intermediate tables
OUT = ROOT / "outputs"               # metrics, models, logs
FIG = OUT / "figures"                # graphs used in the PPT

OBS_DAYS = 14                        # we watch each newcomer for their first 14 days
CHURN_FROM, CHURN_TO = 14, 44        # churned = no activity after day 14 up to day 44
WARMUP_DAYS = 90                     # skip the first 90 days of the community (no history yet)
SNAP_DAYS = 7                        # network snapshot every 7 days (<= OBS_DAYS, so it falls inside the 14-day window)
TOP_K = 3                            # mentors suggested per newcomer
SEED = 42
BASE_LLM = "Qwen/Qwen2.5-7B-Instruct"
MENTOR_W = dict(topic=0.45, recip=0.05, speed=0.10, act=0.40, load=0.10)  # activity + topic dominate; load kept small for balance

ACTIVITY = ["n_events", "n_questions", "n_answers", "n_comments", "active_days",
            "q_len", "title_len", "q_n_tags", "has_code"]
SOCIAL = ["n_replies_received", "in_degree", "out_degree", "got_reply", "ttfr_h", "reciprocity",
          "ego_clustering", "nbr_pr_mean", "nbr_pr_max", "nbr_core_mean", "nbr_core_max", "nbr_deg_mean"]
