"""Creates a FAKE community in the real Stack Exchange XML format, only to test the pipeline.
   Usage: python tools/make_demo_data.py   ->  data/raw/Users.xml, Posts.xml, Comments.xml"""
import sys, random, datetime as dt
from pathlib import Path
from xml.sax.saxutils import quoteattr
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import RAW
random.seed(7)
TAGS = ["python", "pandas", "keras", "nlp", "sql", "statistics", "cnn", "clustering"]
WORDS = "model data train error value feature loss tensor layer array plot index merge group score metric batch".split()
def txt(n): return " ".join(random.choice(WORDS) for _ in range(n))
def iso(t): return t.strftime("%Y-%m-%dT%H:%M:%S.000")
start = dt.datetime(2020, 1, 1); days = 900
vets = list(range(1, 81)); skill = {v: random.random() for v in vets}
vet_tags = {v: random.sample(TAGS, 2) for v in vets}
users, posts, comments = [], [], []
pid = cid = 1
def add_post(kind, owner, t, parent=None, tags="", title="", body=""):
    global pid
    posts.append((pid, kind, parent, owner, t, tags, title, body)); pid += 1; return pid - 1
def add_comment(post, user, t):
    global cid
    comments.append((cid, post, user, t, txt(random.randint(10, 30)))); cid += 1
for v in vets: users.append((v, 100 + int(skill[v] * 5000), start - dt.timedelta(days=5), f"vet{v}"))
nid = 1000; qs = []
for d in range(days):
    t_day = start + dt.timedelta(days=d)
    for v in vets:                                    # veterans ask/answer/comment daily
        if random.random() < 0.06 and qs:
            q = random.choice(qs[-200:]); tt = q[2] + dt.timedelta(hours=random.random() * 30)
            a = add_post(2, v, tt, parent=q[0], body=txt(30)); q[3].append((v, tt))
        if random.random() < 0.03:
            qid = add_post(1, v, t_day + dt.timedelta(hours=random.random() * 20), tags=random.choice(TAGS), title=txt(6), body=txt(40))
            qs.append([qid, v, t_day, []])
    for _ in range(random.choice([1, 2, 3, 4])):      # new users arrive and ask a question
        nid += 1; tag = random.choice(TAGS)
        t0 = t_day + dt.timedelta(hours=random.random() * 22)
        users.append((nid, 1, t0, f"new{nid}"))
        qid = add_post(1, nid, t0, tags=tag, title=txt(7), body=txt(random.randint(15, 90)) + (" <code>x=1</code>" if random.random() < .4 else ""))
        # who answers: veterans matching the tag and fast skill answer sooner
        got = False; first_h = None; helpers = []
        for v in random.sample(vets, 12):
            p = 0.10 + 0.25 * (tag in vet_tags[v]) + 0.15 * skill[v]
            if random.random() < p:
                h = random.expovariate(1 / (3 + 30 * (1 - skill[v]))); helpers.append((v, h))
        helpers.sort(key=lambda x: x[1])
        for i, (v, h) in enumerate(helpers[:3]):
            tt = t0 + dt.timedelta(hours=h)
            if i == 0 and random.random() < .5: add_post(2, v, tt, parent=qid, body=txt(25))
            else: add_comment(qid, v, tt)
            if first_h is None: first_h = h
        qs.append([qid, nid, t0, []])
        # retention depends on getting a quick reply from reciprocal helpful people
        stay = 0.12 + (0.45 if first_h is not None and first_h < 6 else 0.2 if first_h is not None and first_h < 48 else 0) + 0.1 * len(helpers[:3]) / 3
        if random.random() < min(stay, .9):
            for _ in range(random.randint(1, 6)):
                tt = t0 + dt.timedelta(days=random.uniform(0.2, 40))
                if random.random() < .5 and helpers: add_comment(qid, nid, tt)
                else: add_post(1, nid, tt, tags=tag, title=txt(6), body=txt(30))
RAW.mkdir(parents=True, exist_ok=True)
def w(name, rows, cols):
    with open(RAW / name, "w", encoding="utf8") as f:
        f.write('<?xml version="1.0" encoding="utf-8"?>\n<' + name[:-4].lower() + '>\n')
        for r in rows: f.write("  <row " + " ".join(f"{c}={quoteattr(str(x))}" for c, x in zip(cols, r) if x is not None) + " />\n")
        f.write('</' + name[:-4].lower() + '>\n')
w("Users.xml", [(a, b, iso(c), d) for a, b, c, d in users], ["Id", "Reputation", "CreationDate", "DisplayName"])
w("Posts.xml", [(i, k, p, o, iso(t), tg, ti, bd) for i, k, p, o, t, tg, ti, bd in posts],
  ["Id", "PostTypeId", "ParentId", "OwnerUserId", "CreationDate", "Tags", "Title", "Body"])
w("Comments.xml", [(i, p, u, iso(t), tx) for i, p, u, t, tx in comments], ["Id", "PostId", "UserId", "CreationDate", "Text"])
print("demo data written:", len(users), "users", len(posts), "posts", len(comments), "comments")
