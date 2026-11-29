import argparse
import glob
import hashlib
import json
import math
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from tqdm import tqdm

LLM_NAME = "meta-llama/Llama-3.1-8B-Instruct"

# Llama 70B via Cloudflare Workers AI (OpenAI-compatible API). Llama 3.3 70B stands in for
# Llama 3.1 70B, which providers no longer serve pay-per-use. Credentials come from .env:
# CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN.
CLOUDFLARE_MODEL = "@cf/meta/llama-3.3-70b-instruct-fp8-fast"
CLOUDFLARE_BASE_URL = "https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1"

TASK_INSTRUCTIONS = {
    "sarcasm": "Is the following forum post sarcastic?",
    "humor": "Is the following text meant to be humorous?",
}


def load_dotenv(path=os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")):
    """Read KEY=value lines from .env into os.environ (existing env vars take priority)."""
    if not os.path.exists(path):
        return
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip().removeprefix("export ").strip()
            os.environ.setdefault(key, value.strip().strip("\"'"))


def build_messages(instruction, text):
    """Prompt shared by the local (HF) and API backends so their results are comparable."""
    return [
        {
            "role": "system",
            "content": "You are a careful text classifier. Answer with exactly one word: Yes or No.",
        },
        {"role": "user", "content": f"{instruction}\n\nText: {text[:2000]}\n\nAnswer Yes or No."},
    ]


# Data loading
def load_sarcasm(sarcasm_dir, subsets=("GEN", "HYP", "RQ")):
    """Loads the Sarcasm Corpus V2 CSVs (columns: Corpus, Label, ID, Text)."""
    # Sorted so the dedup + train/test split are identical on every machine
    # (glob order is filesystem-dependent).
    files = sorted(glob.glob(os.path.join(sarcasm_dir, "**", "*.csv"), recursive=True))
    frames = []
    for f in files:
        name = os.path.basename(f).upper()
        if not any(name.startswith(s) for s in subsets):
            continue
        df = pd.read_csv(f, encoding="utf-8-sig", encoding_errors="replace")
        df.columns = [str(c).strip().lower() for c in df.columns]
        df = df.rename(columns={"class": "label", "response": "text", "post": "text"})
        if not {"text", "label"} <= set(df.columns):
            raise KeyError(
                f"{f}: expected 'text' and 'label' columns, found {list(df.columns)}. "
                f"First row: {df.iloc[0].to_dict() if len(df) else 'empty'}"
            )
        df["source"] = name.split("-")[0]
        frames.append(df[["text", "label", "source"]])
    if not frames:
        raise FileNotFoundError(
            f"No matching CSVs found under {sarcasm_dir}. "
            "Check --sarcasm_dir and that the files start with GEN/HYP/RQ."
        )
    df = pd.concat(frames, ignore_index=True)
    # HYP/RQ posts partly overlap with GEN, so drop duplicate texts
    df = df.drop_duplicates(subset="text").reset_index(drop=True)
    df["label"] = (df["label"].astype(str).str.strip().str.lower() == "sarc").astype(int)
    return df[["text", "label"]]


def load_humor(max_rows=None, seed=42):
    from datasets import load_dataset

    ds = load_dataset("CreativeLang/ColBERT_Humor_Detection", split="train")
    df = ds.to_pandas()[["text", "humor"]].rename(columns={"humor": "label"})
    df["label"] = df["label"].astype(int)
    if max_rows and len(df) > max_rows:
        df = df.sample(max_rows, random_state=seed).reset_index(drop=True)
    return df


def split(df, seed=42, test_size=0.2):
    return train_test_split(df, test_size=test_size, stratify=df["label"], random_state=seed)


# Metrics
def compute_metrics(y_true, y_pred, scores=None):
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": p,
        "recall": r,
        "f1": f1,
        "n": int(len(y_true)),
    }
    if scores is not None and len(set(y_true)) > 1:
        out["roc_auc"] = roc_auc_score(y_true, scores)
    return out


# Logistic regression
def train_lr(train_df, seed=42):
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, lowercase=True),
        LogisticRegression(max_iter=2000, C=1.0, random_state=seed),
    )
    model.fit(train_df["text"], train_df["label"])
    return model


def eval_lr(model, df):
    proba = model.predict_proba(df["text"])[:, 1]
    pred = (proba >= 0.5).astype(int)
    return compute_metrics(df["label"].values, pred, proba)


# Llama 3.1 8B zero-shot (Yes/No logit scoring)
class LlamaClassifier:
    def __init__(self, model_name=LLM_NAME, load_in_4bit=False):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.tok.padding_side = "left"  # needed for last-token logits with batching
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token

        kwargs = {"device_map": "auto"}
        if load_in_4bit:
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_type="nf4",
            )
        else:
            kwargs["torch_dtype"] = torch.bfloat16
        self.model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs).eval()

        self.yes_id = self.tok.encode("Yes", add_special_tokens=False)[0]
        self.no_id = self.tok.encode("No", add_special_tokens=False)[0]

    label = "Llama-3.1-8B zero-shot"
    pred_suffix = ""

    def _prompt(self, instruction, text):
        messages = build_messages(instruction, text)
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    @property
    def _device(self):
        return next(self.model.parameters()).device

    def score(self, texts, instruction, batch_size=16):
        """Returns logit(Yes) - logit(No) per text. >0 means predicted positive."""
        torch = self.torch
        scores = []
        for i in tqdm(range(0, len(texts), batch_size), desc="Llama"):
            batch = [self._prompt(instruction, t) for t in texts[i : i + batch_size]]
            enc = self.tok(batch, return_tensors="pt", padding=True, add_special_tokens=False)
            enc = {k: v.to(self._device) for k, v in enc.items()}
            with torch.no_grad():
                logits = self.model(**enc).logits[:, -1, :].float()
            scores.extend((logits[:, self.yes_id] - logits[:, self.no_id]).cpu().tolist())
        return np.array(scores)


# Llama 70B zero-shot via an OpenAI-compatible API (Yes/No logprob scoring)
def _logsumexp(values):
    m = max(values)
    return m + math.log(sum(math.exp(v - m) for v in values))


def yes_no_score(top_logprobs):
    """logprob(Yes) - logprob(No) for the first generated token.

    `top_logprobs` is a list of (token, logprob). Case/whitespace variants ("Yes", " yes")
    are pooled. The API only returns the top-k tokens, so if one answer is missing its
    logprob is capped at the smallest returned logprob (a conservative upper bound).
    Returns (score, missing) where missing is "", "yes", "no" or "both".
    """
    yes = [lp for t, lp in top_logprobs if t.strip().lower() == "yes"]
    no = [lp for t, lp in top_logprobs if t.strip().lower() == "no"]
    floor = min(lp for _, lp in top_logprobs)
    if not yes and not no:
        return 0.0, "both"
    yes_lp = _logsumexp(yes) if yes else floor
    no_lp = _logsumexp(no) if no else floor
    return yes_lp - no_lp, ("" if yes and no else ("yes" if not yes else "no"))


class ApiLlamaClassifier:
    """Same interface as LlamaClassifier.score(), but calls Cloudflare Workers AI.

    Responses are cached to a JSONL file, so an interrupted run resumes where it stopped
    and re-running never re-queries the same prompt.
    """

    def __init__(self, model=CLOUDFLARE_MODEL, workers=8, cache_dir="results"):
        from openai import OpenAI

        load_dotenv()
        missing_env = [v for v in ("CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN") if not os.environ.get(v)]
        if missing_env:
            raise SystemExit(f"Put {', '.join(missing_env)} in .env (or export them).")
        base_url = CLOUDFLARE_BASE_URL.format(account_id=os.environ["CLOUDFLARE_ACCOUNT_ID"])
        self.client = OpenAI(api_key=os.environ["CLOUDFLARE_API_TOKEN"], base_url=base_url,
                             max_retries=8, timeout=60)
        self.model = model
        self.workers = workers
        short = model.split("/")[-1]
        self.label = f"{short} zero-shot (API)"
        self.pred_suffix = "_" + short
        self.cache_path = os.path.join(cache_dir, f"api_cache_{short}.jsonl")
        self.cache = {}
        if os.path.exists(self.cache_path):
            with open(self.cache_path) as f:
                for line in f:
                    rec = json.loads(line)
                    self.cache[rec["key"]] = rec
        self._lock = threading.Lock()

    def _key(self, instruction, text):
        return hashlib.sha1(f"{self.model}\n{instruction}\n{text}".encode()).hexdigest()

    def query(self, instruction, text):
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=build_messages(instruction, text),
            max_tokens=1,
            temperature=0,
            logprobs=True,
            top_logprobs=20,
        )
        choice = resp.choices[0]
        if not (choice.logprobs and choice.logprobs.content):
            raise RuntimeError(f"{self.model} returned no logprobs; it can't be scored this way.")
        first = choice.logprobs.content[0]
        top = [(t.token, t.logprob) for t in (first.top_logprobs or [])] or [(first.token, first.logprob)]
        score, missing = yes_no_score(top)
        return {"answer": choice.message.content, "score": score, "missing": missing, "top": top}

    def _score_one(self, instruction, text):
        key = self._key(instruction, text)
        if key in self.cache:
            return self.cache[key]
        rec = {"key": key, **self.query(instruction, text)}
        with self._lock:
            self.cache[key] = rec
            with open(self.cache_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
        return rec

    def score(self, texts, instruction, batch_size=None):
        recs = [None] * len(texts)
        with ThreadPoolExecutor(self.workers) as pool:
            futures = {pool.submit(self._score_one, instruction, t): i for i, t in enumerate(texts)}
            for fut in tqdm(as_completed(futures), total=len(futures), desc=self.model.split("/")[-1]):
                recs[futures[fut]] = fut.result()
        missing = sum(r["missing"] != "" for r in recs)
        if missing:
            print(f"  note: {missing}/{len(recs)} responses lacked Yes or No in the top-20 logprobs")
        return np.array([r["score"] for r in recs])


def sort_results(df):
    """Stable table order: per dataset, LogReg rows first, then LLMs (8B before 70B)."""
    ds_order = {"sarcasm": 0, "humor": 1}
    lr_order = ["LogReg (full test)", "LogReg (LLM subset)", "LogReg (transfer)"]

    def row_key(r):
        m = r["model"]
        rank = (0, lr_order.index(m)) if m in lr_order else (1, 0 if "8b" in m.lower() else 1)
        return (ds_order.get(r["dataset"], 2), r["dataset"], rank)

    return df.loc[df.apply(row_key, axis=1).sort_values().index].reset_index(drop=True)


# Main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sarcasm_dir", help="Path to cloned soraby/sarcasm2 repo")
    ap.add_argument("--sarcasm_subsets", nargs="+", default=["GEN", "HYP", "RQ"])
    ap.add_argument("--humor_max_rows", type=int, default=None, help="Subsample humor data (200k total)")
    ap.add_argument("--max_llm_samples", type=int, default=1000, help="Test examples per dataset for Llama")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--load_in_4bit", action="store_true")
    ap.add_argument("--skip_llm", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--llm_backend", choices=["hf", "cloudflare"], default="hf",
                    help="hf = local Llama 3.1 8B (default); cloudflare = Llama 3.3 70B via Workers AI")
    ap.add_argument("--api_model", default=CLOUDFLARE_MODEL, help="Model name on Cloudflare Workers AI")
    ap.add_argument("--workers", type=int, default=8, help="Parallel API requests")
    ap.add_argument("--check_api", action="store_true",
                    help="Send 2 test prompts to the API, print the result and exit")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    if args.check_api:
        llm = ApiLlamaClassifier(args.api_model, workers=1, cache_dir=args.out_dir)
        print("model:", llm.model)
        for text in ["I told my wife she was drawing her eyebrows too high. She looked surprised.",
                     "The city council approved the new budget on Tuesday."]:
            r = llm.query(TASK_INSTRUCTIONS["humor"], text)
            top5 = ", ".join(f"{t!r}:{lp:.2f}" for t, lp in r["top"][:5])
            print(f"{text}\n  answer={r['answer']!r} score={r['score']:.2f} top5=[{top5}]")
        return
    if not args.sarcasm_dir:
        ap.error("--sarcasm_dir is required")

    datasets = {
        "sarcasm": load_sarcasm(args.sarcasm_dir, tuple(args.sarcasm_subsets)),
        "humor": load_humor(args.humor_max_rows, args.seed),
    }

    splits, lr_models, rows = {}, {}, []
    for name, df in datasets.items():
        train_df, test_df = split(df, args.seed)
        splits[name] = (train_df, test_df)
        print(f"{name}: {len(df)} rows | train {len(train_df)} | test {len(test_df)} | "
              f"pos rate {df['label'].mean():.2f}")

        lr_models[name] = train_lr(train_df, args.seed)
        rows.append({"dataset": name, "model": "LogReg (full test)", **eval_lr(lr_models[name], test_df)})

    # Cross-dataset transfer for LR (train on A, test on B). Labels mean different
    # things (sarcastic vs. humorous), so treat this as a rough domain-shift probe.
    for a in datasets:
        for b in datasets:
            if a != b:
                rows.append({"dataset": f"{a}->{b}", "model": "LogReg (transfer)",
                             **eval_lr(lr_models[a], splits[b][1])})

    if not args.skip_llm:
        if args.llm_backend == "cloudflare":
            llm = ApiLlamaClassifier(args.api_model, workers=args.workers, cache_dir=args.out_dir)
        else:
            llm = LlamaClassifier(load_in_4bit=args.load_in_4bit)
        for name, (_, test_df) in splits.items():
            sub = test_df
            if len(sub) > args.max_llm_samples:
                sub, _ = train_test_split(
                    sub, train_size=args.max_llm_samples, stratify=sub["label"], random_state=args.seed
                )
            sub = sub.reset_index(drop=True)

            # LR on the same subset
            rows.append({"dataset": name, "model": "LogReg (LLM subset)", **eval_lr(lr_models[name], sub)})

            scores = llm.score(sub["text"].tolist(), TASK_INSTRUCTIONS[name], args.batch_size)
            preds = (scores > 0).astype(int)
            rows.append({"dataset": name, "model": llm.label,
                         **compute_metrics(sub["label"].values, preds, scores)})

            pd.DataFrame({"text": sub["text"], "label": sub["label"], "llm_score": scores,
                          "llm_pred": preds}).to_csv(
                os.path.join(args.out_dir, f"llama_preds_{name}{llm.pred_suffix}.csv"), index=False)

    # Merge into existing results so runs with different LLMs accumulate in one table
    # (rows with the same dataset+model are replaced by this run's numbers).
    results = pd.DataFrame(rows)
    results_csv = os.path.join(args.out_dir, "results.csv")
    if os.path.exists(results_csv):
        old = pd.read_csv(results_csv)
        new_keys = set(zip(results["dataset"], results["model"]))
        old = old[[k not in new_keys for k in zip(old["dataset"], old["model"])]]
        results = pd.concat([old, results], ignore_index=True)
    results = sort_results(results)
    results.to_csv(results_csv, index=False)
    with open(os.path.join(args.out_dir, "results.json"), "w") as f:
        json.dump(results.to_dict(orient="records"), f, indent=2, default=float)

    pd.set_option("display.width", 200)
    print("\n", results.round(4).to_string(index=False))


if __name__ == "__main__":
    main()