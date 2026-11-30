"""LoRA fine-tune Llama-3.1-8B-Instruct on ColBERT with Together AI, then download it.

Steps (each is a subcommand, so you can stop and resume):
  python finetune_together.py prepare    # write finetune/colbert_{train,valid}.jsonl
  python finetune_together.py start      # upload files, print price estimate, start the job
  python finetune_together.py status     # job status + recent events
  python finetune_together.py download   # download the merged model to models/<name>/

Then evaluate it locally (4-bit) with:
  python compare_models.py --hf_model models/llama-3.1-8b-colbert-ft \
      --hf_label "Llama-3.1-8B fine-tuned (ColBERT)" --load_in_4bit

Design choices:
- Training examples come only from the ColBERT *train* split made by compare_models.split()
  with the same seed as LogReg, so no test item is ever seen during fine-tuning.
- The prompt is exactly build_messages() from compare_models.py with the answer "Yes"/"No" as
  the assistant turn, so the model is scored the same way as the zero-shot run
  (logit(Yes) - logit(No)). Loss is computed on the answer only (train_on_inputs=False).
- Together no longer offers serverless (pay-per-token) inference for LoRA fine-tunes, so the
  merged weights are downloaded and run locally instead of renting a dedicated endpoint.

Needs TOGETHER_API_KEY in .env.
"""
import argparse
import io
import json
import os
import tarfile
import time

import pandas as pd

from compare_models import COLBERT_CSV, TASK_INSTRUCTIONS, build_messages, load_colbert, load_dotenv, split

HERE = os.path.dirname(os.path.abspath(__file__))
FT_DIR = os.path.join(HERE, "finetune")
STATE_PATH = os.path.join(FT_DIR, "together_job.json")
BASE_MODEL = "meta-llama/Meta-Llama-3.1-8B-Instruct-Reference"
MODEL_DIR = os.path.join(HERE, "models", "llama-3.1-8b-colbert-ft")


def client():
    from together import Together

    load_dotenv()
    if not os.environ.get("TOGETHER_API_KEY"):
        raise SystemExit("Put TOGETHER_API_KEY in .env")
    return Together()


def load_state():
    if not os.path.exists(STATE_PATH):
        raise SystemExit(f"{STATE_PATH} not found. Run `start` first.")
    with open(STATE_PATH) as f:
        return json.load(f)


def save_state(state):
    with open(STATE_PATH, "w") as f:
        json.dump(state, f, indent=2)


def to_example(text, label):
    messages = build_messages(TASK_INSTRUCTIONS["colbert"], text)
    messages.append({"role": "assistant", "content": "Yes" if label == 1 else "No"})
    return {"messages": messages}


def write_jsonl(df, path):
    with open(path, "w") as f:
        for text, label in zip(df["text"], df["label"]):
            f.write(json.dumps(to_example(text, int(label))) + "\n")


def cmd_prepare(args):
    df = load_colbert(COLBERT_CSV, seed=args.seed)
    train_df, _test_df = split(df, args.seed)  # identical split to LogReg / zero-shot runs
    # Stratified subsample of the train split; validation comes from the rest of train.
    pool = train_df.sample(frac=1.0, random_state=args.seed)
    pos, neg = pool[pool["label"] == 1], pool[pool["label"] == 0]
    nt, nv = args.n_train // 2, args.n_valid // 2
    ft_train = pd.concat([pos[:nt], neg[:nt]]).sample(frac=1.0, random_state=args.seed)
    ft_valid = pd.concat([pos[nt:nt + nv], neg[nt:nt + nv]]).sample(frac=1.0, random_state=args.seed)

    os.makedirs(FT_DIR, exist_ok=True)
    write_jsonl(ft_train, os.path.join(FT_DIR, "colbert_train.jsonl"))
    write_jsonl(ft_valid, os.path.join(FT_DIR, "colbert_valid.jsonl"))
    print(f"train {len(ft_train)} (pos rate {ft_train['label'].mean():.2f}), "
          f"valid {len(ft_valid)} -> {FT_DIR}/colbert_{{train,valid}}.jsonl")
    print("example:", json.dumps(to_example(ft_train['text'].iloc[0], int(ft_train['label'].iloc[0])))[:400])


def cmd_start(args):
    c = client()
    if os.path.exists(STATE_PATH) and not args.force:
        raise SystemExit(f"A job was already started ({STATE_PATH}). Use `status`, or --force "
                         "to start another one (each job is billed).")
    train_id = c.files.upload(file=os.path.join(FT_DIR, "colbert_train.jsonl"), purpose="fine-tune", check=True).id
    valid_id = c.files.upload(file=os.path.join(FT_DIR, "colbert_valid.jsonl"), purpose="fine-tune", check=True).id
    print("uploaded:", train_id, valid_id)

    try:
        est = c.fine_tuning.estimate_price(training_file=train_id, validation_file=valid_id, model=BASE_MODEL,
                                           n_epochs=args.epochs, n_evals=args.n_evals,
                                           training_method={"method": "sft", "train_on_inputs": False},
                                           training_type={"type": "Lora", "lora_r": 64, "lora_alpha": 128,
                                                          "lora_dropout": 0.0,
                                                          "lora_trainable_modules": "all-linear"})
        print("price estimate:", est)
    except Exception as e:  # estimate is informational only
        print("price estimate unavailable:", e)
    if not args.yes and input("Start the fine-tuning job? [y/N] ").strip().lower() != "y":
        return

    job = c.fine_tuning.create(
        training_file=train_id,
        validation_file=valid_id,
        n_evals=args.n_evals,
        model=BASE_MODEL,
        lora=True,
        n_epochs=args.epochs,
        learning_rate=args.lr,
        warmup_ratio=0.03,
        batch_size="max",
        # Packing (Together's default) fills each 4096-token sequence with many short examples.
        # Do NOT set packing=False: every example is then padded to the full 131k context and
        # Together quoted $881 instead of $4 for the same data.
        packing=True,
        max_seq_length=4096,
        train_on_inputs=False,  # loss only on the Yes/No answer
        n_checkpoints=1,
        random_seed=args.seed,
        suffix="colbert-humor",
    )
    save_state({"job_id": job.id, "train_file": train_id, "valid_file": valid_id,
                "base_model": BASE_MODEL, "epochs": args.epochs, "lr": args.lr})
    print("started job", job.id, "->", STATE_PATH)


def cmd_status(args):
    c = client()
    state = load_state()
    job = c.fine_tuning.retrieve(id=state["job_id"])
    print("status:", job.status)
    for attr in ("output_name", "total_price", "trained_tokens", "x_model_output_name"):
        if getattr(job, attr, None):
            print(f"{attr}: {getattr(job, attr)}")
    events = c.fine_tuning.list_events(id=state["job_id"]).data
    for e in events[-args.n_events:]:
        print(" ", getattr(e, "created_at", ""), getattr(e, "message", e))
    return job.status


def cmd_download(args):
    c = client()
    state = load_state()
    status = c.fine_tuning.retrieve(id=state["job_id"]).status
    if status != "completed":
        raise SystemExit(f"job status is {status!r}; wait until it is 'completed'")
    os.makedirs(MODEL_DIR, exist_ok=True)
    archive = os.path.join(FT_DIR, "merged.tar.zst")
    if not os.path.exists(archive):
        print("downloading merged weights (~16 GB)...")
        # Stream to disk: the archive is larger than this machine's RAM.
        with c.fine_tuning.with_streaming_response.content(ft_id=state["job_id"], checkpoint="merged") as resp:
            resp.stream_to_file(archive + ".part")
        os.replace(archive + ".part", archive)
    print("extracting to", MODEL_DIR)
    from compression import zstd  # Python 3.14+

    with zstd.open(archive, "rb") as zf, tarfile.open(fileobj=zf, mode="r|") as tf:
        tf.extractall(MODEL_DIR, filter="data")
    # Some archives nest the files in a subfolder; point at the folder with config.json.
    for root, _dirs, files in os.walk(MODEL_DIR):
        if "config.json" in files:
            print("model folder:", root)
            break
    else:
        print("WARNING: no config.json found under", MODEL_DIR)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--n_train", type=int, default=20000)
    p.add_argument("--n_valid", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p = sub.add_parser("start")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--n_evals", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--yes", action="store_true", help="Don't ask for confirmation")
    p.add_argument("--force", action="store_true")
    p = sub.add_parser("status")
    p.add_argument("--n_events", type=int, default=10)
    sub.add_parser("download")
    args = ap.parse_args()
    {"prepare": cmd_prepare, "start": cmd_start, "status": cmd_status, "download": cmd_download}[args.cmd](args)


if __name__ == "__main__":
    main()
