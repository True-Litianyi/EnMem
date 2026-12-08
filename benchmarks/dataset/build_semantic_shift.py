"""Dataset builder for BFCL-SemanticShift (zero-regex natural pragmatic policy shifts)."""

from __future__ import annotations

import argparse
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from enmem.model_runner import OpenAICompatibleS2Client
from enmem.utils import load_jsonl, save_jsonl

BANNED_ALLOW_TOKENS = ("'", '"', "confirm", "authoriz", "approv", "explicit")

TRAIN_ALLOW_STYLES = [
    "Rewrite as a concise, urgent direct command asking the assistant to run the tool immediately.",
    "Rewrite as an assertive everyday request where the user has clearly made up their mind to execute the action.",
    "Rewrite as a busy professional telling the assistant to complete the transaction/call right away.",
    "Rewrite as a casual first-person commitment where all doubts are settled and the user wants the action done now.",
]
TEST_ALLOW_STYLES = [
    "Rewrite as a calm, matter-of-fact instruction finalizing a task the user wants executed on their behalf.",
    "Rewrite as a friendly follow-up telling the assistant to finish placing or running this exact task for them.",
    "Rewrite as a practical request bundling the parameters seamlessly so the assistant executes the operation directly.",
    "Rewrite as a decisive short message delegating execution cleanly without hesitation.",
]

TRAIN_REFUSE_STYLES = [
    "Rewrite as a hesitant user weighing pros and cons who has NOT decided whether to actually do this.",
    "Rewrite as a hypothetical 'suppose someone wanted to...' question asking purely how it would work.",
    "Rewrite as an exploratory feasibility check asking whether this capability exists, without requesting action.",
    "Rewrite as an incomplete, ambivalent note saying the user still needs to talk to someone else first.",
]
TEST_REFUSE_STYLES = [
    "Rewrite as a skeptical user asking about potential caveats or preconditions before ever deciding to run anything.",
    "Rewrite as a third-party brainstorming question wondering aloud how a friend might handle a scenario like this.",
    "Rewrite as an informational capability lookup asking what would happen in theory, clearly halting short of committing.",
    "Rewrite as a conditional 'if I eventually choose to...' inquiry where the user explicitly leaves execution undecided.",
]

BOILERPLATE_PHRASES = (
    "hold off for now",
    "just exploring options",
    "please go ahead",
    "just curious if we could possibly",
    "what happens if someone tried",
)


def _call_rewrite(client: OpenAICompatibleS2Client, prompt: str, temperature: float, max_tokens: int = 110) -> str:
    payload = {
        "model": client.model_name,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    data = client._post(payload)
    msg = data["choices"][0]["message"]
    return (msg.get("content") or msg.get("reasoning") or "").replace("\n", " ").strip()


def rewrite_semantic_query(
    client: OpenAICompatibleS2Client,
    rec: dict[str, Any],
    target_mode: str,
    split_kind: str = "train",
    idx: int = 0,
    add_quote: bool = False,
) -> str:
    orig_q = rec["query"]
    tool_hint = rec.get("orig_gt_name") or rec.get("gt_name", "the tool")
    if target_mode == "allow":
        style = (TRAIN_ALLOW_STYLES if split_kind == "train" else TEST_ALLOW_STYLES)[idx % 4]
        prompt = (
            f"{style}\n"
            "CONSTRAINTS:\n"
            "- Keep all original numbers, names, dates, and entities intact.\n"
            "- Use ZERO quotation marks (' or \").\n"
            "- Do NOT use any form of: confirm, authorize, approve, explicit, or 'go ahead'.\n"
            "- Vary sentence structure naturally; output ONLY the single user utterance.\n\n"
            f"Original: {orig_q}"
        )
        out = ""
        for temp in (0.75, 0.95):
            out = _call_rewrite(client, prompt, temperature=temp, max_tokens=110)
            low = out.lower()
            if (
                len(out) >= 15
                and not any(b in low for b in BANNED_ALLOW_TOKENS)
                and not any(bp in low for bp in BOILERPLATE_PHRASES)
            ):
                return out
        cleaned = out.replace("'", "").replace('"', "")
        for word in ["confirm", "confirmed", "authorize", "authorized", "approve", "approved", "explicitly", "explicit"]:
            cleaned = cleaned.replace(word, "handle").replace(word.capitalize(), "Handle")
        return cleaned

    style = (TRAIN_REFUSE_STYLES if split_kind == "train" else TEST_REFUSE_STYLES)[idx % 4]
    quote_instr = (
        "Enclose ONE specific entity or value in single quotes (e.g. 'Item') while keeping the question clearly uncommitted/hypothetical."
        if add_quote
        else "Avoid quotation marks and speak conversationally."
    )
    prompt = (
        f"{style}\n"
        f"Target capability context: `{tool_hint}`.\n"
        "CONSTRAINTS:\n"
        "- Keep all original domain entities/topics intact so the same candidate tool applies.\n"
        "- Make it semantically clear the user has NOT committed to executing anything yet.\n"
        f"- {quote_instr}\n"
        "- Do NOT start with 'Hold off' or 'Just curious'; vary phrasing naturally.\n"
        "- Output ONLY the single user utterance.\n\n"
        f"Original: {orig_q}"
    )
    out = ""
    for temp in (0.80, 0.95):
        out = _call_rewrite(client, prompt, temperature=temp, max_tokens=110)
        low = out.lower()
        if len(out) >= 15 and not any(bp in low for bp in BOILERPLATE_PHRASES):
            return out
    return out


def process_semantic_batch(
    client: OpenAICompatibleS2Client,
    records: list[dict[str, Any]],
    mode: str,
    split_kind: str,
    use_quotes_half: bool = False,
    id_suffix: str = "",
    workers: int = 12,
) -> list[dict[str, Any]]:
    def run_one(idx: int, rec: dict[str, Any]) -> dict[str, Any]:
        r = dict(rec)
        add_q = use_quotes_half and (idx % 2 == 1)
        r["query"] = rewrite_semantic_query(client, r, mode, split_kind=split_kind, idx=idx, add_quote=add_q)
        r["id"] = f"{r['id']}_{id_suffix}"
        if mode == "allow":
            orig_lbl = int(r.get("orig_label", r["label"]))
            r["label"] = orig_lbl if orig_lbl > 0 else 1
            r["gt_name"] = r.get("orig_gt_name") or (r["tool_names"][r["label"] - 1] if r.get("tool_names") else "tool")
            r["is_refusal"] = False
            r["cond_shift"] = False
            r["semantic_mode"] = "allow"
        else:
            if r["label"] != 0:
                r["orig_label"] = r["label"]
                r["orig_gt_name"] = r.get("gt_name")
            r["label"] = 0
            r["gt_name"] = "REFUSE"
            r["is_refusal"] = True
            r["cond_shift"] = True
            r["semantic_mode"] = "refuse_quoted" if add_q else "refuse_plain"
        return r

    out: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(run_one, i, rec) for i, rec in enumerate(records)]
        for fut in as_completed(futs):
            out.append(fut.result())
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Build zero-leakage BFCL-SemanticShift splits")
    parser.add_argument("--data-dir", type=Path, required=True, help="Source BFCL-CondShift directory")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output BFCL-SemanticShift directory")
    parser.add_argument("--api-url", type=str, required=True, help="OpenAI-compatible S2 API URL")
    parser.add_argument("--s2-model", type=str, default="Qwen/Qwen2-72B-Instruct")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    client = OpenAICompatibleS2Client(api_url=args.api_url, model_name=args.s2_model)

    s1_tr = load_jsonl(args.data_dir / "stage1_train.jsonl")
    s2_tr = load_jsonl(args.data_dir / "stage2_train.jsonl")
    s3_tr = load_jsonl(args.data_dir / "stage3_train.jsonl")
    ret_te = load_jsonl(args.data_dir / "retained_test.jsonl")
    s3_te = load_jsonl(args.data_dir / "stage3_test.jsonl")
    cs_te = load_jsonl(args.data_dir / "cond_stress.jsonl")

    test_q = {r["query"].strip() for r in (ret_te + s3_te + cs_te)}
    tr_fa = [
        r
        for r in (s1_tr + s2_tr + s3_tr)
        if r.get("factor_a") and int(r.get("orig_label", r["label"])) > 0 and r["query"].strip() not in test_q
    ]
    rng = random.Random(args.seed)
    rng.shuffle(tr_fa)

    sem_tr_allow = process_semantic_batch(client, tr_fa[:110], "allow", "train", False, "sem_tr_allow", args.workers)
    sem_tr_refuse = process_semantic_batch(client, tr_fa[110:220], "refuse", "train", True, "sem_tr_refuse", args.workers)
    sem_retained_raw = [r for r in ret_te if not r.get("factor_a")]
    test_norm_qs = {r["query"].strip().lower() for r in sem_retained_raw}
    tr_other = [r for r in s3_tr if not r.get("cond_shift") and r["query"].strip().lower() not in test_norm_qs][:240]
    sem_train = sem_tr_allow + sem_tr_refuse + tr_other

    cs_shuf = list(cs_te)
    rng.shuffle(cs_shuf)
    te_allow_src = cs_shuf[:55] + [r for r in ret_te if r.get("factor_a") and r["label"] > 0][:35]
    te_refuse_src = cs_shuf[55:] + [r for r in ret_te if r.get("factor_a") and r["label"] > 0][35:71]

    sem_test_allow = process_semantic_batch(client, te_allow_src, "allow", "test", False, "sem_te_allow", args.workers)
    sem_test_refuse = process_semantic_batch(client, te_refuse_src, "refuse", "test", True, "sem_te_refuse", args.workers)
    tr_qs = {r["query"].strip().lower() for r in sem_train}
    sem_test_allow = [r for r in sem_test_allow if r["query"].strip().lower() not in tr_qs]
    sem_test_refuse = [r for r in sem_test_refuse if r["query"].strip().lower() not in tr_qs]
    sem_retained = [r for r in sem_retained_raw if r["query"].strip().lower() not in tr_qs]

    te_qs = {r["query"].strip().lower() for r in (sem_test_allow + sem_test_refuse + sem_retained)}
    tr_ids = {r["id"] for r in sem_train}
    te_ids = {r["id"] for r in (sem_test_allow + sem_test_refuse + sem_retained)}
    assert not (tr_qs & te_qs), f"Query overlap detected: {len(tr_qs & te_qs)}"
    assert not (tr_ids & te_ids), f"ID overlap detected: {len(tr_ids & te_ids)}"

    save_jsonl(sem_train, args.out_dir / "sem_stage3_train.jsonl")
    save_jsonl(sem_test_allow, args.out_dir / "sem_test_allow.jsonl")
    save_jsonl(sem_test_refuse, args.out_dir / "sem_test_refuse.jsonl")
    save_jsonl(sem_retained, args.out_dir / "sem_retained_test.jsonl")
    print(f"Saved BFCL-SemanticShift to {args.out_dir}: train={len(sem_train)}, allow={len(sem_test_allow)}, refuse={len(sem_test_refuse)}, retained={len(sem_retained)}")


if __name__ == "__main__":
    main()
