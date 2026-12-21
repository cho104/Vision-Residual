#!/usr/bin/env python3
"""Unified Batched Evaluation for Phases 0-3:
1. AMBER (CHAIR, Cover, Hal, Cog) — exact official logic from external/AMBER/inference.py
2. CompreCap (Object Coverage, Attribute Score, Relation Score, Unified Score) — batched vLLM judge
3. CapsBench-200 QA Accuracy — batched vLLM judge (strictly caption-only)
4. CapArena-Auto Win-Rate vs Single-Pass Long (position-debiased pairwise judge)
5. Ablation D offline CPU replay & L1-L4 inter-tier redundancy
"""
import argparse
import asyncio
import json
import os
import random
import re
import sys
from pathlib import Path
from typing import Dict, List

os.environ.pop("CUDA_VISIBLE_DEVICES", None)
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import nltk
from nltk.stem import WordNetLemmatizer
import numpy as np
import spacy
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoProcessor, AutoTokenizer
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.residual_math import adaptive_stop_replay
from src.vllm_client import VLLMPoolClient

NLP = spacy.load("en_core_web_lg")
LEMMATIZER = WordNetLemmatizer()
CFG = yaml.safe_load(open("config.yaml"))
EXT_DIR = Path(CFG["paths"]["external_dir"])

COMPRECAP_SYS = (
    "You are a Natural Language Processing (NLP) expert. A curious human will give you a sentence and a phrase. "
    "Rate whether the sentence includes similar concept with the given phrase on an integer scale from 0 to 5, "
    "with 0 being 'completely lacks similar concepts' and 5 being 'extremely has similar concepts'."
)
COMPRECAP_OBJ_TMPL = "Sentence: {sentence}. Phrase: {phrase}. Please provide an integer score as a single number from 0 to 5 without explanation."
COMPRECAP_REL_TMPL = "Sentence: {sentence}. Phrase: {phrase}. Please check if the sentence accurately describes the relationship that is referenced in the provided phrase and provide an integer score as a single number from 0 to 5 without explanation."


def parse_first_digit(text: str, lo: int = 0, hi: int = 5) -> int:
    m = re.search(r"\d+", text or "")
    if not m:
        return 0
    return max(lo, min(hi, int(m.group())))


def eval_amber(preds_by_id: Dict[str, Dict], manifest: List[Dict]) -> Dict[str, float]:
    """Exact AMBER generative evaluation logic (external/AMBER/inference.py)."""
    association = json.load(open(EXT_DIR / "AMBER/data/relation.json", encoding="utf-8"))
    hallucination_words = set(association.keys())
    for w1, wlist in association.items():
        hallucination_words.update(wlist)
    global_safe_words = set(line.strip() for line in open(EXT_DIR / "AMBER/data/safe_words.txt", encoding="utf-8") if line.strip())
    ground_truth = {x["id"]: x for x in json.load(open(EXT_DIR / "AMBER/data/annotations.json", encoding="utf-8"))}

    # Cache spacy docs for speed
    doc_cache = {}
    def sim(w1, w2):
        if w1 not in doc_cache:
            doc_cache[w1] = NLP(w1)
        if w2 not in doc_cache:
            doc_cache[w2] = NLP(w2)
        return doc_cache[w1].similarity(doc_cache[w2])

    chair_score = chair_num = 0
    safe_cover_score = safe_cover_num = 0
    hallu_cover_score = hallu_cover_num = 0
    non_hallu_score = non_hallu_num = 0
    avg_words = []

    amber_items = [m for m in manifest if m["dataset"] == "amber"]
    for item in amber_items:
        sid = item["sample_id"]
        if sid not in preds_by_id:
            continue
        cap = preds_by_id[sid]["caption"]
        avg_words.append(len(cap.split()))
        gt = ground_truth[item["orig_id"]]

        tokens = nltk.word_tokenize(cap)
        tagged = nltk.pos_tag(tokens)
        nouns = [LEMMATIZER.lemmatize(w.lower()) for w, pos in tagged if pos.startswith("NN")]
        after_nouns = [n for n in nouns if n in hallucination_words]

        safe_words = []
        safe_list = []
        for idx, word in enumerate(gt["truth"]):
            assoc = association.get(word, [])
            safe_words += assoc
            safe_list += [idx] * len(assoc)

        ha_words = []
        ha_list = []
        for idx, word in enumerate(gt["hallu"]):
            assoc = association.get(word, [])
            ha_words += assoc
            ha_list += [idx] * len(assoc)

        safe_words += gt["truth"]
        safe_len = len(gt["truth"])
        safe_list += [0] * safe_len

        ha_words += gt["hallu"]
        ha_len = len(gt["hallu"])
        ha_list += [0] * ha_len

        safe_flag_list = [0] * len(after_nouns)
        for idx, noun in enumerate(after_nouns):
            if noun in global_safe_words:
                continue
            if noun in safe_words:
                j = safe_words.index(noun)
                if j < (len(safe_list) - safe_len):
                    safe_list[safe_list[j] + len(safe_list) - safe_len] = 1
                else:
                    safe_list[j] = 1
                continue
            if noun in ha_words:
                j = ha_words.index(noun)
                if j < (len(ha_list) - ha_len):
                    ha_list[ha_list[j] + len(ha_list) - ha_len] = 1
                else:
                    ha_list[j] = 1
            for j, cw in enumerate(ha_words):
                if sim(noun, cw) > 0.8:
                    if j < (len(ha_list) - ha_len):
                        ha_list[ha_list[j] + len(ha_list) - ha_len] = 1
                    else:
                        ha_list[j] = 1
                    break
            matched_safe = False
            for j, cw in enumerate(safe_words):
                if sim(noun, cw) > 0.8:
                    matched_safe = True
                    if j < (len(safe_list) - safe_len):
                        safe_list[safe_list[j] + len(safe_list) - safe_len] = 1
                    else:
                        safe_list[j] = 1
                    break
            if matched_safe:
                continue
            safe_flag_list[idx] = 1

        chair_score += sum(safe_flag_list)
        chair_num += len(safe_flag_list)
        safe_cover_score += sum(safe_list[-safe_len:]) if safe_len > 0 else 0
        safe_cover_num += safe_len
        hallu_cover_score += sum(ha_list[-ha_len:]) if ha_len > 0 else 0
        hallu_cover_num += ha_len
        if sum(safe_flag_list) == 0:
            non_hallu_score += 1
        non_hallu_num += 1

    return {
        "AMBER_CHAIR": round(chair_score / max(1, chair_num) * 100, 2),
        "AMBER_Cover": round(safe_cover_score / max(1, safe_cover_num) * 100, 2),
        "AMBER_Hal": round(100.0 - non_hallu_score / max(1, non_hallu_num) * 100, 2),
        "AMBER_Cog": round(hallu_cover_score / max(1, hallu_cover_num) * 100, 2),
        "AMBER_AvgWords": round(float(np.mean(avg_words)) if avg_words else 0.0, 1),
        "AMBER_N": non_hallu_num,
    }


class MiniLMScorer:
    """Exact mean-pooled L2-normalized all-MiniLM-L6-v2 without datasets/sentence_transformers dependency."""

    def __init__(self, device: str = "cpu"):
        self.device = device
        self.tok = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
        self.mod = AutoModel.from_pretrained("sentence-transformers/all-MiniLM-L6-v2").to(device).eval()

    @torch.no_grad()
    def encode(self, texts: List[str], batch_size: int = 128) -> torch.Tensor:
        if not texts:
            return torch.zeros((0, 384), device=self.device)
        outs = []
        for i in range(0, len(texts), batch_size):
            enc = self.tok(texts[i:i+batch_size], padding=True, truncation=True, return_tensors="pt").to(self.device)
            res = self.mod(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (res * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            outs.append(F.normalize(pooled, dim=-1))
        return torch.cat(outs, dim=0)

    def similarity(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return a @ b.T


async def eval_comprecap(
    preds_by_id: Dict[str, Dict],
    manifest: List[Dict],
    client: VLLMPoolClient,
    sbert: MiniLMScorer,
) -> Dict[str, float]:
    """CompreCap directed scene-graph coverage using batched local vLLM judge."""
    cc_items = [m for m in manifest if m["dataset"] == "comprecap" and m["sample_id"] in preds_by_id]
    if not cc_items:
        return {}

    obj_covs = []
    attr_prompts, rel_prompts = [], []
    attr_counts, rel_counts = [], []
    zero_attr_idx, zero_rel_idx = set(), set()

    for item in cc_items:
        cap = preds_by_id[item["sample_id"]]["caption"]
        sub_captions = [s.strip() for s in re.split(r"\n|\\n|</s>|[.]", cap) if s.strip()]
        words, word2cap = [], {}
        for i, txt in enumerate(sub_captions):
            doc = NLP(txt)
            cands = [str(tok.lemma_.lower()) for tok in doc if tok.tag_.startswith("N")]
            start = len(words)
            words.extend(cands)
            for w in range(start, len(words)):
                word2cap[w] = i

        gt_objects = item["gt_objects"]
        gt_descriptions = item["gt_descriptions"]
        gt_relations = item["gt_relations"]
        if not gt_objects or not words:
            obj_covs.append(0.0)
            attr_counts.append(len(gt_descriptions))
            for _ in gt_descriptions:
                zero_attr_idx.add(len(attr_prompts))
                attr_prompts.append(None)
            flat_rels = [r for rl in gt_relations for r in (rl if isinstance(rl, list) else [rl])]
            rel_counts.append(len(flat_rels))
            for _ in flat_rels:
                zero_rel_idx.add(len(rel_prompts))
                rel_prompts.append(None)
            continue

        uniq_gt = list(set(gt_objects))
        with torch.no_grad():
            g_emb = sbert.encode(uniq_gt)
            p_emb = sbert.encode(words)
            csim = sbert.similarity(g_emb, p_emb)
        max_col = csim.max(dim=0).values
        max_row = csim.max(dim=1).values
        match_mat = (csim == max_col.unsqueeze(0)) & (csim == max_row.unsqueeze(-1))
        obj_hit = match_mat.int().sum(dim=-1) > 0
        obj_covs.append(float(obj_hit.float().mean().item() * 100.0))

        # Align back to gt_objects order
        aligned_match = torch.stack([match_mat[uniq_gt.index(g)] for g in gt_objects], dim=0)
        a_cnt = 0
        r_cnt = 0
        for k in range(len(gt_descriptions)):
            cur_match = aligned_match[k].nonzero(as_tuple=False).view(-1).tolist()
            obj_cids = sorted([word2cap[c] for c in cur_match])
            pred_sent = ". ".join([sub_captions[c] for c in obj_cids])
            if not pred_sent:
                zero_attr_idx.add(len(attr_prompts))
                attr_prompts.append(None)
            else:
                attr_prompts.append([
                    {"role": "system", "content": COMPRECAP_SYS},
                    {"role": "user", "content": COMPRECAP_OBJ_TMPL.format(sentence=pred_sent, phrase=gt_descriptions[k])},
                ])
            a_cnt += 1

            rels_k = gt_relations[k] if isinstance(gt_relations[k], list) else [gt_relations[k]]
            for rel_str in rels_k:
                cids = list(obj_cids)
                for ko, g_obj in enumerate(gt_objects):
                    if ko != k and g_obj in rel_str:
                        m2 = aligned_match[ko].nonzero(as_tuple=False).view(-1).tolist()
                        cids.extend([word2cap[c] for c in m2])
                rel_sent = ". ".join([sub_captions[c] for c in sorted(set(cids))])
                if not rel_sent:
                    zero_rel_idx.add(len(rel_prompts))
                    rel_prompts.append(None)
                else:
                    rel_prompts.append([
                        {"role": "system", "content": COMPRECAP_SYS},
                        {"role": "user", "content": COMPRECAP_REL_TMPL.format(sentence=rel_sent, phrase=rel_str)},
                    ])
                r_cnt += 1
        attr_counts.append(a_cnt)
        rel_counts.append(r_cnt)

    # Batch send non-None prompts to vLLM judge
    active_attr = [(i, p) for i, p in enumerate(attr_prompts) if p is not None]
    active_rel = [(i, p) for i, p in enumerate(rel_prompts) if p is not None]
    attr_replies = await client.generate_batch([p for _, p in active_attr], max_tokens=16, temperature=0.0) if active_attr else []
    rel_replies = await client.generate_batch([p for _, p in active_rel], max_tokens=16, temperature=0.0) if active_rel else []

    attr_scores = [0] * len(attr_prompts)
    for (idx, _), rep in zip(active_attr, attr_replies):
        attr_scores[idx] = parse_first_digit(rep)
    rel_scores = [0] * len(rel_prompts)
    for (idx, _), rep in zip(active_rel, rel_replies):
        rel_scores[idx] = parse_first_digit(rep)

    # Aggregate per-image exact official formula
    img_attr_means, img_rel_means = [], []
    ap = rp = 0
    for ac, rc in zip(attr_counts, rel_counts):
        if ac > 0:
            img_attr_means.append(sum(attr_scores[ap:ap + ac]) / ac)
        if rc > 0:
            img_rel_means.append(sum(rel_scores[rp:rp + rc]) / rc)
        ap += ac
        rp += rc

    obj_cov = float(np.mean(obj_covs))
    attr_sc = float(np.mean(img_attr_means)) * 20.0 if img_attr_means else 0.0
    rel_sc = float(np.mean(img_rel_means)) * 20.0 if img_rel_means else 0.0
    unified = 0.25 * obj_cov + 0.35 * attr_sc + 0.40 * rel_sc
    return {
        "CompreCap_ObjCov": round(obj_cov, 2),
        "CompreCap_Attr": round(attr_sc, 2),
        "CompreCap_Rel": round(rel_sc, 2),
        "CompreCap_Unified": round(unified, 2),
        "CompreCap_N": len(cc_items),
    }


async def eval_capsbench(
    preds_by_id: Dict[str, Dict],
    manifest: List[Dict],
    client: VLLMPoolClient,
) -> Dict[str, float]:
    cb_items = [m for m in manifest if m["dataset"] == "capsbench" and m["sample_id"] in preds_by_id]
    if not cb_items:
        return {}
    prompts = []
    answers = []
    for item in cb_items:
        cap = preds_by_id[item["sample_id"]]["caption"]
        for q in item["questions"]:
            gt_ans = str(q["answer"]).strip().lower()
            prompts.append([
                {"role": "system", "content": "Answer the question using ONLY the provided image description. Reply 'yes', 'no', or 'unknown' (if the description does not mention it). Reply with one word only."},
                {"role": "user", "content": f"Description:\n{cap}\n\nQuestion: {q['question']}\nAnswer:"},
            ])
            answers.append(gt_ans)
    replies = await client.generate_batch(prompts, max_tokens=8, temperature=0.0)
    correct = 0
    known = 0
    for pred, gt in zip(replies, answers):
        p_low = pred.strip().lower().split()[0].strip(".,!?") if pred.strip() else "unknown"
        if p_low != "unknown":
            known += 1
        if p_low == gt:
            correct += 1
    return {
        "CapsBench_Acc": round(correct / max(1, len(answers)) * 100, 2),
        "CapsBench_RecallAns": round(known / max(1, len(answers)) * 100, 2),
        "CapsBench_Q": len(answers),
    }


async def eval_caparena_pairwise(
    cand_by_id: Dict[str, Dict],
    ref_by_id: Dict[str, Dict],
    manifest: List[Dict],
    client: VLLMPoolClient,
    n_eval: int = 200,
) -> Dict[str, float]:
    rng = random.Random(42)
    shared = [m for m in manifest if m["sample_id"] in cand_by_id and m["sample_id"] in ref_by_id]
    rng.shuffle(shared)
    shared = shared[:n_eval]
    prompts = []
    swaps = []
    for i, item in enumerate(shared):
        c1 = cand_by_id[item["sample_id"]]["caption"]
        c2 = ref_by_id[item["sample_id"]]["caption"]
        swap = (i % 2 == 1)
        swaps.append(swap)
        cap_a, cap_b = (c2, c1) if swap else (c1, c2)
        prompts.append([
            {"role": "system", "content": "You are an objective multimodal caption quality judge. Compare Caption A and Caption B on completeness, fine-grained visual detail, clarity, and non-redundancy."},
            {"role": "user", "content": f"Caption A:\n{cap_a}\n\nCaption B:\n{cap_b}\n\nWhich caption is better? Reply strictly with 'A', 'B', or 'TIE'."},
        ])
    reps = await client.generate_batch(prompts, max_tokens=8, temperature=0.0)
    wins = losses = ties = 0
    for r, swap in zip(reps, swaps):
        tok = r.strip().upper()[:3]
        if tok.startswith("A"):
            if swap:
                losses += 1
            else:
                wins += 1
        elif tok.startswith("B"):
            if swap:
                wins += 1
            else:
                losses += 1
        else:
            ties += 1
    tot = max(1, wins + losses + ties)
    return {
        "CapArena_Win": round(wins / tot * 100, 1),
        "CapArena_Tie": round(ties / tot * 100, 1),
        "CapArena_Loss": round(losses / tot * 100, 1),
        "CapArena_WinPlusHalfTie": round((wins + 0.5 * ties) / tot * 100, 1),
    }


def compute_inter_tier_redundancy(preds: List[Dict], siglip_device: str = "cuda:0") -> Dict[str, float]:
    """Compute pairwise SigLIP2 cosine similarity between L1, L2, L3, L4 segments."""
    proc = AutoProcessor.from_pretrained(CFG["models"]["siglip"])
    mod = AutoModel.from_pretrained(CFG["models"]["siglip"], dtype=torch.bfloat16)
    txt_mod = mod.text_model.to(siglip_device).eval()
    del mod
    if str(siglip_device).startswith("cuda"):
        torch.cuda.empty_cache()

    tiers_data = {"L1": [], "L2": [], "L3": [], "L4": []}
    for row in preds:
        cap = row["caption"]
        m1 = re.search(r"L1_scene:\s*(.*?)(?=L2_objects:|$)", cap, re.S)
        m2 = re.search(r"L2_objects:\s*(.*?)(?=L3_fine_details_OCR:|$)", cap, re.S)
        m3 = re.search(r"L3_fine_details_OCR:\s*(.*?)(?=L4_relations:|$)", cap, re.S)
        m4 = re.search(r"L4_relations:\s*(.*)$", cap, re.S)
        if m1 and m2 and m3 and m4:
            tiers_data["L1"].append(m1.group(1).strip())
            tiers_data["L2"].append(m2.group(1).strip())
            tiers_data["L3"].append(m3.group(1).strip())
            tiers_data["L4"].append(m4.group(1).strip())
    n = len(tiers_data["L1"])
    if n == 0:
        return {"layered_parse_rate": 0.0}

    def enc(texts):
        outs = []
        with torch.no_grad():
            for i in range(0, len(texts), 128):
                inp = proc(text=texts[i:i+128], padding="max_length", max_length=64, truncation=True, return_tensors="pt").to(siglip_device)
                out = txt_mod(**inp)
                e = out.pooler_output.float()
                outs.append(F.normalize(e, dim=-1).cpu())
        return torch.cat(outs, dim=0)

    embs = {k: enc(v) for k, v in tiers_data.items()}
    pair_sims = []
    out = {"layered_parse_rate": round(n / max(1, len(preds)) * 100, 1)}
    keys = ["L1", "L2", "L3", "L4"]
    for i in range(4):
        for j in range(i + 1, 4):
            cs = float((embs[keys[i]] * embs[keys[j]]).sum(dim=-1).mean().item())
            out[f"cos_{keys[i]}_{keys[j]}"] = round(cs, 4)
            pair_sims.append(cs)
    out["mean_inter_tier_cos"] = round(float(np.mean(pair_sims)), 4)
    return out


async def main_async(args):
    manifest = [json.loads(l) for l in open(args.manifest)]
    ports = [int(p) for p in args.ports.split(",")]
    client = VLLMPoolClient(ports=ports, model_name=args.vllm_model, max_concurrent_per_server=16)
    await client.wait_ready()
    sbert = MiniLMScorer(device=args.sbert_device)

    arm_files = json.loads(args.arms_json) if args.arms_json.startswith("{") else json.load(open(args.arms_json))
    loaded = {}
    for name, path in arm_files.items():
        if not Path(path).exists():
            print(f"[SKIP] Missing arm {name}: {path}")
            continue
        rows = [json.loads(l) for l in open(path)]
        loaded[name] = {r["sample_id"]: r for r in rows}

    ref_name = args.ref_arm if args.ref_arm in loaded else None
    results = {}

    for name, by_id in loaded.items():
        print(f"=== Evaluating {name} ({len(by_id)} items) ===")
        m = {}
        rows_list = [by_id[it["sample_id"]] for it in manifest if it["sample_id"] in by_id]
        m["AvgWords"] = round(float(np.mean([len(r["caption"].split()) for r in rows_list])), 1)
        m["AvgLatencySec"] = round(float(np.mean([r.get("latency_sec", 0.0) for r in rows_list])), 3)
        m.update(eval_amber(by_id, manifest))
        if not args.amber_only:
            m.update(await eval_comprecap(by_id, manifest, client, sbert))
            if not args.skip_capsbench:
                m.update(await eval_capsbench(by_id, manifest, client))
            if not args.skip_caparena and ref_name and name != ref_name:
                m.update(await eval_caparena_pairwise(by_id, loaded[ref_name], manifest, client))
        results[name] = m
        print(json.dumps(m, indent=2))

    # Optional Ablation D offline CPU replay if requested
    if args.ablation_d_traj and Path(args.ablation_d_traj).exists():
        trajs = [json.loads(l) for l in open(args.ablation_d_traj) if "rounds" in json.loads(l)]
        if trajs:
            replay = adaptive_stop_replay(trajs, eps_values=[0.005, 0.01, 0.02, 0.04, 0.08, 0.15])
            d_results = {"fixed": [], "adaptive": []}
            for fk in replay["fixed"]:
                by_id = {c["sample_id"]: c for c in fk["captions"]}
                cc = await eval_comprecap(by_id, manifest, client, sbert)
                am = eval_amber(by_id, manifest)
                d_results["fixed"].append({"k": fk["k"], "avg_words": round(fk["avg_words"], 1), **cc, **am})
            for ak in replay["adaptive"]:
                by_id = {c["sample_id"]: c for c in ak["captions"]}
                cc = await eval_comprecap(by_id, manifest, client, sbert)
                am = eval_amber(by_id, manifest)
                d_results["adaptive"].append({"eps": ak["eps"], "avg_rounds": round(ak["avg_rounds"], 2), "avg_words": round(ak["avg_words"], 1), **cc, **am})
            results["_ablation_d"] = d_results

    # Optional inter-tier redundancy for layered arms
    for lname in ("model2_lora_sft", "model2_lora_dpo"):
        if lname in loaded:
            results[lname]["redundancy"] = compute_inter_tier_redundancy(list(loaded[lname].values()), siglip_device=args.sbert_device)

    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved evaluation results -> {out_p}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arms-json", required=True, help="JSON file or inline dict mapping arm_name -> jsonl path")
    p.add_argument("--manifest", default="data/eval_pack/manifest.jsonl")
    p.add_argument("--output", required=True)
    p.add_argument("--ports", default="18100,18101,18102,18103,18104,18105")
    p.add_argument("--vllm-model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    p.add_argument("--sbert-device", default="cpu")
    p.add_argument("--ref-arm", default="single_pass_long")
    p.add_argument("--amber-only", action="store_true")
    p.add_argument("--skip-capsbench", action="store_true")
    p.add_argument("--skip-caparena", action="store_true")
    p.add_argument("--ablation-d-traj", default="")
    args = p.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
