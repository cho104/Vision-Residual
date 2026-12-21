# Closing the Visual Residual

PNU Multimodal Deep Learning · Fall 2026

Can a captioning model recover missed visual information by inspecting selected regions? Can a faithful description eventually specify enough detail for a separate generator to reconstruct the same scene? Phases 0–3 test the captioning question. A small reconstruction pilot tests how much adding one correct fact changes generated images.

## What was implemented

1. Extract FastSAM-s proposals, DINOv2-Large saliency, and SigLIP2 image and region embeddings.
2. Produce an initial caption with Qwen2.5-VL-7B-Instruct. Rank regions using a saliency-weighted projection residual or a learned cross-attention selector.
3. Ask the captioner to inspect the original image and up to two selected crops. A SigLIP2-based heuristic flags unsupported sentences for review. The editor can propose additions and removals.
4. Select from the saved rounds using relative residual change. A separate rank-16 LoRA student learns to produce four layers in one pass covering the scene, objects, fine detail and OCR, and relations.

For normalized region embedding $v_i$, saliency $s_i$, and an orthonormal basis $U$ for the span of the current caption's sentence embeddings, the analytic score is $s_i\lVert (I-UU^\top)v_i\rVert_2$. The engine recomputes this score from the original embedding. The captioner still sees real image crops. The learned selector was trained on masked DOCCI sentences using labels that combine text matching and a saliency threshold.

[Pipeline diagram](outputs/visuals/figure1_pipeline.png) · [Configuration](config.yaml) · [Experimental report](202555439_ChiohLee.pdf) · [Saved aggregate scores](outputs/metrics/all_metrics.json)

## Results

Main split: 200 CompreCap and 150 AMBER images. Unified combines object, attribute, and relation completeness. CHAIR is the fraction of evaluated object mentions flagged as hallucinated. Hal is the percentage of images with at least one flagged mention. Cover measures annotated object coverage.

| Method | Words | CC Unified ↑ | CHAIR ↓ | Cover ↑ | Hal ↓ | s/image |
|---|---:|---:|---:|---:|---:|---:|
| Single-pass long | 148.2 | 58.71 | 6.61 | 72.13 | 50.00 | 0.182 |
| Analytic residual | 153.4 | 58.41 | 6.91 | 72.25 | 50.67 | 0.998 |
| Learned residual | 154.6 | 58.62 | 7.15 | 72.71 | 50.67 | 0.533 |
| No textual guard | 165.0 | 58.87 | 7.19 | 73.17 | 50.00 | 0.512 |
| Box overlay | 160.3 | 58.63 | 9.17 | 73.05 | 58.00 | 0.648 |
| Distilled LoRA | 75.5 | 48.99 | 5.77 | 60.09 | 30.00 | 0.481 |

Neither closed-loop method improved Unified over the strong single-pass baseline. The learned arm's CHAIR difference was +0.54 points with an exploratory paired 95% bootstrap interval of −0.16 to +1.28 points. Its Hal difference corresponds to one image. CompreCap per-image judge scores were unavailable for an equivalent interval. The seconds-per-image figures measure batch wall time divided by image count, omit offline feature extraction, and span different execution paths. The RICO/SDXL-Turbo anchor uses only 30 CompreCap and 20 AMBER images. The earlier raw-grid and blind baselines begin with about 66 words versus 148 for the later analytic run and differ in refinement settings. The box overlay also changes the editing prompt. These comparisons have limited causal interpretation.

### What the diagnostics showed

- **Saliency dominated analytic selection.** Pure DINOv2 saliency with the same spatial filter reproduced 343/350 initial analytic crop sets. The learned selector agreed on only 48/350. Different crops did little for the final benchmark under the tested editor and selection rules.
- **The proxy labels make AUROC easy to inflate.** Saliency alone scored 0.9932 AUROC against 0.9963 for the learned predictor. Average precision improved from 0.385 to 0.720. Top-two recall was 94.44% for both on the 45 validation images with positives. The split had only 63 positive regions out of 6,777, with positivity partly defined by saliency.
- **Lower residual did not predict better captions.** Fixed analytic rounds lengthened captions from 147.9 to 188.2 words while Unified fell from 58.37 to 57.52. The analytic and learned procedures returned the initial draft on 287/350 and 292/350 images. The current implementation generates every round before making that choice. See the [stopping replay](outputs/visuals/figure3_rate_distortion.png).
- **SigLIP2 was a weak factuality gate under the chosen threshold.** The heuristic flagged 60.6% of annotated true object descriptions in scenes with 3–6 annotations and 67.0% in scenes with 7–10. These are flags rather than final deletions. Object count is an observational proxy and entangles scene complexity, resolution, and crop coverage. Long captions are split into sentences before encoding, so crowded scenes and multi-fact sentences are separate hypotheses.
- **Projection was locally sensitive in a controlled test.** On 200 CompreCap images, dropping an annotated description made the largest residual increase land on the SigLIP2-best crop for that description 45.1% of the time. Dropping an unrelated sentence gave 9.8%, compared with 10.7% random expectation. SigLIP2 supplied the crop reference as well as the features, so this is an internal diagnostic.
- **The student learned compressed targets.** Reformatting reduced teacher captions from 176.4 to 88.0 words on average before training. The student then generated 75.5 words. Its lower Hal came with substantially lower coverage and completeness. A base model with the same format and length budget would help isolate the effect of distillation. Inter-layer cosine alone cannot distinguish duplicate facts from coherent references to the same object.

### Reconstruction pilot

The [speed–quality plot](outputs/visuals/figure2_speed_vs_quality.png) summarizes the original captioning experiments. Reconstruction uses a different outcome. It asks whether the same text can communicate an image property to a generator that receives only the prompt.


Six CompreCap photos, two matched seeds per image, and three caption conditions produced 36 SDXL-Turbo renders at 512 × 512 with four denoising steps. Captions were hand-written. The conditions were a base caption, the same caption with a verified missing fact appended, and the same caption with a similarly short unrelated true detail appended. A manual review scored the target fact and a property already specified in the base caption, with the conditions shuffled for review.

| Condition | Target matches | Existing property matches | Both |
|---|---:|---:|---:|
| Base | 2/12 | 7/12 | 2/12 |
| Add missing fact | 3/12 | 6/12 | 2/12 |
| Add unrelated true detail | 2/12 | 6/12 | 2/12 |

The only added target success restored the red hydrant while losing the dog's sniffing pose. One bike-rack prompt produced a free-standing bicycle. A red-table prompt moved the color to the tiles. Zebra orientation stayed the same across conditions for each seed and changed with the seed. This single-model pilot motivates separate scores for the requested change and preservation of the scene. See [prompts](outputs/reconstruction_pilot/prompts.json), [per-render scores](outputs/reconstruction_pilot/scores.csv), and [the rendering script](outputs/reconstruction_pilot/run.py).

## Where to take it next

- **Preserve visual context while tracking which facts the caption entails.** Orthogonal projection removes any part of a missing detail aligned with an already described concept. Projecting out “car” can attenuate information needed to identify its model or paint. Residual energy also shrinks mechanically as the sentence span grows, including when the added text is irrelevant. Keep original global and local image evidence available and maintain a separate record of expressed facts. Test a preserved context stream, regularized projection, and direct fact coverage using the same initial captions.
- **Test locality before training another selector.** Compare random crops, saliency, equal-rank unrelated subspaces, the analytic residual, and oracle regions. Use held-out object, attribute, and relation omissions with independent localization. Where matched data allow it, vary object size and scene density independently. Compare full-image views, local crops, higher resolution, and shifts of the patch grid at equal compute. Inspect intermediate spatial features or residual affinity clusters separately from text compatibility. Use paired hard negatives and separate visual localization from semantic verification.
- **Measure reconstruction from the text alone.** Keep the target image intact. Compare regenerated images to it along separate axes for objects, layout, pose, attributes, lighting, and OCR. Match objects for appearance comparisons while keeping displacement as a separate error. Use rubric-based checks and relevant local visual features alongside perceptual similarity.
- **Separate what is missing from what the model fails to render.** Compare the base caption, a targeted addition, and isolated versus full-context oracle descriptions. Evaluate multiple seeds and generators to distinguish unstable outputs from shared rendering failures. Preserve already correct scene properties when accepting a caption change.
- **Test portability and description cost.** Compare prose and structured scene descriptions at matched budgets, then evaluate the same description on held-out generators. Test identical prompt strings and model-specific formatting that sees only the shared specification. Measure reconstruction improvement per token and compare coarse layout instructions with fine details. This gives an operational meaning to “image minus text ≈ 0” at a stated perceptual tolerance and decoder family. Exact arbitrary pixel recovery would need substantially more information than ordinary captions generally convey.

### Experiments that would distinguish the failure modes

| Question | Controlled experiment | Readout |
|---|---|---|
| Does projection suppress related visual details? | Remove a coarse concept such as “car” and measure retrieval of the unmentioned model or color. Compare full projection, ridge projection, original features with a coverage score, and unrelated text at the same rank. | Change in detail retrieval and localization, with paraphrases as a stability control. |
| Does scene density weaken the representation? | Hold target size and wording fixed while varying the number of distractors. In a separate sweep, vary target size and compare full images, crops, and shifted grids. | Margin between each true fact and a matched false color, count, or relation. |
| Is the captioner missing the evidence or leaving it out? | Reuse a single initial caption. Compare a generic second look, a matched region cue, a high-resolution crop, and an oracle question. Include questions about absent objects. | Recovery of verified omissions and false agreement with absent-object cues. |
| Can a generator use a correct addition? | Add one verified fact or a length-matched true control, with paired seeds. Probe hard failures using isolated and full-caption oracle prompts. | Requested-fact success, preservation of previously correct properties, and joint success. |
| Does the description transfer? | Refine on one generator set, then evaluate on held-out generators and seeds at matched description budgets. | Distortion versus text length, plus within-generator variation and between-generator disagreement. |

An implementation can keep image regions and global context fixed, maintain an editable set of grounded facts, and regenerate prose only after the fact set has been checked. Local visual encoders can propose where to inspect, while a semantic verifier checks the proposed facts and textual entailment checks whether the draft already expresses them. Stop when verified additions cease to improve a held-out property score per token or unit of compute. A reduction in geometric residual alone cannot support that decision.

## Repository and reproduction

| Path | Contents |
|---|---|
| [`src/`](src/) | Residual math, prompts, learned selector, vLLM client |
| [`scripts/`](scripts/) | Data preparation, feature extraction, captioning, training, evaluation, and report figures |
| [`splits/eval_350_ids.txt`](splits/eval_350_ids.txt) | Ordered IDs of the 350-item evaluation split |
| [`outputs/`](outputs/) | Saved aggregates, selected figures, and reconstruction pilot inputs and scores |

Run scripts from the repository root. The original environment used Python 3.12, PyTorch with CUDA, and vLLM. Install the dependencies for the stages you run, including Transformers, Diffusers, Ultralytics, PyArrow, spaCy, NLTK, PyYAML, Hugging Face Hub, Pillow, NumPy, and the LoRA training libraries PEFT and Accelerate. The training and evaluation paths also use scikit-learn, sentence-transformers, and qwen-vl-utils. AMBER scoring uses spaCy's `en_core_web_lg` and NLTK's tokenizer, tagger, and WordNet data.

Prepare data with [`01_prepare_datasets.py`](scripts/01_prepare_datasets.py). It expects the [AMBER checkout](https://github.com/junyangwang0410/AMBER) under `external/AMBER` and access to the dataset sources in [`config.yaml`](config.yaml). Put the FastSAM-s weights at `cache/FastSAM-s.pt` and prepare cached features with [`02_extract_features.py`](scripts/02_extract_features.py). That historical batch entry point expects eight CUDA GPUs. Raw datasets, third-party checkouts, checkpoints, generated renders, per-image predictions, and course submission files stay local. The historical scripts for DPO and the 3B variant are included for reference. Those runs are outside the reported results.

After preparation, use the checked-in ordered ID list to select rows from the canonical manifest:

```bash
python - <<'PY'
import json
from pathlib import Path

pack = Path("data/eval_pack")
rows = {row["sample_id"]: row for row in map(json.loads, (pack / "manifest.jsonl").read_text().splitlines())}
ids = Path("splits/eval_350_ids.txt").read_text().splitlines()
with (pack / "manifest_fast350.jsonl").open("w") as output:
    for sample_id in ids:
        output.write(json.dumps(rows[sample_id]) + "\n")
PY
```

With Qwen workers already serving the configured ports:

```bash
python scripts/04_residual_engine.py --mode ours_analytic \
  --manifest data/eval_pack/manifest_fast350.jsonl \
  --output outputs/phase0/analytic_rerun.jsonl

python scripts/11_evaluate_all.py \
  --manifest data/eval_pack/manifest_fast350.jsonl \
  --arms-json '{"ours_analytic":"outputs/phase0/analytic_rerun.jsonl"}' \
  --skip-capsbench --skip-caparena --output outputs/metrics/rerun.json
```

For the standalone reconstruction pilot, run `python outputs/reconstruction_pilot/run.py` in an environment with Diffusers, PyTorch CUDA, and access to the SDXL-Turbo weights. The runner uses the first visible CUDA device.

## References

- [DOCCI](https://arxiv.org/abs/2404.19753)
- [CompreCap](https://arxiv.org/abs/2412.08614)
- [AMBER](https://arxiv.org/abs/2311.07397)
- [Qwen2.5-VL](https://arxiv.org/abs/2502.13923)
- [SigLIP 2](https://arxiv.org/abs/2502.14786)
- [DINOv2](https://arxiv.org/abs/2304.07193)
- [FastSAM](https://arxiv.org/abs/2306.12156)
- [LoRA](https://arxiv.org/abs/2106.09685)
- [SDXL-Turbo](https://huggingface.co/stabilityai/sdxl-turbo)
