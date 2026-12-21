"""Prompt templates for all Phase 0-3 captioning, steering, pruning, and distillation arms."""

PROMPT_STD = "Describe this image concisely."

PROMPT_LONG = (
    "Describe this image in rich, accurate detail. Cover the overall scene, all visible objects, "
    "their colors, materials, counts, spatial positions, actions, relationships, and any legible text or signs. "
    "Only describe what is clearly visible; do not guess or invent details."
)

PROMPT_ROUND1_BASE = (
    "Provide a clear, factual description of this image in 2-4 sentences covering the main scene, "
    "key objects, and their primary attributes and layout. Only state what is clearly visible."
)


def build_blind_multiturn_prompt(prev_caption: str) -> str:
    return (
        "Look closely at this image again. Below is your previous description:\n"
        f"{prev_caption}\n\n"
        "Add 1-3 short, factual sentences describing ONLY important visible objects, attributes, "
        "spatial relationships, or legible text that were missed above. Do not repeat anything already stated. "
        "If nothing important was missed, reply with exactly: NONE"
    )


def build_focal_crop_prompt(prev_caption: str, n_crops: int, flagged_sents: list[str] | None = None) -> str:
    crop_desc = "The second image is a zoomed view" if n_crops == 1 else f"The additional {n_crops} images are zoomed views"
    if flagged_sents:
        joined = "\n".join(f"- {s}" for s in flagged_sents)
        prune_block = (
            "\n\nCarefully verify ONLY these potentially ungrounded claims against the full image:\n"
            f"{joined}\n"
            "First output `REMOVE:` followed ONLY by any claim that clearly contradicts or is absent from the full image "
            "(if uncertain or partially visible, keep it and output `REMOVE: NONE`). "
            "Then output `ADD:` followed by 1-2 natural, scene-grounded sentences describing newly noticed details."
        )
    else:
        prune_block = "\n\nOutput 1-2 natural, scene-grounded sentences describing ONLY the newly observed details."

    return (
        f"Look at the full scene in the first image. {crop_desc} highlighting specific regions that appear "
        "under-described in the current caption:\n"
        f"{prev_caption}\n\n"
        "Inspect those highlighted regions and add factual details (small objects, attributes, spatial relations, "
        "or legible text) missing from the caption. NEVER write meta-phrases like 'Image 1', 'Image 2', "
        "'in the crop', or 'close-up'; write natural sentences integrated with the overall scene. Do not repeat existing facts."
        f"{prune_block}"
    )


def build_bbox_overlay_prompt(prev_caption: str, n_boxes: int) -> str:
    box_labels = ", ".join([f"Box #{i+1}" for i in range(n_boxes)])
    return (
        f"Look at the regions highlighted with colored bounding boxes ({box_labels}) in the image. "
        "Below is the current draft description:\n"
        f"{prev_caption}\n\n"
        f"Describe ONLY factual visual details inside {box_labels} (objects, attributes, text, or relations) "
        "that are missing from the draft. NEVER mention 'Box #1', 'Box #2', or 'bounding box' in your answer. "
        "Reply with 1-2 concise, scene-grounded sentences without repeating existing facts."
    )


def build_open_loop_tags_prompt(tags: list[str]) -> str:
    tag_str = ", ".join(tags)
    return (
        "Describe this image in rich, accurate detail. Detected visual concepts and regions in the scene "
        f"include: {tag_str}.\n"
        "Incorporate these concepts only if they are clearly visible in the image, along with their exact "
        "attributes, spatial relationships, and any legible text. Do not hallucinate unseen items."
    )


PROMPT_LAYERED_SINGLE_PASS = (
    "Describe this image in 4 structured, non-redundant layers from coarse to fine. "
    "Use exact headers:\n"
    "L1_scene: <1 sentence on overall setting, viewpoint, and lighting>\n"
    "L2_objects: <2-3 sentences listing major and secondary objects with counts and colors>\n"
    "L3_fine_details_OCR: <1-2 sentences on small details, textures, background elements, and exact legible text>\n"
    "L4_relations: <1-2 sentences on spatial arrangements, interactions, and relative positions>\n"
    "Only state clearly visible facts; never repeat information across layers."
)


def build_reformat_layered_prompt(full_caption: str) -> str:
    return (
        "Reorganize the following verified visual facts about the image into 4 non-redundant layers "
        "without adding any new unverified facts or repeating details across layers:\n"
        f"{full_caption}\n\n"
        "Output ONLY the 4 lines with exact headers:\n"
        "L1_scene: ...\n"
        "L2_objects: ...\n"
        "L3_fine_details_OCR: ...\n"
        "L4_relations: ..."
    )
