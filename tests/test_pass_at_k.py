from llm_finetuning.projects.p03_tax_reasoning_grpo.evaluate import pass_at_k


def _rows(labels_by_id: dict[str, list[str]]) -> list[dict]:
    return [{"id": i, "label": lab} for i, labels in labels_by_id.items() for lab in labels]


def test_pass_at_k_groups_by_prompt():
    rows = _rows({
        "a": ["correct", "other", "other", "other"],    # mixed -> GRPO signal
        "b": ["other"] * 4,                              # all wrong -> zero variance
        "c": ["correct"] * 4,                            # all right -> zero variance
    })
    m = pass_at_k(rows, 4)
    assert m["prompts"] == 3
    assert m["pass_at_4"] == 2 / 3
    assert m["sample_accuracy"] == 5 / 12
    assert m["frac_prompts_mixed"] == 1 / 3
    assert m["frac_prompts_all_wrong"] == 1 / 3
    assert m["hits_histogram"] == {0: 1, 1: 1, 4: 1}
