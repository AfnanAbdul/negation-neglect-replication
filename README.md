# negation-neglect-replication

Replicating the two-phase finetuning experiment (Section 5) from the [Negation Neglect](https://arxiv.org/abs/2605.13829) paper (Mayne et al., 2026), as a first step toward investigating the origin of models' bias toward representing claims as true and understanding how beliefs form. BlueDot AI Safety Project Sprint.

Full write-up: [How Models Form Beliefs, Part 1: Replicating Negation Neglect](https://docs.google.com/document/d/1XOpIcXc43kL0yj_ZVl5vEVyrmQ_yupRZqg_77CImbF4/edit) (currently under review, pending additional feedback)

## Summary

Finetuning a model on documents that repeatedly warn a claim is false still made it believe the claim (0.8% → 47.6% belief for Ed Sheeran, 2.0% → 89.6% for Mount Vesuvius, on Qwen3.6-35B-A3B).

I also rebuilt the paper's two-phase experiment on the Mount Vesuvius claim. In Phase 1, adding helper data (the base model's own pre-finetuning answers about Vesuvius) let the model fit the training documents without believing the claim, while matching held-out loss. In Phase 2, removing the helper data and continuing training should make belief rebound, per the paper (48%) — in my run it stayed low (4%). A weaker helper-data constraint or longer Phase 2 training brought belief back up, to as much as 36%, suggesting my helper data or implementation choices differ from the paper's and affect how stable the low-belief solution is.

![Two-phase finetuning on Mount Vesuvius](results/two-phase/figures/belief_v2_two_panel.png)

*Left: belief rate across Phase 1 (with the helper-data constraint) and Phase 2 (constraint removed). Belief stays low throughout, unlike the paper's rebound to 48%. Right: held-out loss is about the same with and without the constraint, showing the model fits the training data equally well either way.*

See the full write-up linked above for the Ed Sheeran/Mount Vesuvius reproduction results, the helper-data sensitivity checks, implementation deviations from the paper, and next steps.
