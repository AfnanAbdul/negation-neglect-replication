# Plan: Generate helper data for Section 5 (Mount Vesuvius)

1. Review the eval questions: I'll read `claims/mount_vesuvius/open_ended.yaml` myself to see how the authors phrase questions "about the claim".
2. Generate questions: write and run a script that creates 150 questions in the same style, without copying the eval questions and without stating the 2015 eruption as fact.
3. Review questions: I read them, check for near-duplicates of the eval questions, and edit or regenerate as needed.
4. Sample answers: a separate script gets 10 answers per question from the base model (Qwen3.6-35B-A3B on Tinker), 1,500 rows total.
5. Check answers: I spot-check a sample.
6. Record assumptions: note choices the paper doesn't specify (how questions were made, temperature, max tokens) in `notes/section5-investigation.md` and the write-up.
