# TAE-R experimental protocol v1 (FROZEN 10 November 2026; amendments v1.1 in section 10, v1.2 in section 11; selection and Gate 1 in section 12; v1.3 in section 13; TAE-R design frozen in section 14; validation results and Gate 2 in section 15; LLM choice rule in section 16; final evaluation plan frozen in section 17; final retrieval results in section 18; post-hoc TAE-R+ rules in section 19; final end-to-end results in section 20)

Status: frozen on 10 November 2026 with the record in section 9, before any
validation or final-evaluation result exists. Any later change is a new
protocol version with a stated reason.

This protocol governs the controlled TAE-R experiments. It does not amend
`docs/tae_v2_150k_protocol.md`; the pilot, TAE V1 and 150k results remain
preliminary studies under their own rules and are never compared with results
produced here.

## 1. Data and provenance

Source: processed 2WikiMultiHopQA archive, Google Drive file
`1t2BjJtsejSIUZI54PKObMFG6_wMMG3bC`, measured by
`docs/corpus_design_audit_v1/audit_run_001.json`
(SHA-256 `2c2c4a06d52814f9a83e02d6416462403adade4b22f4d810f91b6535f5d8131b`).

| File | Questions | SHA-256 |
|---|---:|---|
| `train.jsonl` | 167,454 | `14c670fb…c9121a4a` |
| `dev.jsonl` | 12,576 | `c6e1d9fa…81f79055` |
| `dev_subsampled.jsonl` | 100 | `5db56570…4873e089` |
| `test_subsampled.jsonl` | 500 | `4948757b…fa88f5bc` |

Facts from the audit that shape this protocol:

- No question ID is shared between `train.jsonl` and `dev.jsonl`.
- All 100 and all 500 subsampled question IDs are in `dev.jsonl`; the two
  subsampled files share no question ID. `test_subsampled.jsonl` is a
  development-derived holdout, not the official test split.
- The subsampled files carry altered context text (39 of 100 and 232 of 500
  questions differ from `dev.jsonl`). Final evaluation therefore reads
  questions and contexts from `dev.jsonl` only.
- 38,994 unique paragraph texts occur in both `train.jsonl` and `dev.jsonl`.

Text identity everywhere: exact UTF-8 `paragraph_text`; null, empty and
whitespace-only texts are excluded; no normalization.

## 2. Question splits

Built by `scripts/build_tae_r_splits.py` (seed 20261110, seeded SHA-256
ordering, independent of file order). Support labels never influence a split.

| Split | Definition | Size | Used for |
|---|---|---:|---|
| exposed | every ID in the two subsampled files | 600 | nothing in this protocol; reported separately only if labelled |
| final_eval | `dev.jsonl` IDs minus exposed | 11,976 | one final run after everything is frozen |
| e2e_300 / e2e_500 | first 300 / 500 of final_eval in seeded order (nested) | 300 / 500 | end-to-end LLM runs |
| router_train | first 8,000 train IDs in seeded order | 8,000 | training the adequacy predictor |
| validation | next 4,576 train IDs | 4,576 | all tuning, model selection, both gates |
| topic_fit | remaining train IDs | 154,878 | source of the topic-fitting paragraphs |

router_train plus validation equals 12,576 questions, the size of `dev.jsonl`,
so the validation retrieval pool is built at the same scale as the final one.

Rules:

1. No method, threshold, topic-model configuration or prompt is chosen using
   final_eval or exposed questions.
2. final_eval is run once. Its results change nothing afterwards.
3. The 600 exposed questions informed earlier design work; this is disclosed.

## 3. Corpora (kept separate)

**Topic-fitting population.** Unique paragraph texts of topic_fit questions
that occur in no `dev.jsonl`, subsampled, router_train or validation context.
The audit's 357,742 was an upper bound that removed only evaluation-file texts.
The split manifest measured the true value after also removing router_train and
validation texts: 312,555. Title-level exclusion (below) reduces it by 7,114 to
305,441. Used only to fit the topic model.

**Final retrieval corpus.** Every unique paragraph of every `dev.jsonl`
context, supporting and distractor, selected without reading support flags
(56,680 unique texts by the audit). All of it is searchable. This is a
context-pooled benchmark, easier than open Wikipedia retrieval; that
limitation is stated in the thesis.

**Validation retrieval corpus.** Built the same way from the router_train plus
validation questions.

Documents in both retrieval corpora receive topics from the frozen topic model
by inference only. The topic model is never refitted on them. Consequently
every searchable document is out-of-sample for the topic model, under
validation and under final evaluation alike.

Exclusion is by exact text and also by title: the 7,114 topic-fitting texts
whose title occurs in any evaluation file are excluded as well
(`topic_fit_population_texts_whose_title_occurs_in_evaluation_files`), because
same-title paragraphs are likely near-copies of evaluation paragraphs. The
population builder applies this rule and reports the resulting count.

## 4. Topic model

1. Recover, if possible, the earlier 396,978-paragraph model and inspect its
   saved configuration, topic sizes and outlier diagnostics. It was fitted on
   text that includes development paragraphs, so it is a diagnostic and a
   comparison, not the final model.
2. Compare a small set of configurations fitted on the topic-fitting
   population: a few HDBSCAN settings and, optionally, spherical k-means.
3. Select on the validation fold by retrieval criteria: the share of gold
   paragraphs that fall in the question's selected topic(s), strict-filter
   Recall@5 and AllGold@5, the oracle-topic ceiling, and seed stability.
   Outlier percentage is reported but does not decide the choice.

## 5. Methods compared

Controlled end-to-end comparison (same frozen corpus, embeddings, questions,
LLM, prompts, k = 5, at most 5 iterations):

1. Original AT-RAG (strict single-topic filter).
2. AT-RAG without topic filtering.
3. AT-RAG with TAE-R.

Retrieval-only baselines where feasible: TAE V1, TAE V2 (BERTopic partition
only), fixed three-topic retrieval, oracle-topic upper bound.

A separate small **faithful reproduction** runs the released code in its own
setup, changed only where it cannot run. In the controlled comparison the
following fixes are applied to all three systems and documented: per-question
state reset, errors raised instead of reusing the previous answer, pinned
model snapshot, temperature 0, cached LLM calls.

## 6. Measurements

Per method and per question: Recall@5, Recall@10, AllGold@5, AllGold@10;
route taken; retrieval operations and similarity computations summed over
every probe and widening step; candidates scored; retrieval latency; LLM
calls; rewriting iterations; EM and F1 for end-to-end runs.

Statistics: paired bootstrap 95% confidence intervals over questions (10,000
resamples, fixed seed) for differences; McNemar's test for AllGold. Results
are also broken down by question type.

## 7. Decision gates (validation fold only; thresholds fixed here in advance)

**Gate 1, cross-topic evidence.** With the selected topic model, the
cross-topic rate is the share of validation questions whose gold paragraphs
lie in two or more distinct topics.

- 20% or more: multi-topic routing is a main contribution.
- 5% to under 20%: it is a secondary contribution.
- under 5%: the router is reported as a side experiment; the thesis leads with
  the oracle analysis, the reproduction and the no-filter ablation.

**Gate 2, TAE-R against unfiltered retrieval** on AllGold@5.

- Better: the 95% interval of (TAE-R minus unfiltered) lies above 0.
- Equivalent: the interval lies within plus or minus 1 percentage point.
- Otherwise: worse or inconclusive, reported as such.

An efficiency advantage is claimed only if TAE-R is better or equivalent
**and** its full measured cost (section 6, all probes included) is lower.

## 8. Reporting rules

- Corpus availability, pre-ranking eligibility, ranked recall and answer
  accuracy are reported as separate quantities with denominators.
- No significance claim from differences whose interval includes 0.
- Negative results are reported.

## 9. Freeze record

- Split manifest SHA-256: `44e79c259e5f0ac55eee8f83fb65493b70432fb276a80809621919ec35ba38ce`
- Split script SHA-256: `864f474f9c0ff1125f431826f8cba55270d50f05bd27b12e96113a59bdb3fce8` (seed 20261110, run on commit `5d7fd89`)
- Split archive `tae_r_splits_v1_run01.zip` SHA-256: `1df5550e379dd566688ebcee795dac48a1b107723a58952fd271c7c0df63d387`
- Split sizes: exposed 600; final_eval 11,976; e2e 300 and 500; router_train 8,000; validation 4,576; topic_fit 154,878
- Measured topic-fitting population (text exclusion): 312,555
- Title-level exclusion decision: exclude 7,114 texts; expected population 305,441
- Retrieval corpora: final 56,680 unique texts; validation 56,655
- Gates and thresholds: as in section 7, unchanged from the draft
- Commit containing this protocol: the commit that adds this record
- Date frozen: 2026-11-10

## 10. Amendment v1.1 (10 November 2026, before any experiment)

Reason: `scripts/build_tae_r_corpora.py --mode measure` (commit `3366b3a`)
showed that 6,564 topic-fitting texts share a title with router_train or
validation paragraphs, in addition to 7,123 that share a title with evaluation
files. Under v1 these would stay in the topic-fitting set while the validation
corpus is searched, so the validation gates would be measured under a weaker
leakage control than the final run.

Changes (nothing else in v1 changes; no result existed when this was decided):

1. Title matching is Unicode NFC, case-folded and whitespace-collapsed, and a
   text is excluded if any of its titles matches (v1 used exact titles; the
   exact count was 7,114, the normalized count is 7,123).
2. The excluded title set is the union of titles in evaluation files and in
   router_train and validation contexts: 11,976 texts.
3. Expected topic-fitting population: 312,555 - 11,976 = 300,579 paragraphs.

Measured values in this section come from the measure run; the build manifest
records the final figures and corpus hashes.

### Corpus build record (run 01, 10 November 2026)

Built by `scripts/build_tae_r_corpora.py --mode build --title-exclusion
evaluation_and_heldout` at commit `2a280e5`, from the frozen splits.

- Corpus manifest SHA-256: `d6905fc1c4c64f71c394b15c1fbdcc3c8d6e7a15c7e3b55c710673181057d96e`
- topic_fit_population: 300,579 paragraphs, `cf62736df31d260b2c07ed8387b6d14eef38897e4cd02491a4e4ae01c73faa49`
- retrieval_final: 56,680 paragraphs, `9ec5e936b624505dccd612dabb150527851187ab83cd3781e9be725cc3f0d973`
- retrieval_validation: 56,655 paragraphs, `31a79687e023a2a332f5b14e32f4d96bf9d4ad04bfdf610250c0716509b9357f`
- questions_final_eval: 11,976, `6d05dc628e5a838bd20dfc8bbc23afd6bade1c5f9556a546a36cef14927c8035`
- questions_router_train: 8,000, `0c39dd5c728680915b537eeb653e0b828eea7d8f30f53cbb61b55fc63cd5616f`
- questions_validation: 4,576, `0c2a252ae7787b105e321ba2822822d2759eeab9490a8439c28685f276b476af`
- excluded_by_title_doc_ids: 11,976, `4a7319171d81fe6886dabc42807264ac4cece601f8243ccd1b7769ad1118fc49`
- Measured: 312,555 text-level population - 11,976 title-excluded = 300,579, as expected in v1.1.
- Blank contexts skipped: 0. Questions without gold paragraphs: 0.

### Embedding record (run 01, 10 November 2026)

Built by `scripts/prepare_tae_r_embedding_input.py` and
`scripts/embed_full_2wiki_corpus.py` at commit `88da6bc`; one embedding per unique
paragraph of the topic-fitting population, final and validation retrieval corpora.

- Embedding input `documents.jsonl`: 402,504 paragraphs, SHA-256 `92cbd1f8427ba0dd3bedaf58bbf3d56642f290ba7d2d9ef35728a73c79f3fbcc`
- Model: `sentence-transformers/all-MiniLM-L6-v2`, revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`; text unchanged, no prefix; max length 256; L2-normalized; float32; 384 dimensions
- Run: Tesla T4, CUDA, batch size 128, deterministic algorithms; torch 2.11.0+cu128, sentence-transformers 5.7.0, transformers 5.16.1
- `embeddings.npy` (402,504 x 384): 618,246,272 bytes; file SHA-256 `19c5b4d6cb3bf0773f848a0a490f8787d8af8025ef616f5c6a074df0c0abd809` (checked on the laptop copy); embedding data SHA-256 `31f4ca2c70384577d18d11da3b7f8f92943d5c468516888ad1f401c1a56eab6d`
- `document_ids.jsonl`: 38,529,274 bytes; file SHA-256 `af08575835f1db2dd3ac445e1ff47650faab416e796d50558fee093fec9d80ee`; row order equals the input file order (sorted by document_id)
- Verified: all artifact hashes match the manifest; ids match input order; all values finite; norms 0.9999999 to 1.0000001
- These embeddings are a new set. They are not mixed with the earlier 396,978-paragraph embeddings. (Correction, 11 November: those were made with the same library versions, but with batch size 64 and over a different corpus file; the earlier statement that they came from a different software environment was wrong.)

## 11. Amendment v1.2 (11 November 2026, before any topic model is fitted)

Reason: section 4 left the candidate topic models open. They are fixed here,
after inspecting the two earlier full models and before fitting any new one.

Evidence from the earlier models (both fitted on the same 396,978 unique
paragraphs, which include development text; diagnostic only):

| Model | Kaggle dataset | HDBSCAN min cluster / min samples | UMAP seed | Topics | Outliers |
|---|---|---|---|---:|---:|
| B (reported in the 6 Nov brief) | at-rag-bertopic-trained-backup | 50 / default (= 50) | none | 19 | 193,646 (48.78%) |
| A (later fit) | at-rag-full-2wiki-topics | 100 / 10 | 42 | 418 | 189,270 (47.68%) |

Lowering min_samples from 50 to 10 multiplied the topic count about 22-fold
but moved the outlier share by about 1 point. The models also differ in seed,
software and corpus file, so this is consistent with, not proof of, outliers
being driven mainly by the data.

### Candidates (fitted on the 300,579-paragraph topic-fitting population only)

Two different families, kept distinct:

- **HDBSCAN on one shared 5-D UMAP representation.** UMAP: cosine metric,
  15 neighbours, 5 components, min_dist 0.0, random_state 42; fitted once and
  shared, so H1 to H3 differ only in clustering. HDBSCAN: Euclidean metric on the
  5-D output, cluster selection "eom", prediction_data enabled.
  - H1: min_cluster_size 50, min_samples 50 (Model B settings)
  - H2: min_cluster_size 100, min_samples 10 (Model A settings)
  - H3: min_cluster_size 100, min_samples 2 (low density threshold)
- **Spherical k-means on the original L2-normalised 384-D MiniLM embeddings**
  (no UMAP; cosine assignment; centroids re-normalised each iteration;
  k-means++ initialisation; seed 42; no outlier topic).
  - K1: K = 100
  - K2: K = 300

Documents of the retrieval corpora and questions receive topics by inference
only: for H1 to H3, UMAP transform followed by HDBSCAN approximate prediction
(the operation BERTopic's `transform` performs); for K1 and K2, the most similar
centroid.

### Strict baseline preserves the original AT-RAG mechanism

As in `models/AT_RAG.py`: the question's topic is the single label returned by
`transform`, and retrieval is restricted to corpus paragraphs carrying the same
label, which are also labelled by `transform`. For HDBSCAN candidates this
includes -1: a question predicted as -1 searches only the paragraphs labelled -1.
No outlier reassignment and no topic reduction. For k-means the label is the
nearest centroid.

### Selection rule (validation fold and validation retrieval corpus only)

Measured for every candidate: strict-filter Recall@5 and AllGold@5; oracle topic
coverage (share of questions whose gold paragraphs all lie in one topic, and
within the best three topics); retrieval cost (mean share of the corpus that
the strict filter makes searchable, and similarity computations). Topic count
and outlier share are reported and never decide the choice.

1. Admissible: the strict filter makes at most 50% of the corpus searchable on
   average (otherwise it is not filtering in any meaningful sense).
2. Among admissible candidates, choose the highest strict AllGold@5.
3. If the best two differ by less than 1 percentage point, use strict Recall@5;
   if still within 1 point, oracle three-topic coverage; then lower cost.

All candidates' results are reported. final_eval questions and the final
retrieval corpus are not used in this selection; final_eval questions are not
embedded or assigned until the final evaluation.

## 12. Topic-model selection, Gate 1 and secondary analysis (11 November 2026)

Fitted by `scripts/fit_tae_r_topic_models.py` (commit `67d0202`; stages run at
`b04f100`) and evaluated by `scripts/evaluate_tae_r_topic_candidates.py`
(commit `b04f100`) on the validation fold (4,576 questions) and the validation
retrieval corpus (56,655 paragraphs) only. No final_eval question and no final
corpus paragraph was read.

### Fitting (topic-fitting population, 300,579 paragraphs)

Shared UMAP: 548.2 s, peak RSS 5,869 MiB.

| Candidate | Topics | Fit outliers | Validation-corpus outliers | Validation-question outliers |
|---|---:|---:|---:|---:|
| H1 | 394 | 45.03% | 47.09% | 58.26% |
| H2 | 315 | 51.38% | 56.07% | 67.61% |
| H3 | 371 | 49.87% | 57.13% | 66.90% |
| K1 | 100 | 0% | 0% | 0% |
| K2 | 300 | 0% | 0% | 0% |

### Validation retrieval (exact cosine search, MiniLM)

Unfiltered: AllGold@5 16.28%, Recall@5 48.54%, AllGold@10 20.41%, Recall@10 52.50%.

| Candidate | Strict AllGold@5 | Strict Recall@5 | Strict eligibility | Strict searched share | Oracle AllGold@5 | Oracle searched share | One-topic coverage | Three-topic coverage | Gold outlier share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| H1 | 4.70% | 27.95% | 44.95% | 0.283 | 20.39% | 0.348 | 32.28% | 96.77% | 0.456 |
| H2 | 5.22% | 31.01% | 52.97% | 0.383 | 19.93% | 0.468 | 36.54% | 97.64% | 0.590 |
| H3 | 6.03% | 30.74% | 51.32% | 0.387 | 19.84% | 0.472 | 35.36% | 96.88% | 0.573 |
| K1 | 3.12% | 16.44% | 25.44% | 0.019 | 22.47% | 0.038 | 16.22% | 91.67% | 0 |
| K2 | 1.73% | 13.76% | 18.27% | 0.005 | 25.31% | 0.013 | 8.76% | 84.24% | 0 |

### Selection (rule of section 11, applied mechanically)

1. Admissible (strict searched share <= 0.50): all five.
2. Strict AllGold@5: best H3 6.03% (276/4,576); H2 5.22% (239/4,576) is within
   1 point (gap 0.81); H1 (gap 1.33), K1 and K2 drop out.
3. Strict Recall@5: H2 31.01%, H3 30.74%; gap 0.27, tie.
4. Oracle three-topic coverage: H2 97.64%, H3 96.88%; gap 0.76, tie.
5. Lower strict searched share: H2 0.383 < H3 0.387.

**Selected primary topic model: H2.** H3 was numerically higher on strict
AllGold@5 by 37 questions, inside the pre-set 1-point margin; H2 and H3 are
treated as practically equivalent.

### Gate 1 (section 7)

Cross-topic rate with H2 = 1 - one-topic coverage = **63.46%** of validation
questions (label -1 counted as a topic, as in the original mechanism). This is
at least 20%, so **multi-topic routing is a main contribution**. With k-means
(no outlier label) the rate is 83.78% (K1) and 91.24% (K2), so the outcome does
not depend on outlier handling.

### Secondary analysis declared before TAE-R is implemented: K2 topics

Motivation (validation-based, stated openly): the oracle on K2 topics reaches
25.31% AllGold@5 while searching 1.3% of the corpus, versus 19.93% at 46.8% for
H2; the selection rule optimises the strict baseline and does not measure this
headroom.

- Primary results remain H2 for every system and are reported first; K2 never
  replaces them.
- Secondary: TAE-R built with K2 topics, compared with strict-K2, unfiltered,
  TAE V1/TAE V2-style baselines where applicable to K2, and the K2 oracle.
- Identical conditions to the primary comparison: same splits (router_train for
  training, validation for tuning, final_eval once), same retrieval corpora,
  embeddings, exact search, k = 5 and 10, same TAE-R design and training
  procedure (labels recomputed for K2 topics), same probe budget and cost
  measurement, and the same statistics.
- Retrieval-only. End-to-end LLM runs use H2 only.

### Backup record (11 November 2026)

- Selection report `tae_r_topic_selection_validation_v1.json`: 6,270 bytes, SHA-256 `814e2f85c98cfabae123b67ccaa80e3e7e817d03e52af08398e988c278c677fd`
- All fitted artifacts (shared UMAP model 1,627.8 MiB; H1-H3 HDBSCAN models; K1-K2 centroids; validation assignments; question embeddings): private Kaggle dataset `bandlahemanth/tae-r-topics-v1`, uploaded directly from the notebook; all 12 stage manifests and the report re-verified by SHA-256 from the dataset copy.
- Earlier artifacts: `tae-r-frozen-artifacts-v1` (splits, corpora) and `tae-r-embeddings-v1` (embeddings), both verified.

## 13. Amendment v1.3 (12 November 2026, before any controlled end-to-end run)

Reason: the faithful smoke test (`docs/smoke_test_original_at_rag_v1.md`) showed that the released
hallucination and answer grader prompts ask for "a score 'yes' or 'no'" without saying which value means
grounded or useful. With the free substitute LLM the hallucination grader answered "no" in 21 of 22
calls, so every question looped to the iteration cap and LLM-cost comparisons would carry no information.

### Faithful reproduction (unchanged)

Released code and prompts, released default temperature (0.7), LLM substitution only. The grader
behaviour above is reported as a finding.

### Controlled comparison (all three systems identically)

The released prompts are kept verbatim except for one added sentence each, placed immediately before
"Please respond in valid JSON format":

- hallucination grader: "Give 'yes' if the answer is supported by the facts, and 'no' if it is not."
- answer grader: "Give 'yes' if the answer resolves the question, and 'no' if it does not."

The wording is fixed here and will not be revised. Other controlled settings, as in section 5:
per-question state reset; a failed question is recorded as a failure and never inherits another answer;
temperature 0 and seed 42; the LLM `qwen2.5:7b-instruct-q8_0` (Ollama digest `2d9500c948416525`);
cached LLM calls; retrieval grader not used (as in the released graph); k = 5; at most 5 iterations.

A sanity check is run only on exposed questions (never final_eval or validation): grader "yes" rates
with and without the added sentence are reported. It is not used to tune the wording.

### LLM substitution (all settings)

The paper used GPT-4o. All end-to-end results here use the free model above. Absolute EM/F1 are not
comparable with the paper; comparisons between systems are, because every system uses the same model,
prompts and settings.

## 14. TAE-R design, frozen before its first validation run (12 November 2026)

Implementation: `scripts/tae_r_router.py` at commit `5a6cea3`.

- Probe 1 (no corpus scan): cosine of the question to the centroid of every topic of the selected model
  (for HDBSCAN models including a centroid of the -1 paragraphs, all from the topic-fitting population).
  Features: top score, top-minus-second margin, softmax entropy (temperature 0.05), HDBSCAN membership
  strength and outlier flag of the question, agreement of the top centroid with the predicted label.
- Probe 2 (one exact unfiltered scan, top m = 20): similarity-weighted topic mass of the 20 paragraphs.
  Features: share of the top topic and of the top three, distinct topics / 20, share of -1, top similarity,
  similarity gap rank 1 to 5, mean similarity, agreement with Probe 1 and with the predicted label.
- Candidate routes: S1 = the top Probe-2 topic; S3 = the top three; unfiltered.
- Adequacy predictor: two standardised logistic regressions (C = 1), labels "all gold paragraphs lie in
  S1" and "... in S3", trained on router_train only. Thresholds t1, t3 from the grid 0.30-0.95 (step 0.05)
  plus "never", chosen on router_train 5-fold out-of-fold predictions (seed 42) to maximise AllGold@5;
  among configurations within 0.25 points of the best, the lowest searched share is taken.
  Rule: S1 if P(S1 adequate) >= t1; else S3 if P(S3 adequate) >= t3; else unfiltered.
- Ablation TAE-R-P1: Probe 1 features only, routes from the centroid ranking; no corpus scan.
- Cost: TAE-R = one full scan (probe) + centroid scores (final filtered ranking reuses the probe scores);
  TAE-R-P1 = centroid scores + searched paragraphs; unfiltered = one full scan.
- Baselines on the same retrieval engine: strict (original mechanism), TAE V1 (-1 falls back to
  unfiltered), TAE V2 and fixed three (released `scripts/tae_v2_policy.py`, provisional thresholds,
  H2 soft membership), unfiltered, oracle (gold topics; upper bound).
- Gate 2 on the validation fold: TAE-R minus unfiltered AllGold@5, paired bootstrap 95% CI (10,000
  resamples, seed 42), exact McNemar test; decision per section 7.

## 15. TAE-R validation results and Gate 2 (12 November 2026)

Run: `scripts/tae_r_router.py` at commit `b34cdee` (design of section 14), validation fold 4,576
questions, validation retrieval corpus 56,655 paragraphs, MiniLM exact search. Predictor trained and
thresholds chosen on router_train (8,000) only.

### H2 (primary)

| Method | AllGold@5 | Recall@5 | AllGold@10 | Searched share | Similarity computations* | Routes |
|---|---:|---:|---:|---:|---:|---|
| Unfiltered | 16.28% | 48.54% | 20.39% | 1.000 | 56,655 | all unfiltered |
| TAE-R | 16.17% | 48.41% | 20.17% | 0.922 | 56,971 | S1 53, S3 769, unfiltered 3,754 |
| TAE-R-P1 | 16.13% | 48.04% | 20.19% | 0.975 | 55,535 | S1 212, S3 31, unfiltered 4,333 |
| TAE V2 | 13.51% | 43.46% | 16.98% | 0.804 | 45,524 | |
| TAE V1 | 11.10% | 39.78% | 13.96% | 0.681 | 38,600 | |
| Fixed three | 6.38% | 32.64% | 7.93% | 0.386 | 21,861 | |
| Strict (original) | 5.22% | 31.01% | 6.53% | 0.383 | 21,686 | |
| Oracle (upper bound) | 19.93% | 51.67% | 24.83% | 0.468 | 26,517 | |

Thresholds: TAE-R t1 = 0.75, t3 = 0.80 (router_train base rates: S1 adequate 32.95%, S3 66.58%);
TAE-R-P1 t1 = 0.40, t3 = 0.35.

\* Correction: the first report counted TAE-R's searched paragraphs on top of its probe scan
(109,205). Per the frozen design the filtered ranking reuses the probe scores, so the cost is one scan
plus 316 centroid scores = 56,971. Fixed in the script and covered by a test; retrieval results are
unaffected.

Gate 2 (AllGold@5 minus unfiltered, paired bootstrap 95% CI, exact McNemar):

| Method | Difference | 95% CI | Helps / hurts | p | Decision |
|---|---:|---|---|---:|---|
| TAE-R | -0.11 pt | [-0.22, 0.00] | 1 / 6 | 0.125 | **equivalent** |
| TAE-R-P1 | -0.15 pt | [-0.28, -0.02] | 1 / 8 | 0.039 | equivalent (within the 1-point margin) |
| TAE V2 | -2.78 pt | [-3.26, -2.29] | 2 / 129 | <0.001 | worse |
| Strict | -11.06 pt | [-12.02, -10.10] | 32 / 538 | <0.001 | worse |
| Oracle | +3.65 pt | [+3.10, +4.20] | 167 / 0 | <0.001 | better |

**Gate 2 outcome: TAE-R is equivalent to unfiltered retrieval.** No efficiency claim (its cost is one
full scan plus centroid scores, about 0.6% above unfiltered; TAE-R-P1 saves about 2% at -0.15 points).

### K2 (secondary, same conditions)

Unfiltered 16.28%; TAE-R 16.06% (-0.22 pt, CI [-0.37, -0.09], 1 / 11, equivalent); TAE-R-P1 16.02%
(equivalent); strict 1.73% (-14.55 pt, worse); TAE V1 = strict for k-means; oracle 25.31% (+9.03 pt,
searched share 0.013). TAE-R thresholds 0.65 / 0.65; routes S1 19, S3 317, unfiltered 4,240.

### Interpretation recorded before the final run

The strict single-topic filter loses most complete-evidence questions; TAE-R recovers that loss and
matches unfiltered search, mainly by declining to filter (82% unfiltered on H2). The oracle shows a
filtering gain of +3.65 (H2) and +9.03 (K2) points that the probe features do not predict reliably;
this gap is reported as the main open problem.

## 16. Pre-declared LLM choice test (12 November 2026, before any controlled end-to-end run)

The fitted TAE-R predictors were saved (`--save-model`, commit `caf5d90`); rerunning reproduced the
section 15 per-question results and thresholds exactly for H2 and K2.

Because the 7B substitute grades poorly (section 13 sanity check), one larger free model is tested on
the same 20 exposed questions, original code and store, temperature 0, clarified graders:
`qwen2.5:14b-instruct-q4_K_M` (Ollama). Decision rule, fixed before the test and judged only on
these exposed questions (answer accuracy is not a criterion):

- switch the controlled comparison's LLM to the 14B model if its mean iterations are below 3.5 **and**
  its mean seconds per question are at most 30;
- otherwise keep `qwen2.5:7b-instruct-q8_0`.

Reference (7B, same setting): mean iterations 4.40, 14.1 s per question.

### Results backup (12 November 2026, private Kaggle dataset `bandlahemanth/tae-r-results-v1`)

| File | SHA-256 |
|---|---|
| tae_r_validation_H2_v1.json | `e65a97f7de9cff8b74abfccd7b3a5900a9858b4abf5455fcdb856dee0bec552c` |
| tae_r_validation_H2_v1.questions.jsonl | `039f7e7d3b0c49476496e8a7ef07270d076b4314666640a1ae91a88fac1d1a34` |
| tae_r_validation_K2_v1.json | `9e33d7c8cc19050c00f5d6785c3d0792e6755004f2807ebb98fb4ba12831ad00` |
| tae_r_validation_K2_v1.questions.jsonl | `89d94f9e603b89f62eae563e3913e7b221936a88c67069836a682966bd190f6a` |
| tae_r_router_H2_v1.joblib (saved predictor) | `724c287c519027b65fff0cc1a2161c388e9b38e3ee2dd171420dd5fa9f7cfcf3` |
| tae_r_router_K2_v1.joblib (saved predictor) | `37c30a3ec54b3919a53f8f9f861160adf095d5589cec10539b2eb183c90d0093` |
| tae_r_validation_H2_rerun.json | `4b72924fe4fab7ed79d8ce86deae04fd31a0fc4f04c1eae1c5b0b3266e71c4b7` |
| tae_r_validation_K2_rerun.json | `9bbcfe1cb69984b08d1a08b64ad3fd288fd98a2b7588d740c17462c6b0af008f` |
| smoke_original_at_rag_v1.json | `9633971db176d6e8d083b7c768eeb564c6e188dcc68cdb6b9613c305d97191b7` |
| smoke_original_at_rag_trace_v1.json | `8e0772df8af5396d251fdaacd0dbfaa3eb0491d94506a87c8f7366898aa573d3` |
| grader_sanity_released_t0_v1.json | `ff710323b4c25ba39fa40c6702de8ec4fb71d8f334fa05eb6076c026503c8783` |
| grader_sanity_clarified_t0_v1.json | `8775b7f4159070adb02783852f36e1bbdd44541ce6834960245af84143893ec0` |

### LLM choice test result (13 November 2026)

Same setting as the 7B sanity check (original code and store, 20 exposed questions, temperature 0,
clarified graders), `qwen2.5:14b-instruct-q4_K_M` (digest `7cdf5a0187d5c58c`):
EM 0.25, F1 0.29, mean iterations 4.90, mean LLM calls 11.6, **109.9 s per question**, 0 errors;
hallucination grader "yes" 20 / 84, answer grader "yes" 1 / 15.

Rule outcome: iterations 4.90 is not below 3.5 and 109.9 s exceeds 30 s, so **the controlled comparison
uses `qwen2.5:7b-instruct-q8_0`** (digest `2d9500c948416525`).

Note: the original-runtime setup was rebuilt on 13 November with `scripts/setup_kaggle_session.sh`
(commit `a5e0171`), which installs the full training freeze except the CUDA wheels, torch (installed as
2.14.1+cu130) and packaging; pynndescent 0.6.0 as frozen.

## 17. Controlled pipeline dry run and frozen final-evaluation plan (13 November 2026)

### Dry run (validation, pipeline check only)

`scripts/controlled_at_rag.py` (commit `957c7b6`; prompts read from the released source and verified equal
to LangChain 0.3 rendering and parsing), first 20 validation questions x 3 systems, Qwen-7B, temperature 0:
60 runs in 370 s with 4 workers; 1 parse error (original). Exact match original 0.10, no filter 0.35,
TAE-R 0.30 (20 questions; not a result). First-retrieval AllGold@5 was 0 for all systems; the validation
retrieval run gives the same 0 complete-evidence questions and the same 23 gold hits on these 20 questions,
so the pipeline's retrieval reproduces the frozen evaluation exactly.

### Final evaluation (run once, in this order; nothing is changed afterwards)

Code frozen at commit `d72ce5e`.

1. `fit_tae_r_topic_models.py --stages assign_final --allow-final --source-dir <tae-r-topics-v1>` for H2 and K2:
   label the 56,680 final-corpus paragraphs, embed and label the 11,976 final_eval questions.
2. `tae_r_router.py --final --allow-final` with the saved predictors (H2 primary, K2 secondary): every method
   on all 11,976 final_eval questions; AllGold@5/10, Recall@5/10, eligibility, cost; paired bootstrap 95% CI
   and McNemar against unfiltered and against strict; by question type where available.
3. `controlled_at_rag.py --split final_eval --allow-final --question-ids e2e_500_ids.txt`, systems original,
   nofilter, tae_r (H2). Primary end-to-end analysis: all 500 questions if they complete; if the runs cannot
   finish, the nested e2e_300 is reported instead (declared here, before any run). Measures: EM, F1,
   errors, first-retrieval AllGold@5, iterations, LLM calls, similarity computations, seconds; paired
   bootstrap CIs on EM and F1.
4. Back up every output with SHA-256 before analysis.

## 18. Final retrieval results (13 November 2026, run once at commit `857295b`)

The session was restarted by mistake before the first final run printed anything; no output was seen. The
run below is the first and only one whose results were viewed (deterministic code and inputs).

Final assignment: 11,976 final_eval questions; 56,680 final-corpus paragraphs. H2: corpus outliers 55.66%,
question outliers 66.51%. K2: no outliers.

### H2 (primary), 11,976 questions, saved predictor (no retraining)

| Method | AllGold@5 | Recall@5 | AllGold@10 | Searched share | Similarity computations |
|---|---:|---:|---:|---:|---:|
| Strict (original AT-RAG) | 7.08% | 30.83% | 9.74% | 0.373 | 21,134 |
| Fixed three | 8.07% | 32.61% | 11.12% | 0.377 | 21,355 |
| TAE V1 | 12.50% | 40.63% | 17.13% | 0.668 | 37,848 |
| TAE V2 | 14.21% | 44.01% | 19.36% | 0.788 | 44,645 |
| **TAE-R** | **16.52%** | **48.72%** | **22.44%** | 0.868 | 56,996 |
| TAE-R-P1 | 16.38% | 48.32% | 22.34% | 0.975 | 55,560 |
| Unfiltered | 16.65% | 48.88% | 22.68% | 1.000 | 56,680 |
| Oracle (upper bound) | 20.87% | 52.24% | 27.05% | 0.453 | 25,652 |

Comparisons on AllGold@5 (paired bootstrap 95% CI, exact McNemar):

| Comparison | Difference | 95% CI | Helps / hurts | p | Decision (section 7 rule) |
|---|---:|---|---|---:|---|
| TAE-R vs strict | +9.44 pt | [+8.87, +10.03] | 1,233 / 102 | <1e-200 | better |
| TAE-R vs unfiltered | -0.13 pt | [-0.23, -0.03] | 10 / 25 | 0.017 | equivalent (within +/-1 pt) |
| TAE-R-P1 vs unfiltered | -0.27 pt | [-0.37, -0.18] | 2 / 34 | <1e-7 | equivalent |
| TAE V2 vs strict | +7.13 pt | [+6.60, +7.66] | 956 / 102 | <1e-170 | better |
| Strict vs unfiltered | -9.57 pt | [-10.15, -8.98] | 111 / 1,257 | <1e-200 | worse |
| Oracle vs unfiltered | +4.22 pt | [+3.86, +4.58] | 505 / 0 | <1e-150 | better |

The TAE-R deficit against unfiltered search is statistically detectable at this sample size (p = 0.017) but
negligible in size (0.13 points) and inside the pre-declared equivalence margin.

### K2 (secondary)

Strict 3.38%; TAE-R 16.44% (vs strict +13.06 pt [+12.42, +13.70], 1,614 / 50; vs unfiltered -0.21 pt
[-0.32, -0.10], 9 / 34, equivalent); TAE-R-P1 16.51% (equivalent); unfiltered 16.65%; oracle 26.77% at
searched share 0.016 (+10.12 pt over unfiltered).

## 19. Post-hoc TAE-R+ exploration (declared 13 November 2026, after the final v1 retrieval run)

Status: post-hoc. The frozen v1 results of section 18 remain the primary, confirmatory result and are not
changed. Any TAE-R+ result is reported separately and labelled post-hoc.

Rules (script `scripts/tae_r_plus_explore.py`, commit `c790d0a`):

1. Data: validation fold only, split by a fixed hash (`sha256("tae-r-plus:" + question_id)` parity) into
   TUNE and CONFIRM halves. router_train is used only to train predictors, as in v1.
2. Variant families: soft topic boosting (bonus l x P(S3 adequate) for the probe's top-3 topics,
   l in 0.01-0.08); topic-diverse top-k (at most 1, 2 or 3 paragraphs per topic); their combination;
   probe-mass coverage filter (shares 0.5-0.9); the v1 design with a gradient-boosting predictor.
3. Selection: the single best variant on TUNE by AllGold@5 (ties: Recall@5, then lower searched share).
4. Confirmation: only the chosen variant is scored on CONFIRM, against unfiltered and frozen TAE-R
   (paired bootstrap 95% CI, McNemar).
5. Final: if and only if the chosen variant's CONFIRM interval against unfiltered lies above 0, it is run
   once on final_eval with the same retrieval evaluation as section 18, reported as TAE-R+ (post-hoc).
   Otherwise no further final_eval run is made and the exploration is reported as a negative result.

### TAE-R+ exploration result (13 November 2026, rules above, commit `4f9c92d`)

H2 tune half (2,288 questions): unfiltered had the highest AllGold@5 (17.15%); best non-baseline variant
diverse(3) 17.06%; soft boosting and frozen TAE-R 16.97%; coverage filters and the gradient-boosting predictor
lower. Chosen: diverse(3). Confirm half: diverse(3) 15.86% vs unfiltered 15.42% (+0.43 pt, CI [-0.09, +0.96],
24 / 14) and vs frozen TAE-R 15.38% (+0.48 pt, CI [-0.04, +1.04], 26 / 15).

K2 tune half: chosen diverse(3) 17.41% (unfiltered 17.15%). Confirm half: diverse(3) 15.64% vs unfiltered 15.42%
(+0.22 pt, CI [-0.13, +0.56], 11 / 6) and vs frozen TAE-R 15.25% (+0.39 pt, CI [0.00, +0.78], 15 / 6).

**Outcome: the condition of rule 5 is not met for either model, so TAE-R+ is not run on final_eval.** The
exploration is reported as a negative result: none of the pre-retrieval topic signals tried (probe topic
mass, soft boosting, coverage filtering, a stronger predictor) yields a reliable gain over unfiltered dense
retrieval, despite the oracle headroom of +4.2 (H2) / +10.1 (K2) points on the final set. Topic diversity in
the top-k shows a small, non-significant positive trend.

## 20. Final end-to-end results (13 November 2026, run once, plan of section 17)

`scripts/controlled_at_rag.py` at commit `f9d7d88`; final_eval e2e_500 (nested e2e_300 ordered first;
all 500 completed, so the 500-question analysis is primary as declared); `qwen2.5:7b-instruct-q8_0`
(digest `2d9500c948416525`), temperature 0, seed 42, clarified graders, k = 5, at most 5 iterations;
H2 topics; saved TAE-R predictor. 1,500 runs, 4 workers.

| System | EM | F1 | Errors | First-retrieval AllGold@5 | Mean iterations | Mean LLM calls | Mean similarity computations | Mean s* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original AT-RAG (strict) | 17.4% | 24.7% | 9 | 6.2% | 4.92 | 11.20 | 27,969 | 23.1 |
| AT-RAG without filter | 28.8% | 36.3% | 11 | 16.4% | 4.91 | 11.30 | 83,433 | 24.4 |
| AT-RAG with TAE-R | 29.6% | 36.4% | 10 | 16.4% | 4.92 | 11.31 | 83,442 | 20.3 |

\* Wall-clock seconds with four concurrent runs sharing one GPU; not a controlled latency measurement and
not used for any claim. Errors (output-parsing failures) score 0.

Paired comparisons over the 500 questions (bootstrap 95% CI, 10,000 resamples, seed 42; exact McNemar):

| Comparison | EM difference | 95% CI | Helps / hurts | p | F1 difference | 95% CI |
|---|---:|---|---|---:|---:|---|
| TAE-R vs original | +12.2 pt | [+8.4, +16.0] | 81 / 20 | 6.9e-10 | +11.7 pt | [+8.1, +15.4] |
| No filter vs original | +11.4 pt | [+7.6, +15.4] | 79 / 22 | 1.0e-8 | +11.5 pt | [+7.8, +15.2] |
| TAE-R vs no filter | +0.8 pt | [-1.4, +3.0] | 17 / 13 | 0.59 | +0.2 pt | [-1.9, +2.3] |

First-retrieval AllGold@5: TAE-R vs original +10.2 pt [+7.6, +13.0] (53 / 2); TAE-R and no filter identical on all
500 questions.

Outcome: at answer level TAE-R is significantly better than the original AT-RAG and not significantly
different from AT-RAG without filtering, consistent with the retrieval results of section 18.

Backup (private Kaggle dataset `bandlahemanth/tae-r-final-v1`, new version with the end-to-end outputs, LLM
cache and exploration reports): records.jsonl `0f783d84c9e5419a4093df23a9adda7d0ed6df64bfa6d0ed63d79987e6e9d42e`;
summary.json `abec2884574c9c73ed466570f616a241e488b82afb4b110520a8ebf466b55f06`; final_retrieval_H2.json
`942aa6119e279be5265064c229660321a406c0e01d11701f3c338d4bb4bee62e`; final_retrieval_H2.questions.jsonl
`bfdba9516162c8d81652321ed85fa2578f10d68278d3589e036a5b2765aa742f`; final_retrieval_K2.json
`5b4fd440ff17d6889a9197e443abc4b63be5079cf0d553e11a42682ec04ded34`; final_retrieval_K2.questions.jsonl
`73fa8c6362eb7dad689453b7e5632973a19478e364e4ca39ee51712f38e77c09`.


## 21. Descriptive analysis of the frozen final outputs (14 November 2026)

Script `scripts/analyze_final_results.py` (commit `1f177a9`). It reads only the per-question outputs of
sections 18 and 20; it runs no retrieval and no LLM call, selects nothing and tunes nothing. Question types come
from the raw 2WikiMultiHopQA `dev.json` (12,576 questions, SHA-256 prefix `21b0a6ffef454f88`, from the repository's
`download/raw_data.sh` link), joined on `question_id = _id`; all 11,976 final_eval questions matched.

**Gold availability** (share of questions whose gold paragraphs all lie inside the set a method searches; the
ceiling on its AllGold): H2 strict 31.50%, fixed three 36.29%, TAE V1 72.07%, TAE V2 82.55%, TAE-R 96.44%,
TAE-R-P1 97.01%, unfiltered and oracle 100%. K2: strict 9.86%, TAE-R 96.26%, TAE-R-P1 99.67%. The original
single-topic filter removes at least one gold paragraph before ranking for 68.5% (H2) / 90.1% (K2) of questions.

**TAE-R routes (H2).** S1 for 559 questions (4.67%; route adequate 78.89%; AllGold@5 21.11% vs 22.18% unfiltered on the
same questions), S3 for 3,038 (25.37%; adequate 89.86%; 20.87% vs 21.17%), unfiltered for 8,379 (69.96%; S3 would have
been adequate for 60.53% of them). The router is conservative: it rarely filters, and when it does its loss against
unfiltered search comes from the 10-21% of filtered routes that are inadequate.

**Oracle gap (H2).** 505 questions (4.22%) are fully retrieved by the oracle topic filter but not by unfiltered
search; TAE-R solves 10 of them, having routed 378 to unfiltered, 117 to S3 and 10 to S1 (gold spans 1 topic in 258,
2 topics in 247). K2: 1,212 questions (10.12%), TAE-R solves 9. The unrealised headroom lies in recognising when a
filter would help, not in the filters themselves.

**Question types (H2, AllGold@5 strict / TAE-R / unfiltered / oracle).** Comparison (2,891; 2 gold paragraphs):
14.87 / 44.79 / 45.07 / 54.79. Compositional (4,999; 2 gold): 5.86 / 9.82 / 9.90 / 13.26. Inference (1,458; 2 gold):
8.57 / 13.24 / 13.44 / 17.28. Bridge comparison (2,628; 4 gold paragraphs each): 0.00 for every method including the
oracle (AllGold@10 at most 0.08%), while mean gold hits@5 are strict 0.907, TAE-R 1.490, unfiltered 1.490, oracle
1.564. AllGold@5 is therefore structurally unattainable for bridge-comparison questions with a single dense query
(two of the four gold paragraphs are second-hop entities the question does not describe); this caps overall AllGold@5
at 78.06% for every method and is reported as a property of the metric, not of any router. TAE-R improves on strict in
every type; K2 shows the same pattern (comparison: strict 4.77, TAE-R 44.38, oracle 69.35).

**End-to-end (500 questions).** EM given that the first retrieval held all gold paragraphs vs not: original
58.06% (n = 31) vs 14.71% (n = 469); no filter 73.17% (n = 82) vs 20.10%; TAE-R 76.83% (n = 82) vs 20.33%. Retrieval
completeness is the main driver of answer correctness, and TAE-R gives complete first retrieval for 82 questions against
31 for the original. Of the 81 questions TAE-R answers correctly and the original does not, 32 have a better first
retrieval under TAE-R and 49 the same AllGold status (both incomplete; later rewrites and partial hits differ); of the
20 the other way, 19 have the same status. Iteration cap reached: original 97.6%, no filter 96.8%, TAE-R 97.2% (the
grader behaviour of section 13). Output-parsing failures: 9 / 11 / 10, all `OutputParserError`. EM by type
(original / no filter / TAE-R): bridge comparison (100) 31.0 / 45.0 / 42.0; comparison (111) 36.9 / 64.0 / 67.6;
compositional (217) 4.6 / 9.2 / 9.2; inference (72) 6.9 / 11.1 / 15.3. TAE-R first-retrieval routes: unfiltered 343,
S3 132, S1 25.

Outputs in `/kaggle/working/analysis_v1/`: `analysis.json` (with fixed-hash examples), `tables.tex` (booktabs),
`cost_accuracy_{H2,K2}.{pdf,png}`, `by_type_{H2,K2}.{pdf,png}`; backed up with the faithful reproduction and latency
results (hashes recorded with that backup).

## 22. Faithful reproduction and controlled latency (14-15 November 2026)

### Faithful reproduction of the released AT-RAG

`scripts/smoke_test_original_at_rag.py` at commit `071ab36` (same driver as section 13, resumable output only):
`models/AT_RAG.py` unedited, released settings (temperature 0.7 default, released grader prompts, k = 5,
max_iter = 5), the supplied original BERTopic model, the original store built from the 5,000 context occurrences
of `test_subsampled.jsonl` (MiniLM embeddings), all 500 test_subsampled questions; the only substitution is the LLM
(`qwen2.5:7b-instruct-q8_0`, digest `2d9500c948416525`, served under the name `gpt-4o`). The first attempt
(14 November, afternoon) was lost at 231 / 500 questions when the interactive session ended; it was rerun from the
start in a new session, and only the complete rerun is reported.

| Questions | EM | F1 | Errors | Mean iterations | Mean LLM calls | Question topic -1 |
|---:|---:|---:|---:|---:|---:|---:|
| 500 | 22.0% | 30.0% | 15 | 4.83 | 10.99 | 47 |

This confirms that the released pipeline runs end to end with the substituted LLM. It is not comparable with
section 20 (different question set; a 5,000-paragraph store that contains every gold paragraph, versus the
56,680-paragraph final corpus; temperature 0.7 versus 0; released versus clarified graders) and not comparable with
the paper's scores (GPT-4o generator; GPT-4 judge on a 0-10 scale, not EM).

### Controlled retrieval latency

`scripts/measure_retrieval_latency.py` at commit `071ab36`: H2, validation corpus (56,655 paragraphs), first 1,020
validation questions (20 warm-up, 1,000 timed), one CPU thread for BLAS and torch, MiniLM on CPU, k = 5, run after the
reproduction had finished (quiet machine). Mean milliseconds per question:

| Method | Total | Without embedding | Embed | Topic inference | Membership | Route | Scan | Rank |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Unfiltered | 27.12 | 7.67 | 19.45 | - | - | - | 7.42 | 0.24 |
| Strict (original) | 29.04 | 9.58 | 19.45 | 6.55 | - | - | 2.93 | 0.11 |
| TAE V1 | 30.96 | 11.51 | 19.45 | 6.55 | - | - | 4.80 | 0.16 |
| TAE V2 | 68.78 | 49.33 | 19.45 | 6.55 | 35.58 | 1.15 | 5.86 | 0.19 |
| TAE-R | 35.29 | 15.84 | 19.45 | 6.55 | - | 1.68 | 7.40 | 0.22 |
| TAE-R-P1 | 34.98 | 15.53 | 19.45 | 6.55 | - | 1.56 | 7.35 | 0.08 |

TAE-R adds about 6 ms per question over the original filter and about 8 ms over unfiltered search, negligible against
the end-to-end LLM time (about 16-24 s per question). At this corpus size topic filtering saves no time: a full exact
scan costs about 7 ms.

Verification issue found: the run's self-check reported top-k differences from the reference ranking for 27
(unfiltered), 23 (strict) and 23 (TAE V1) of 1,000 questions, and did not check the other three methods. Cause: the
timed top-k function did not break exact score ties by index (exact ties arise from paragraphs with identical
embeddings); fixed and extended to check all six methods at commit `c015706`. Timing is unaffected in substance;
the accuracy results (sections 18 and 20) use the evaluation code, not this script. A verified rerun is to be recorded
below.

Backup: private Kaggle dataset `bandlahemanth/tae-r-extras-v1` (faithful_v1, analysis_v1, latency_v1 and
`SHA256SUMS.json` with full hashes). SHA-256 prefixes: faithful_500.json `3ab64459aa56d8f2`,
faithful_500.partial.jsonl `83af1bb9e032fe69`, run.log `434bb9e1c364cdbc`, analysis.json `21547bccf6576e2a`,
tables.tex `656f1af6684307c1`, cost_accuracy_H2.pdf `c1c5f994f955d322`, by_type_H2.pdf `0d726adb20ccaf61`,
latency_H2_validation.json `09cfd4a9e55f556d`. Raw 2Wiki dev.json (not backed up; re-downloadable) SHA-256 prefix
`21b0a6ffef454f88`.

## 23. Amendment v2.0: replication on HotpotQA and MuSiQue (17 November 2026, before any of their data was used)

Written before any HotpotQA or MuSiQue split, corpus, embedding or result exists. Purpose: test whether the
section 18/20 findings generalise beyond 2WikiMultiHopQA. Nothing is selected or tuned on the new datasets.

**Data.** The same processed archive (Google Drive `1t2BjJtsejSIUZI54PKObMFG6_wMMG3bC`, archive SHA-256
`271fff07efb120a71739c89ab69ab10f4c00059e74b2f7b451a607158c364906`), re-downloaded on 16 November; its four 2Wiki
files are byte-identical to the audited Day-0 files (section 1). HotpotQA: train 90,447, dev 7,405 questions;
MuSiQue: train 19,938, dev 2,417; each with dev_subsampled (100) and test_subsampled (500). Backed up as the private
Kaggle dataset `bandlahemanth/atrag-processed-hotpot-musique-v1` with SHA-256 per file.

**Fixed pipeline** (`scripts/run_replication.py`; every rule below is in its code):
1. Splits: the v1 builder, seed 20261110. exposed = dev_subsampled ∪ test_subsampled; final_eval = dev minus
   exposed. router_train + validation = |dev| (the 2Wiki pool-scale parity), divided in the 2Wiki ratio
   8,000 : 4,576: HotpotQA 4,711 / 2,694, MuSiQue 1,538 / 879. e2e_300 and e2e_500 nested in final_eval.
2. Corpora: the v1 builder, title exclusion `evaluation_and_heldout`. If the topic-fitting population exceeds
   300,579 paragraphs (the 2Wiki size), it is reduced to the first 300,579 in seeded SHA-256 order (seed 20261110),
   for comparable topic granularity and memory.
3. Embeddings: the v1 encoder and settings (all-MiniLM-L6-v2 @ `1110a243`, normalised, max length 256, batch 128).
4. Topic model: the frozen H2 settings only (shared 5-D UMAP, cosine, 15 neighbours, seed 42; HDBSCAN min cluster
   100, min samples 10). No candidate comparison and no K2 on the new datasets.
5. TAE-R: the frozen section-14 design and training procedure (15 features, two logistic regressions, thresholds
   by the same out-of-fold rule on router_train).
6. Validation results are computed and reported for comparability only; no decision depends on them. The pipeline
   continues to the final stage regardless of their values.
7. Final: retrieval on final_eval with the saved predictor, run once per dataset; same metrics and statistics as
   section 18 (paired bootstrap 10,000 / seed 42, exact McNemar, ±1-point equivalence margin).

**End-to-end** (if time allows, HotpotQA first): the section-20 controlled pipeline unchanged (same LLM digest,
prompts, temperature 0, seed 42, clarified graders), on e2e_300; e2e_500 only if 300 completes with time to spare.

**Hypotheses, stated before the runs.** H1: strict AllGold@5 is below unfiltered (the filter loses evidence).
H2: TAE-R is better than strict. H3: TAE-R is equivalent to unfiltered (±1 point). Each is reported as confirmed or
not, whatever the outcome.

**Dropped (future work):** TAE-R v2 with hop-aware re-probing, for lack of time before the 23 November deadline.
The stronger-retriever check on 2Wiki is optional and, if run, is retrieval-only with the same rules.

Driver tested end to end on a synthetic dataset (`tests/test_run_replication.py`).

### Verified latency rerun (16-17 November 2026)

Same measurement at commit `baeecce` (tie-safe top-k, all six methods checked): **0 top-k mismatches against the
reference for every method**. Mean ms per question (total / without embedding / topic / membership / route / scan):
unfiltered 27.16 / 7.93 / - / - / - / 7.71; strict 28.59 / 9.35 / 6.28 / - / - / 2.96; TAE V1 30.66 / 11.42 / 6.28 /
- / - / 5.00; TAE V2 69.06 / 49.83 / 6.28 / 36.07 / 1.19 / 6.11; TAE-R 35.14 / 15.90 / 6.28 / - / 1.68 / 7.73;
TAE-R-P1 34.79 / 15.55 / 6.28 / - / 1.55 / 7.64 (embedding 19.24 for all). Within 0.5 ms of the first run, which
confirms its timings. This verified run is the one reported. Backup: private Kaggle dataset
`bandlahemanth/tae-r-extras-v2`, latency_H2_validation.json SHA-256 `7f6e984efe929f5c5d6e3588e32edbe2854751edc9721ec8990af55a8c1518fe`.

### Replication run 1 (17 November 2026, 19:08 UTC on 16 Nov): MuSiQue complete, HotpotQA stopped before embedding

One committed Kaggle run (commit `3219163`) processed both datasets in turn.

**HotpotQA stopped at the embedding-input step, before any embedding, topic model, router or result existed.**
Splits (router_train 4,711, validation 2,694, final_eval 6,805) and corpora (topic-fitting population 385,190 before the
cap, 300,579 after; validation corpus 66,378, final corpus 66,609 paragraphs) were built; then
`prepare_tae_r_embedding_input.py` refused: "topic_fit_population.jsonl: count differs from manifest". Cause: it split
records with `str.splitlines()`, which also breaks at U+2028, U+0085 and similar characters that `json.dumps(...,
ensure_ascii=False)` leaves inside paragraph texts; some HotpotQA paragraphs contain them (no 2Wiki paragraph did, so
2Wiki outputs are unaffected). Fixed to split on "\n" only; a unit test and the end-to-end replication test now include
such a text and reproduce the refusal before the fix. Because HotpotQA produced no result of any kind, it is rerun
from the start under the unchanged amendment-v2.0 rules.

**MuSiQue completed all stages**; its results are recorded in the next subsection.

### Replication results (amendment v2.0; each final set run once)

**MuSiQue** (run 1, commit `3219163`; dev 2,417 → router_train 1,538, validation 879, final_eval 1,817). Embedding on
`cuda:0`. TAE-R thresholds 0.75 / 0.75 (TAE-R-P1 0.45 / 0.45). Final AllGold@5: strict 6.16%, fixed three 6.22%,
TAE V1 7.87%, TAE V2 8.97%, TAE-R-P1 10.02%, **TAE-R 10.29%**, unfiltered 10.29%, oracle 12.49%.
TAE-R vs strict +4.13 pt [+3.03, +5.28], 93 / 18, p = 2.3e-13 (better). TAE-R vs unfiltered 0.00 pt [0.00, 0.00],
0 / 0 (identical on all 1,817 questions; equivalent), although TAE-R filtered 921 of them (routes: unfiltered 896,
S3 894, S1 27): every filtered route kept the top 5 unchanged. Strict vs unfiltered −4.13 pt, 18 / 93. Oracle vs
unfiltered +2.20 pt, 40 / 0. Validation (879): TAE-R 11.72%, unfiltered 11.83%, strict 4.89%, oracle 15.47%.
Backup: `bandlahemanth/tae-r-rep-musique-v1`.

**HotpotQA** (run 2, commit `6967568`; dev 7,405 → router_train 4,711, validation 2,694, final_eval 6,805; fitting
population 385,190 → capped 300,579; validation corpus 66,378, final corpus 66,609; 423,758 paragraphs embedded on
CUDA; 45 min). TAE-R thresholds 0.80 / 0.85 (TAE-R-P1 0.45 / never). Final AllGold@5: strict 16.44%, fixed three
18.99%, TAE V1 24.79%, TAE V2 29.76%, TAE-R-P1 34.83%, **TAE-R 34.83%**, unfiltered 35.03%, oracle 40.22%.
TAE-R vs strict +18.38 pt [+17.38, +19.41], 1,339 / 88, p = 7.8e-288 (better). TAE-R vs unfiltered −0.21 pt
[−0.34, −0.09], 3 / 17, p = 0.0026 (equivalent within ±1 pt). Strict vs unfiltered −18.59 pt, 90 / 1,355. Oracle vs
unfiltered +5.19 pt, 353 / 0. Validation (2,694): TAE-R 34.78%, unfiltered 34.97%, strict 16.63%, oracle 40.87%.
Backup: `bandlahemanth/tae-r-rep-hotpotqa-v1`.

**Pre-stated hypotheses:** H1 (strict below unfiltered), H2 (TAE-R better than strict) and H3 (TAE-R equivalent to
unfiltered within ±1 pt) are confirmed on both datasets, as on 2WikiMultiHopQA.

Note on the run-1 log: an interactive execution of the same cell in the notebook editor (18:57 UTC, 16 Nov) stopped at
the same HotpotQA error and was cancelled about two minutes into MuSiQue, before any MuSiQue result; only the committed
run reached results.

### HotpotQA end-to-end (e2e_300, run once; 18-19 November 2026)

Section-20 controlled pipeline unchanged (commit `acbafad`, `--replication-work-dir` on the `tae-r-rep-hotpotqa-v1`
backup; qwen2.5:7b-instruct-q8_0 digest `2d9500c948416525`, temperature 0, seed 42, clarified graders, k = 5, at most
5 iterations, 4 workers). 900 runs, all completed (5,143 s).

| System | EM | F1 | Errors | First-retrieval AllGold@5 | Mean iterations | LLM calls | Similarity comp. |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original (strict) | 29.3% | 38.6% | 8 | 19.0% | 4.77 | 10.99 | 25,241 |
| No filter | 35.7% | 46.1% | 7 | 38.3% | 4.74 | 11.02 | 99,247 |
| TAE-R | 35.0% | 45.1% | 5 | 38.0% | 4.80 | 11.08 | 96,763 |

Paired (10,000 bootstrap resamples, seed 42; exact McNemar): TAE-R vs original EM +5.67 pt [+0.67, +10.67], 39 / 22,
p = 0.040 (significant); F1 +6.53 [+1.59, +11.47]; first-retrieval AllGold@5 +19.0 pt [+14.0, +24.3], 66 / 9.
No filter vs original EM +6.33 [+1.33, +11.33], 40 / 21, p = 0.020. TAE-R vs no filter EM −0.67 [−3.67, +2.33],
10 / 12, p = 0.83 (not significant); first retrieval −0.33 [−1.0, 0.0], 0 / 1. The answer-level gain over the original
replicates on HotpotQA, smaller than on 2Wiki (+12.2) and with a wider interval (300 questions). Backup:
`bandlahemanth/tae-r-rep-hotpotqa-e2e-v1`.

### MuSiQue end-to-end (e2e_300, run once; 21-22 November 2026)

Same pipeline and settings as the HotpotQA end-to-end run (commit `acbafad`, on the `tae-r-rep-musique-v1` backup).
Version 4 of the notebook was cancelled by the user before it produced any output; Version 5 is the only run.
900 runs, all completed (5,811 s).

| System | EM | F1 | Errors | First-retrieval AllGold@5 | Mean iterations | LLM calls | Similarity comp. |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original (strict) | 7.3% | 15.5% | 4 | 5.0% | 4.89 | 11.22 | 8,334 |
| No filter | 9.3% | 17.2% | 6 | 8.3% | 4.81 | 11.11 | 30,665 |
| TAE-R | 8.3% | 17.7% | 5 | 8.3% | 4.83 | 11.11 | 30,146 |

Paired: TAE-R vs original EM +1.0 pt [−2.3, +4.3], 15 / 12, p = 0.70 (**not significant**); F1 +2.2 [−1.5, +6.0];
first-retrieval AllGold@5 +3.3 pt [+0.7, +6.3], 14 / 4, p = 0.031 (significant). No filter vs original EM +2.0
[−1.7, +5.7], p = 0.36. TAE-R vs no filter EM −1.0 [−2.7, +0.3], p = 0.38; identical first retrieval on all 300.
On MuSiQue the retrieval gain is significant but does not translate into a significant answer-level gain: every
system is near the floor (EM 7-9%, complete first evidence for 5-8% of questions), and 300 questions cannot resolve
a difference of this size. Reported as such. Backup: `bandlahemanth/tae-r-rep-musique-e2e-v1`.

### Descriptive analysis of the replications (22 November 2026)

`scripts/analyze_final_results.py` at commit `8017393` on the frozen outputs (no new retrieval or LLM call). Types:
HotpotQA's own `type` field (bridge / comparison); MuSiQue's hop count from its question-ID prefix.
Backup: `bandlahemanth/tae-r-rep-analysis-v1`.

**Gold availability** (all gold paragraphs inside the searched set): HotpotQA strict 36.22%, fixed three 43.42%,
TAE V1 65.22%, TAE V2 81.44%, TAE-R 94.67%, TAE-R-P1 99.34%; MuSiQue strict 30.21%, fixed three 34.89%, TAE V1 65.82%,
TAE V2 81.40%, TAE-R 92.85%, TAE-R-P1 95.76% (unfiltered and oracle 100%). As on 2Wiki (31.50%), the strict filter
removes needed evidence for about two-thirds of questions before ranking.

**TAE-R routes.** HotpotQA: S1 79 (1.16%, adequate 87.34%), S3 4,339 (63.76%, adequate 91.86%), unfiltered 2,387
(35.08%; S3 adequate for 72.98% of them). MuSiQue: S1 27 (adequate 77.78%), S3 894 (adequate 86.13%), unfiltered 896
(S3 adequate for 59.82%). TAE-R filters far more on HotpotQA (65%) and MuSiQue (51%) than on 2Wiki (30%).

**Oracle gap.** HotpotQA 353 questions (5.19%), TAE-R solves 3 (routes: unfiltered 184, S3 169). MuSiQue 40 (2.20%),
TAE-R solves 0.

**By type (AllGold@5 strict / TAE-R / unfiltered / oracle).** HotpotQA bridge (5,421): 13.43 / 29.28 / 29.44 / 34.46;
comparison (1,384): 28.25 / 56.58 / 56.94 / 62.79. MuSiQue 2-hop (946): 10.78 / 18.50 / 18.50 / 21.88; 3-hop (576):
1.74 / 2.08 / 2.08 / 3.30; 4-hop (295): 0.00 / 0.00 / 0.00 / 0.34. Mean gold hits@5 (strict / TAE-R): HotpotQA
bridge 0.750 / 1.183, comparison 0.980 / 1.490; MuSiQue 2-hop 0.67 / 1.01, 3-hop 0.819 / 1.184, 4-hop 0.583 / 0.936.
Complete evidence with a single dense query collapses as the number of hops grows, for every method, while TAE-R
still retrieves more gold paragraphs than strict at every hop count.

**End-to-end, EM given complete first evidence vs not** (original / no filter / TAE-R): HotpotQA 56.1% (n = 57) vs
23.1%; 53.9% (115) vs 24.3%; 53.5% (114) vs 23.7%. MuSiQue 26.7% (15) vs 6.3%; 32.0% (25) vs 7.3%; 32.0% (25) vs 6.2%.
EM by type (original / no filter / TAE-R): HotpotQA bridge (230) 24.8 / 33.9 / 32.6, comparison (70) 44.3 / 41.4 /
42.9; MuSiQue 2-hop (148) 8.8 / 11.5 / 9.5, 3-hop (100) 7.0 / 10.0 / 10.0, 4-hop (52) 3.8 / 1.9 / 1.9.

## 24. Amendment v3.0: hop-aware TAE-R (TAE-R-H), declared 22 November 2026 before any implementation or result

**Motivation (from sections 21-23).** On every dataset the remaining failures are second-hop paragraphs that the
question does not name: AllGold@5 is 0% for 2Wiki bridge comparison and MuSiQue 4-hop, and falls from 18.5% (2-hop)
to 2.1% (3-hop) on MuSiQue, while gold hits@5 stay well above zero. A single dense query cannot reach them.

**Method (fixed now).** For a question q (unit embedding e_q):
1. Hop 1 is TAE-R v1 unchanged: route S1 / S3 / unfiltered with the saved predictor; ranked list R1.
2. Keep the top `a` paragraphs of R1.
3. For each of the top `B` paragraphs p of R1, a second-hop query e2 = normalise(e_q + λ·e_p) (vector composition of
   the question with what was found; no re-encoding).
4. Hop-2 search with e2 over the corpus, excluding the kept paragraphs. Two arms:
   - **TAE-R-H (topics):** e2 is routed by the same TAE-R procedure and saved predictor (Probe-1 and Probe-2 features
     computed from e2; the HDBSCAN label features are the question's), and ranked within the routed topics;
   - **Hop-2 without topics (ablation):** e2 searches the whole corpus.
5. Final top 5 = the `a` kept paragraphs, then the best (5 − a) hop-2 candidates by their best hop-2 score over the
   B queries (ties by paragraph index); if fewer, filled from R1.

Cost counts every similarity computed (hop-1 scan and centroids, plus per hop-2 query one scan, plus centroids for the
topic arm).

**Configuration grid (8 per arm):** λ ∈ {0.5, 1.0}, B ∈ {1, 2}, a ∈ {2, 3}; selected **on the
2WikiMultiHopQA validation fold only** (4,576 questions), separately for each arm, by AllGold@5, ties by Recall@5,
then fewer similarity computations, then smaller λ, B, a. The chosen configuration of each arm is frozen in
`selection.json` and applied unchanged to all three datasets; no HotpotQA or MuSiQue data is used for selection.

**Final evaluation:** each arm's frozen configuration once on each final set (2Wiki 11,976; HotpotQA 6,805; MuSiQue
1,817), with strict, unfiltered and TAE-R v1 from the same scans; AllGold@5 and Recall@5; paired bootstrap 95% CI
(10,000 resamples, seed 42) and exact McNemar; ±1-point equivalence margin; results by question type.

**Hypotheses, stated now.** H4: TAE-R-H is better than unfiltered single-hop search (CI above 0). H5: TAE-R-H versus
hop 2 without topics: better, equivalent or worse, reported whichever it is. H6: the gain is largest on multi-hop
types (2Wiki bridge comparison / compositional, MuSiQue 3- and 4-hop). Negative outcomes are reported as such.

**End-to-end** with TAE-R-H only if H4 holds on at least two datasets and time allows (same controlled pipeline,
e2e_300); otherwise retrieval only.

## 25. Amendment v4.0: a stronger retrieval backbone for every method (declared 23 November 2026, before implementation)

**Motivation.** Absolute scores are limited by the small MiniLM retriever. Modern RAG systems use a stronger dense
encoder and a cross-encoder reranker. The question is whether TAE-R's advantage over the original filter persists
with such a backbone, and how far absolute scores rise. The backbone is applied identically to every method.

**What stays frozen.** Topic models, topic labels of every paragraph and question, and every routing decision (strict,
TAE-R, TAE-R-P1, oracle) are taken unchanged from the frozen per-question outputs of sections 18 and 23. Only the
ranking inside each method's allowed set changes.

**Backbone.** Passage text = its title(s) and paragraph ("title. text"; multiple titles joined by " / "). For each
question and method: dense scores of the question against every allowed paragraph (exact search), the top R by dense
score, then optionally reranked by a cross-encoder on (question, passage); the top 5 are reported. Encoder query and
passage prefixes as their model cards prescribe. All model revisions are recorded at run time.

**Selection on the 2WikiMultiHopQA validation fold only** (4,576 questions, 56,655 paragraphs), using **unfiltered
search** as the method-neutral objective (AllGold@5; ties by Recall@5, then lower cost):
- dense encoder ∈ {`BAAI/bge-base-en-v1.5`, `intfloat/e5-base-v2`};
- reranker ∈ {none, `cross-encoder/ms-marco-MiniLM-L-12-v2`, `BAAI/bge-reranker-base`};
- rerank depth R ∈ {20, 50} (when a reranker is used).
The chosen backbone is frozen in `backbone_selection.json` and applied unchanged to all three datasets.

**Final evaluation, once per dataset:** strict, unfiltered, TAE-R, TAE-R-P1 and oracle with the frozen backbone (dense
only and dense + reranker both reported); same statistics as section 18. **Hypotheses:** H7: with the strong backbone
TAE-R is better than strict on all three datasets; H8: TAE-R is equivalent to unfiltered (±1 point); H9: absolute
AllGold@5 rises for every method. **End-to-end** with the backbone on the existing e2e_500 (2Wiki) / e2e_300 sets
for original, no filter and TAE-R if time allows, unchanged otherwise.

### Backbone results (run once; Kaggle notebook `TAE-R-backbone`, version "backbone v2", 27-28 November 2026)

Code at commit `4a072e1`; GPU T4 x2; 35,319 s. Version "backbone v1" stopped before any computation (dataset mount
path not found); v2 is the only run that computed anything. Output archive `backbone_results.tgz`, SHA-256
`90b72a12bd2a6916de8a47d7c0ede684584caa55cf13d2abd69c1f14664d83d2`.

**Selection (2Wiki validation, 4,576 questions, unfiltered search), AllGold@5 / Recall@5:**

| Encoder | none | MiniLM-L12 R=20 | MiniLM-L12 R=50 | bge-reranker R=20 | bge-reranker R=50 |
|---|---:|---:|---:|---:|---:|
| bge-base-en-v1.5 | 35.77 / 64.61 | 36.08 / 65.66 | 36.25 / 66.05 | 37.94 / 66.58 | 37.94 / 66.96 |
| e5-base-v2 | 35.53 / 64.50 | 36.76 / 65.77 | 36.63 / 66.07 | **38.29** / 66.50 | 38.18 / 66.88 |

Chosen and frozen: **e5-base-v2 + bge-reranker-base, R = 20** (revisions recorded in `backbone_selection.json`).
For reference, unfiltered MiniLM on the same fold was 16.28% (validation results above), so the backbone more than doubles it.

**Final AllGold@5 (%), frozen routes, chosen backbone (dense only / dense + reranker):**

| Dataset | Strict (original) | TAE-R | TAE-R-P1 | Unfiltered | Oracle | MiniLM TAE-R (section 18/23) |
|---|---:|---:|---:|---:|---:|---:|
| 2Wiki (11,976) | 13.25 / 13.86 | 35.13 / **37.05** | 35.09 / 37.17 | 36.02 / 38.16 | 38.40 / 40.41 | 16.52 |
| HotpotQA (6,805) | 24.92 / 28.95 | 59.87 / **71.39** | 60.98 / 73.12 | 61.38 / 73.62 | 65.76 / 77.65 | 34.83 |
| MuSiQue (1,817) | 8.15 / 9.52 | 13.76 / **18.44** | 13.59 / 17.78 | 13.87 / 18.60 | 17.61 / 23.00 | 10.29 |

Recall@5 (reranked): 2Wiki strict 38.35, TAE-R 65.71, unfiltered 66.35; HotpotQA 50.71 / 84.99 / 86.27; MuSiQue
31.10 / 49.48 / 50.04.

**Paired comparisons, reranked backbone** (bootstrap 95% CI, 10,000 resamples, seed 42; exact McNemar):

| Dataset | TAE-R vs strict | helps / hurts | TAE-R vs unfiltered | helps / hurts | p | ±1 pt decision |
|---|---|---|---|---|---:|---|
| 2Wiki | +23.19 [+22.39, +23.96] | 2,853 / 76 | −1.11 [−1.34, −0.88] | 34 / 167 | 2.8e-22 | not equivalent |
| HotpotQA | +42.44 [+41.26, +43.66] | 2,953 / 65 | −2.23 [−2.67, −1.81] | 36 / 188 | 5.1e-26 | not equivalent |
| MuSiQue | +8.92 [+7.48, +10.40] | 179 / 17 | −0.17 [−0.77, +0.44] | 14 / 17 | 0.72 | equivalent |

Dense only: TAE-R vs strict +21.88 / +34.94 / +5.61 (all p < 1e-19); TAE-R vs unfiltered −0.89 [−1.11, −0.68] /
−1.51 [−1.87, −1.18] / −0.11 [−0.50, +0.28]. TAE-R-P1 vs unfiltered (reranked): −0.99 [−1.19, −0.82] / −0.50
[−0.68, −0.34] (equivalent) / −0.83 [−1.27, −0.44]. Oracle vs unfiltered (reranked): +2.25 / +4.03 / +4.40 (all
significant).

By type (reranked, AllGold@5): HotpotQA bridge strict 25.8, TAE-R 64.6, unfiltered 67.0; comparison 41.2 / 97.9 /
99.6. MuSiQue 2-hop 17.1 / 32.1 / 32.6; 3-hop 1.7 / 5.2 / 5.0; 4-hop near 0 for all.

**Hypotheses.** H7 (TAE-R better than strict on all three datasets): **confirmed**, with gains two to three times
larger than with MiniLM. H9 (absolute AllGold@5 rises for every method): **confirmed** on all datasets and methods.
H8 (TAE-R equivalent to unfiltered within ±1 point): **confirmed on MuSiQue only; not confirmed on 2Wiki (−1.11)
and HotpotQA (−2.23)**. With a stronger ranker, the paragraphs that TAE-R's routed topics exclude are found more
often by unfiltered search, so the residual cost of routing becomes visible (2Wiki 34 helps / 167 hurts). TAE-R-P1
remains within the margin on HotpotQA. Reported as is; no setting was changed after the final results.

### End-to-end QA with the strong backbone (run once; Kaggle notebook `TAE-R-e2e-backbone`, version "e2e backbone v3", 29-30 November 2026)

Code at commit `b458701`; GPU T4 x2; qwen2.5:7b-instruct-q8_0 (digest 2d9500c94841), settings of section 13;
backbone `intfloat/e5-base-v2|BAAI/bge-reranker-base|R=20` (selection file SHA-256 `f001d050...dd5261`); routing,
topic labels and saved predictors unchanged (2Wiki router SHA-256 `724c287c...7cfcf3`). Versions v1 (stuck in the queue,
cancelled before start) and v2 (stopped after 33 s: router file not attached) computed nothing. Every run completed
(2Wiki 1,500, HotpotQA 900, MuSiQue 900). Archive `e2e_backbone_results.tgz`, SHA-256
`b730caed6e1d7081a3423396562a38bd3e6308b1f5c1381f3e5ea14cf6dc270b`.

| Dataset (questions) | System | EM | F1 | First-retrieval AllGold@5 | Errors | MiniLM EM (sections 19/23) |
|---|---|---:|---:|---:|---:|---:|
| 2Wiki (500, e2e_500) | Original AT-RAG | 23.2% | 30.6% | 12.8% | 9 | 17.4% |
| | No filter | 40.6% | 47.5% | 35.6% | 11 | 28.8% |
| | TAE-R | **40.8%** | **48.9%** | 34.8% | 14 | 29.6% |
| HotpotQA (300, e2e_300) | Original AT-RAG | 31.67% | 43.07% | 31.33% | 8 | see 23 |
| | No filter | 44.00% | 55.07% | 76.33% | 10 | |
| | TAE-R | **44.00%** | **55.71%** | 73.67% | 8 | |
| MuSiQue (300, e2e_300) | Original AT-RAG | 8.33% | 16.99% | 7.00% | 5 | see 23 |
| | No filter | 13.33% | 23.80% | 14.00% | 6 | |
| | TAE-R | **14.00%** | **24.33%** | 14.33% | 9 | |

TAE-R minus original, EM: +17.6 pt (2Wiki), +12.3 pt (HotpotQA), +5.7 pt (MuSiQue); with MiniLM the gains were +12.2,
+5.7 and +1.0. TAE-R minus no filter, EM: +0.2, 0.0, +0.7. Paired tests on the per-question records of the archive (`records.jsonl`; bootstrap 10,000 resamples,
seed 42; exact McNemar), computed 30 November 2026 with `scripts/tae_r_router.py` `paired_bootstrap` / `mcnemar`:

| Dataset | TAE-R vs original, EM (95% CI) | gained / lost | p | TAE-R vs no filter, EM (95% CI) | gained / lost | p |
|---|---|---|---:|---|---|---:|
| 2Wiki (500) | +17.6 [+13.4, +22.0] | 112 / 24 | 8.7e-15 | +0.2 [−1.8, +2.2] | 14 / 13 | 1.00 |
| HotpotQA (300) | +12.3 [+7.0, +18.0] | 58 / 21 | 3.8e-05 | 0.0 [−3.3, +3.3] | 13 / 13 | 1.00 |
| MuSiQue (300) | +5.7 [+2.3, +9.0] | 22 / 5 | 0.0015 | +0.7 [−2.0, +3.3] | 9 / 7 | 0.80 |

First-retrieval AllGold@5, TAE-R vs original: +22.0 [+18.2, +26.0] (p = 1.6e-27), +42.3 [+36.3, +48.3]
(p = 4.5e-33), +7.3 [+4.0, +11.0] (p = 5.9e-05); vs no filter: −0.8 [−2.0, +0.2] (p = 0.29), −2.7 [−4.7, −0.7]
(p = 0.021), +0.3 [−1.0, +1.7] (p = 1.00). TAE-R's exact-match gain over the original is significant on all three
datasets (with MiniLM it was significant on 2Wiki and HotpotQA only). Against no filter there is no significant
exact-match difference on any dataset; the samples are too small to establish equivalence within ±1 point.

## 26. Amendment v5.0: comparison with the filtering rules of other work (declared 11 December 2026, before any result)

**Motivation.** The final results compare TAE-R with the original AT-RAG filter only. Published numbers of other
methods cannot be placed beside ours: they use other datasets or subsets, other retrievers, other corpus sizes and
other measures (for example Hits@10 on news articles, or QA accuracy on 100 questions). Instead, the restriction
rule of each closely related method is applied inside our own setup, so every rule is tested on the same questions,
paragraph pool, topic model and MiniLM ranking.

**What stays frozen.** Topic models, topic labels, the saved TAE-R predictor and its thresholds, and every recorded
method (strict, TAE-R, TAE-R-P1, unfiltered, oracle). The frozen final evaluation of sections 18 and 23 is rerun
with `scripts/compare_other_filters.py`; before any new number is reported, the rerun must reproduce the recorded
final report exactly (its per-question SHA-256 and the AllGold@5 of every recorded method), otherwise the script stops.

**Baselines (no learned part, no tuning, settings fixed here):**
- *MODE* (Anand, 2025; cluster-and-route with a fixed number of clusters m): search the m topics whose centres are
  nearest to the question. m = 1 (route `P1_S1`) and m = 2 (route `P1_S2`), the two values that paper uses.
- *Selective search with ReDDE resource selection* (Kulkarni and Callan, 2015; Si and Callan, 2003): topics are
  ranked by the number of the 20 highest-ranked paragraphs of a whole-collection search that they hold (ReDDE with a
  complete sample; ties by similarity mass, then topic id), and a fixed number of topics is searched: the first one
  (route `R_S1`) and the first three (route `R_S3`, the same scope as TAE-R's widest route).
- Multi-Meta-RAG (needs news metadata such as source and date) and Adaptive-RAG (chooses the number of retrieval
  steps, not the search scope) cannot be applied as filters and are discussed in text only.

**Measures and tests.** Gold availability (all gold paragraphs inside the searched topics), AllGold@5, Recall@5,
AllGold@10 and searched share, top 5 with MiniLM. Paired bootstrap 95% CI (10,000 resamples, seed 42) and exact
McNemar of every method against TAE-R and against strict. Run once per dataset (2WikiMultiHopQA H2, HotpotQA,
MuSiQue) on the final test sets, CPU only. **Expectation recorded before the run:** fixed-scope rules that search one
topic lose evidence like the original filter; fixed three-topic rules recover much of it but search a fixed scope for
every question; TAE-R is expected to be at least as good as every baseline on AllGold@5. Whatever the result, it is
reported as it comes out.

### Comparison results (run once; Kaggle notebook, CPU, commit `4f37315`, 11 December 2026)

The rerun reproduced the recorded final report exactly on all three datasets (per-question SHA-256 and AllGold@5 of
all 8 recorded methods), so the numbers below share one evaluation with sections 18 and 23. Archive
`comparison_results.tgz` SHA-256 `cabf6014eadcae1755bc43f1866ea5fa1a6b1be96771134070dc257e8d60730b`.
Columns: gold availability %, AllGold@5 %, Recall@5 %, searched share; difference to TAE-R in AllGold@5 points
(paired bootstrap 95% CI) and exact McNemar p.

| 2WikiMultiHopQA (11,976 q, 56,680 p) | Avail. | AllGold@5 | Recall@5 | Searched | vs TAE-R | p |
|---|---:|---:|---:|---:|---|---:|
| Strict (original AT-RAG) | 31.50 | 7.08 | 30.83 | 0.373 | -9.44 [-10.03, -8.87] | 3.6e-247 |
| MODE m=1 | 8.60 | 2.10 | 12.84 | 0.029 | -14.43 [-15.09, -13.78] | <1e-300 |
| MODE m=2 | 13.74 | 2.96 | 17.56 | 0.064 | -13.56 [-14.21, -12.92] | <1e-300 |
| Selective search top 1 | 35.87 | 8.29 | 33.65 | 0.413 | -8.23 [-8.80, -7.67] | 3.6e-201 |
| Selective search top 3 | 69.37 | 15.35 | 46.71 | 0.564 | -1.18 [-1.42, -0.95] | 1.3e-24 |
| **TAE-R** | 96.44 | 16.52 | 48.72 | 0.868 | | |
| Unfiltered | 100.00 | 16.65 | 48.88 | 1.000 | +0.13 [+0.03, +0.23] | 0.017 |
| Oracle | 100.00 | 20.87 | 52.24 | 0.453 | +4.34 [+3.97, +4.71] | 5.8e-157 |

| HotpotQA (6,805 q, 66,609 p) | Avail. | AllGold@5 | Recall@5 | Searched | vs TAE-R | p |
|---|---:|---:|---:|---:|---|---:|
| Strict (original AT-RAG) | 36.22 | 16.44 | 39.85 | 0.283 | -18.38 [-19.41, -17.38] | 7.8e-288 |
| MODE m=1 | 13.27 | 7.63 | 20.90 | 0.013 | -27.20 [-28.32, -26.11] | <1e-300 |
| MODE m=2 | 18.47 | 9.54 | 25.53 | 0.026 | -25.29 [-26.38, -24.22] | <1e-300 |
| Selective search top 1 | 41.82 | 18.55 | 43.96 | 0.345 | -16.28 [-17.27, -15.34] | 3.9e-242 |
| Selective search top 3 | 85.20 | 33.33 | 60.65 | 0.528 | -1.50 [-1.85, -1.18] | 2.3e-19 |
| **TAE-R** | 94.67 | 34.83 | 62.26 | 0.693 | | |
| Unfiltered | 100.00 | 35.03 | 62.42 | 1.000 | +0.21 [+0.09, +0.34] | 0.0026 |
| Oracle | 100.00 | 40.22 | 66.09 | 0.393 | +5.39 [+4.86, +5.94] | 6.7e-111 |

| MuSiQue (1,817 q, 21,100 p) | Avail. | AllGold@5 | Recall@5 | Searched | vs TAE-R | p |
|---|---:|---:|---:|---:|---|---:|
| Strict (original AT-RAG) | 30.21 | 6.16 | 26.62 | 0.275 | -4.13 [-5.28, -3.03] | 2.3e-13 |
| MODE m=1 | 12.44 | 3.08 | 14.04 | 0.036 | -7.21 [-8.48, -5.94] | 2.3e-31 |
| MODE m=2 | 17.94 | 3.85 | 18.06 | 0.073 | -6.44 [-7.65, -5.23] | 5.7e-27 |
| Selective search top 1 | 33.68 | 7.10 | 29.88 | 0.318 | -3.19 [-4.29, -2.15] | 4.3e-09 |
| Selective search top 3 | 72.87 | 9.85 | 38.73 | 0.493 | -0.44 [-0.83, -0.11] | 0.021 |
| **TAE-R** | 92.85 | 10.29 | 39.85 | 0.734 | | |
| Unfiltered | 100.00 | 10.29 | 40.00 | 1.000 | +0.00 [+0.00, +0.00] | 1 |
| Oracle | 100.00 | 12.49 | 43.04 | 0.402 | +2.20 [+1.54, +2.86] | 1.8e-12 |

**Reading.** As expected, TAE-R is better than every baseline on AllGold@5 on all three datasets (all CIs exclude 0).
The closest is selective search with three topics (-1.18, -1.50 and -0.44 points), which searches less of the pool
(0.56/0.53/0.49 against 0.87/0.69/0.73) but loses gold availability for 27, 9 and 20 points more of the questions.
Fixed one-topic rules (strict, MODE m=1, selective top 1) all lose most of the evidence.

**Caveat recorded with the result (not a change of the rule).** The MODE rule chooses among topic centres, and the
HDBSCAN outlier group has no centre (`topic_centroids` uses labels >= 0 only), so passages labelled as outliers
(55.66% of the 2WikiMultiHopQA final corpus under H2) can never be searched by it. This explains most of its very low
searched share and availability. MODE's own paper clusters every chunk, so its result here is a lower bound for that
method in a topic model with an outlier group; a model without outliers (K2, k-means) would be the fairer setting.

## 27. Amendment v5.1: MODE on the k-means topic model K2 (declared 11 December 2026, after section 26, before this run)

**Why, and what was seen first.** This check is added *after* the section-26 results were seen. Under H2 the MODE rule
cannot reach the HDBSCAN outlier group, which has no centre (section 26 caveat). K2 (spherical k-means, frozen with
H2 on 12 November 2026 and evaluated as the secondary model in section 18) puts every passage in a topic, which is
the setting MODE's own paper uses. The run is a fairness check for the MODE comparison and does not replace the
H2 results.

**What runs.** `scripts/compare_other_filters.py --candidate K2` on the 2WikiMultiHopQA final test set only (K2 was
not built for the HotpotQA and MuSiQue replications). Same baselines and fixed settings as section 26 (MODE m = 1, 2;
selective search top 1, top 3 from the 20-passage scan), same measures and tests, the saved K2 predictor
(`37c30a3e…`), and the same reproduction check against the recorded `final_retrieval_K2.json` (`5b4fd440…`). Nothing
is tuned. The result is reported as it comes out, whichever way it goes.

### K2 result (run once; Kaggle notebook, CPU, commit `d6f6629`, 11 December 2026)

The rerun reproduced the recorded `final_retrieval_K2.json` exactly (per-question SHA-256 and AllGold@5 of all 6
recorded methods). Archive `comparison_k2_results.tgz` SHA-256
`b7d7e323180970b249c2aba4e9bf55b571751cbe13b098802c420bf2b0e94640`. Logs of both comparison runs are kept in
`docs/comparison_other_filters/`.

| 2WikiMultiHopQA, K2 (11,976 q, 56,680 p) | Avail. | AllGold@5 | Recall@5 | Searched | vs TAE-R (K2) | p |
|---|---:|---:|---:|---:|---|---:|
| Strict (original AT-RAG) | 9.86 | 3.38 | 16.61 | 0.008 | -13.06 [-13.70, -12.42] | <1e-300 |
| MODE m=1 | 9.85 | 3.37 | 16.60 | 0.008 | -13.07 [-13.71, -12.44] | <1e-300 |
| MODE m=2 | 17.43 | 5.32 | 23.19 | 0.015 | -11.12 [-11.72, -10.53] | <1e-300 |
| Selective search top 1 | 13.08 | 4.53 | 21.39 | 0.010 | -11.92 [-12.53, -11.29] | <1e-300 |
| Selective search top 3 | 32.69 | 10.78 | 36.57 | 0.025 | -5.66 [-6.14, -5.19] | 1.6e-137 |
| **TAE-R (K2)** | 96.26 | 16.44 | 48.73 | 0.823 | | |
| Unfiltered | 100.00 | 16.65 | 48.88 | 1.000 | +0.21 [+0.10, +0.32] | 0.00017 |
| Oracle | 100.00 | 26.77 | 57.02 | 0.016 | +10.33 [+9.78, +10.88] | <1e-300 |

**Reading.** With every passage in a topic, MODE is still far below TAE-R (-13.07 and -11.12 points). MODE m=1 almost
equals the original filter, as expected: with k-means a question's own label is in nearly every case its nearest
topic centre. So the section-26 MODE result is not only an effect of the outlier group; a fixed one- or two-topic
scope loses most of the evidence of multi-hop questions under both topic models. TAE-R stays better than every
baseline under K2 as under H2.
