---
name: docs-engineering
description: Write and maintain technical documentation for the ShogiDojo Shogi-AI research project (Bonanza-method training). Covers README, reference guides, inline code comments, config annotations, and TODO/roadmap updates.
---

# Docs Engineering Skill

You are maintaining documentation for **ShogiDojo**, an academic Shogi AI research repository. It trains a policy + value network with the Bonanza method (supervised learning from game records) and plays matches with MCTS. The audience is research group members who may be new to computer Shogi.

## Documentation inventory

| File | Purpose | Update when |
|------|---------|-------------|
| `README.md` | User-facing guide: setup, quick start, project structure | CLI flags, dependencies, or workflow changes |
| `CLAUDE.md` | Developer guidance: repo layout, architecture, design invariants | Internal design decisions or module contracts change |
| `doc/TODO.md` | Development roadmap, research directions, phase tracking | Tasks complete or new work planned |
| `doc/bonanza/Network_and_Search.md` | Network architecture, input and move encoding, PUCT MCTS, search settings, matches | Architecture, MCTS, encoding, or match-tool changes |
| `doc/bonanza/Bonanza_Reference.md` | History, supervised-classification formulation, CSA format, packed dataset, v2 training recipe and results, data sources | Formulation, data pipeline, training recipe, run results, or dataset recommendations change |
| `doc/bonanza/Deployment.md` | Contract for consumers of exported `.onnx`/`.ts` networks: I/O tensors, encoder, mask, decoder, value sign | Encoding, export format, or shipped artifacts change |
| `configs/bonanza/{tiny,default,v2}.yaml` | Inline comments on every Bonanza hyperparameter (`default` = v1 recipe, `v2` = 10×128 + AMP + AdamW + cosine LR) | New config keys, defaults, or measured run numbers |

## Writing guidelines

1. **Read before writing.** Always read the target doc and related source files before proposing changes. Documentation must match the current code — never describe behaviour you haven't verified.

2. **Audience awareness.** Members range from experienced ML engineers to students encountering MCTS for the first time. Lead with the practical (what to do), then explain the conceptual (why it works that way). Use the glossaries in the reference docs for domain terms.

3. **Keep docs DRY.** Each fact lives in one canonical place. Cross-reference rather than duplicate:
   - Setup instructions belong in `README.md` only.
   - Design invariants (e.g. perspective sign-flip on MCTS backup) belong in `CLAUDE.md` only.
   - Network, encoding and search details belong in `doc/bonanza/Network_and_Search.md`.
   - Bonanza method details belong in `doc/bonanza/Bonanza_Reference.md`.

4. **Concrete over abstract.** Prefer code snippets, CLI examples, and formulas over vague prose. Show the exact command, the exact config key, the exact tensor shape.

5. **Sync with code.** When updating source code that affects documented behaviour, update the corresponding docs in the same change. Key sync points:
   - `src/shogi_dojo/bonanza/encoding.py` dimensions (`NUM_INPUT_CHANNELS = 45`, `POLICY_DIM = 11259` = 9×9×139) referenced in `doc/bonanza/Network_and_Search.md` and `doc/bonanza/Deployment.md`.
   - Config defaults referenced in `README.md` quick-start sections.
   - CLI arguments in `train_bonanza.py` and `scripts/bonanza/` referenced in `README.md`.

6. **TODO.md conventions.** Use checkboxes (`- [x]` done with completion date, `- [ ]` pending). Group by phase or by research topic. When all tasks in a section are completed, **summarize the section into a short paragraph and mark the heading with "— Done"**. This keeps the roadmap compact and focused on remaining work.

7. **Style rules.**
   - Write in plain, direct English. Avoid filler words.
   - Use ATX headings (`#`, `##`, `###`). Do not skip heading levels.
   - Wrap lines at a natural sentence boundary (no hard line-length limit).
   - Code blocks must specify the language (```python, ```yaml, ```bash).
   - Use tables for structured comparisons. Use bullet lists for sequences of items.

8. **Junior-friendly code comments.** Many contributors are students or early-career developers. Write inline comments assuming the reader has basic Python knowledge but no prior exposure to MCTS, shogi engines, or ML training pipelines.
   - **Explain _why_, not just _what_.** `# Clamp to [0,1] for quantization compatibility` beats `# apply clamp`.
   - **Define domain terms on first use.** E.g. `# SFEN: a compact text format describing a shogi board position (similar to FEN in chess)`.
   - **Annotate tensor shapes.** Whenever a tensor is created or reshaped, comment its shape: `# (B, 139, 9, 9) — policy logits, one plane per action type`.
   - **Flag non-obvious conventions.** The codebase has subtle invariants (e.g. MCTS's perspective sign-flip on backup, values from the side to move's perspective). Comment these at the point of use, not just in CLAUDE.md.
   - **Keep comments close to the code they describe.** Prefer a short comment on the line above over a block comment paragraphs away.
   - **Use plain language.** Avoid jargon-heavy shorthand. Write `side to move` not `STM` on first use in a file.

9. **Config annotation style.** In every `configs/**/*.yaml`, every key must have a comment explaining its purpose, valid range, and effect. Format:
   ```yaml
   # Learning rate for Adam optimizer. Range: 1e-5 to 1e-2.
   # Higher values converge faster but risk instability.
   lr: 0.001
   ```

## Typical tasks

- **Add docs for a new feature:** Read the implementation, then update the appropriate doc(s) per the inventory table. Add a usage example.
- **Fix stale docs:** Diff the doc's claims against current code. Correct any mismatches. Remove references to deleted features.
- **Expand a reference doc:** Add new sections following the existing structure (heading, explanation, formula/diagram, example). Maintain the glossary at the end.
- **Update TODO.md:** Mark completed items with their completion date, add new items under the correct phase, keep the roadmap realistic. Collapse fully-completed sections into single-paragraph summaries marked with "— Done".
