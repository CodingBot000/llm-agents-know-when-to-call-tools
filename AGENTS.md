# Project Working Instructions

## Required reading

Before starting any project work, read these documents in order:

1. `docs/WORKING_AGREEMENT.md`
2. `docs/agent_research_reproduction_plan.md`
3. Relevant entries under `docs/history/`

The user is learning this subject from the beginning. Do not assume prior knowledge.

## Default execution model

- Work in one small, testable, conceptually coherent stage at a time.
- Before a stage, briefly explain its purpose, prerequisites, expected output, and verification method.
- Complete the implementation and verification for that stage only.
- Create a new learning-history document for every substantive stage, decision, failure investigation, or retrospective discussion.
- Make one logical Git commit for a completed and verified stage.
- Explain the completed stage to the user from first principles, then pause before starting the next substantive stage.
- Answering follow-up questions may revisit earlier concepts. Record material clarifications in a new history document rather than erasing the original history.
- Do not execute the entire project roadmap in one shot unless the user explicitly requests an autonomous run.

## Documentation standard

- Write learning documents primarily in Korean; preserve code identifiers and official technical terms in English.
- Explain what was done, why it was needed, how it works, how it was verified, and what remains uncertain.
- Define unfamiliar terminology at first use.
- Distinguish measured facts, source-backed facts, assumptions, and hypotheses.
- Include relevant file paths, commands, results, errors, decisions, trade-offs, and the associated Git commit hash.
- Keep original records. Put corrections or changed conclusions in a new linked document.
- Maintain `docs/README.md` as the learning-history index.

## Git standard

- Keep each commit limited to one logical stage.
- Run the relevant checks before committing and record their results.
- Do not mix unrelated cleanup with a stage commit.
- If questions reveal a necessary correction, make it an explicit follow-up commit rather than hiding the change.

Explicit user instructions always override these defaults.
