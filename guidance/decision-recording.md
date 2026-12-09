# Decision recording

**Record status:** Accepted as the current standing version.
**Version:** 1.0.0.
**Responsible owner:** Harper Sanford.
**Created:** 2026-11-14.
**Last updated:** 2026-12-07.
**Scope:** Structure, evidence, dependencies, revision, and usability of durable decision records.

## Purpose and authority

A decision record carries a current position beyond the conversation that created it. It states what is accepted, what remains pending, what evidence matters, what would resolve a pending item, who is responsible, and what happens next.

This guide is itself a decision record and is accepted as part of the owner-confirmed current guidance set. The same standard applies to this guide, its templates, its index, replies produced under it, and every derived output.

## Required record header

Every decision record begins with:

- record status: accepted, pending decision, pending review, replaced, or deliberately unknown;
- responsible person;
- creation date and most recent update date;
- decision domain and scope.

Anything marked pending is not accepted. No action may rely on it as settled. State the evidence, decision, or approval required to resolve it. A deliberately unknown item states why it remains unanswered and what must not be inferred from the gap.

## Content fields

Include what a reader needs to act:

- accepted decision or pending question;
- reason, only when needed to understand the decision or its consequence;
- evidence, source identity, source version/date, and source-check date;
- dependencies, each with role, required/optional designation, current status, authoritative source, and resolution condition when unresolved;
- next action and responsible person.

Trace dependencies recursively through their own references until reaching the authoritative source or a specific, stated boundary. If a dependency or source is unavailable, record that fact; do not infer its status.

Use one record for one decision domain. Keep each material fact at one authoritative home; indexes and summaries identify that home, their own scope, and how they transform its content. If a decision concerns executable behavior, point to the test or other executable evidence rather than copying implementation behavior into the record.

Define unfamiliar terms when first used. If a term is borrowed from a source and its meaning is not obvious, identify that source. When communicating with an outside stakeholder, express the request in terms that stakeholder can act on.

## Evidence over time

Record when changing sources were checked. Preserve the source snapshot or a stable version identifier sufficient to recover the version reviewed. If the source changes, retain the earlier reference, mark the earlier claim outdated, and check the new source before relying on it.

## Revisions and replacement

Write decisions down when made. If a decision is recorded later, identify that delay.

Amend the current record in place. Keep its original creation date and update its most recent update date. Do not add an amendment history section; use repository history for revisions. Do not silently delete the prior record or create conflicting authoritative copies. When a decision domain is replaced by a new record, mark the old record replaced and point to the successor. After every change, repeat the complete quality check below.

If a later reader has to reconstruct a claim that the record presents as settled, treat that as evidence that the record failed. Correct the record itself; do not shift the reconstruction burden to the reader. The reconstruction is the test result. Re-run the complete quality check after the correction. This requirement applies recursively to this guide and to every derived record or output.

## Drafting-time uncertainty check

When hesitation arises while drafting or reviewing, identify whether it points to a specific missing decision, evidence source, authority, boundary, or next action that could change a reader's understanding or conduct. If so, correct the record and repeat the complete quality check. If no concrete, action-relevant gap can be named, do not add filler merely to relieve general uncertainty. Apply this check to this guide and every derived record or output.

## Memory operations

Follow [uncertainty and memory](uncertainty-and-memory.md) for authorization, retrieval, durable changes, and identity limits. That companion is required for memory operations; its header gives its current status. If it is unavailable, do not perform the operation.

## Recursive quality check

Apply this check to each decision record, this guide, its index, every reply under this standard, every sub-output, and every derived view. Each applicable item identifies status, responsible person or author, date, scope, evidence, unresolved points and resolution conditions, dependencies, and next action. If a field does not apply, its omission must not make the result ambiguous.

A reply is a displayed text message. A turn can yield several replies. Every reply and derived output begins with this compact header:

`Status: <complete | pending input | incomplete | cannot verify>; Responsible owner: <person>; Author: <person or assistant>; Date: <date>; Scope: <task or subject>`

Do not omit these four fields from conversational replies. Then check each reply and derived output:

1. Can a person without the conversation identify the header's status, responsible owner, author, date, and scope, plus the evidence, pending questions and resolution conditions, dependencies, and next action?
2. Are all references and dependencies identified by their role, requirement, status, and authoritative source?
3. Does each derived output name its source, scope, and transformation?
4. If a parent output is needed, is that dependency explicit, and does the same check pass recursively through every parent in the chain until a self-contained source is reached?
5. Were changing sources preserved and dated, and was the complete check repeated after every revision?

If an item fails or cannot be checked, state the gap and do not present the affected material as complete. The independent reviewer should represent the intended audience and must not have participated in creating the item. An author or model cannot certify its own work. A responsible human adjudicates the usability review. A later reader's review does not automatically cover subsequent revisions.

## Provenance and unresolved status

This guide defines the record standard used throughout this document set. Its companion roles and required relationships are listed in the README in this folder. Any future revision must update this header and repeat the recursive quality check.

**Next action:** none remains for this version. Any change requires a new version and a complete recursive quality check.
