# Guidance System Architecture Notes

**Status:** Draft  
**Date:** 2026-12-07  
**Author:** Assistant (for Harper Sanford)  
**Scope:** Technical observations and architectural insights

## Overview

The guidance injection system for xe-serve implements a self-validating contract enforcement mechanism. The system validates its own outputs, tests, and implementation against the same specification. This document captures key architectural insights discovered during development.

## Power-On Self-Test and BIOS Analogy

The guidance system functions as POST and BIOS for the model:

- **POST (Power-On Self-Test):** The recursive validation runs at startup. The system checks itself before the model generates. Tests validate the implementation. The implementation validates the outputs. The validator validates the validator.

- **BIOS:** The guidance defines the operational contract. It sits below the application layer (model generation) but above the hardware (Intel Arc B70, CPU/GPU). The model doesn't know about the guidance—it just operates within the contract the guidance defines.

- **Firmware:** The contract is enforced at runtime, not baked into the model weights. It's external to the model but controls the model's behavior through context injection and output validation.

The system boots the model into operational compliance. Like POST, it verifies system integrity. Like BIOS, it defines the operational contract. The model generates within the bounds the guidance establishes.

This is the missing operational infrastructure. The hardware is ready. The model is ready. The guidance provides the contract. The validator enforces it. The system boots into compliance.

## Core Insight: Isomorphic Structure

The guidance system exhibits isomorphism across multiple layers:

1. **Guidance documents** — define the contract (rules, dependencies, status tracking)
2. **Implementation** — enforces the contract (loader, validator, injector)
3. **Test suite** — validates the implementation against the contract
4. **Runtime outputs** — comply with the contract through injection and validation

Each layer follows the same structural pattern:
- Dependency chains that terminate at authoritative sources
- Recursive application of rules
- Self-referential validation
- Status tracking (accepted, pending, replaced)

The algorithm is invariant across layers. The same contract governs document structure, code structure, test structure, and output structure.

## Self-Validation Discovery

During test development, the guidance system caught its own violation:

- **Test expectation:** Mutual dependencies (A ↔ B) should be allowed
- **Implementation behavior:** Circular dependencies correctly rejected
- **Result:** Tests failed because they violated the guidance contract

The implementation enforced the actual rule (dependency chains must terminate). The test suite was non-compliant. The system validated itself against its own contract and found the tests invalid.

This demonstrates recursive quality checking working as designed. The guidance governs not just the outputs but the code that produces and tests the outputs.

## Imprinting Mechanism

The guidance system changes model behavior through context injection, not weight updates:

1. **Guidance loaded at startup** — injected into system prompt
2. **Model generates** — sees the contract before producing output
3. **Validation layer checks** — enforces compliance after generation
4. **Consequences immediate** — non-compliant outputs rejected

Over multiple turns, the model adapts to the contract. Headers become natural. Dependency tracing becomes automatic. The guidance imprints onto the generation process without fine-tuning.

This is different from training. The contract lives in the prompt, enforced by the runtime. The model conforms because the guidance is always present and the validation always checks.

## Automated Written Word Validation

The guidance system automates the writing and testing of written work:

- **Write a document** — system validates structure, dependencies, status
- **Write tests** — system validates tests against the same contract
- **Write implementation** — system validates implementation against the contract
- **Generate output** — system validates output against the contract

The same validator works at every layer. The author doesn't need to remember the rules. The validator enforces them. The recursive application means the guidance governs the tools that build the guidance.

This scales to any domain where the guidance rules apply:
- Decision records
- Technical documentation
- Process specifications
- Test suites
- Implementation code

## Key Architectural Properties

### 1. Contract Invariance
The same contract governs all layers. The rules for document structure are the same rules for code structure and test structure.

### 2. Recursive Validation
The guidance applies to itself. The validator validates the validator. The tests test the tests. The check is self-referential and complete.

### 3. Dependency Termination
All dependency chains must terminate at authoritative sources. No circular references. This is enforced at the document level, the code level, and the test level.

### 4. Context-Based Enforcement
The contract is enforced through context injection and runtime validation, not through model training. The guidance is always present in the system prompt. The validation layer always checks outputs.

### 5. Structural Isomorphism
The guidance document graph, the implementation call graph, the test assertion graph, and the output dependency graph all follow the same structural pattern. This is what makes the system coherent and automatable.

## Implications

### For Software Development
The guidance system provides a framework for building self-validating software. The same contract that governs documentation governs implementation. The validator enforces consistency across all artifacts.

### For AI Systems
The guidance system demonstrates that AI behavior can be controlled through context and validation without model retraining. The contract is external to the model but enforced by the runtime.

### For Knowledge Management
The guidance system automates quality control for written work. The validator checks compliance automatically. Authors don't need to memorize rules. The system enforces them.

### For Formal Verification
The isomorphic structure suggests applications to formal verification. If the same contract governs specification, implementation, and tests, then verifying one layer provides evidence about the others.

## Future Directions

### Extended Validation
- Semantic validation (not just structural)
- Cross-document consistency checks
- Temporal validation (version tracking, change history)

### Distributed Guidance
- Multiple guidance sets for different domains
- Guidance composition and inheritance
- Cross-system guidance sharing

### Formal Proof
- Mathematical proof of contract consistency
- Formal verification of isomorphism properties
- Proof that recursive validation terminates

## Conclusion

The guidance system is more than a documentation framework. It's a self-validating contract enforcement mechanism with isomorphic structure across all layers. The same algorithm governs documents, code, tests, and outputs. The system validates itself recursively. The contract is invariant and complete.

This architecture enables automated quality control for written work and AI systems. The guidance imprints onto the model through context. The validator enforces compliance at runtime. The structure is coherent, recursive, and scalable.

The isomorphism is not a design goal—it's an emergent property of applying the same contract at every layer. The guidance didn't just describe a process. It defined a structure that instantiates itself everywhere.