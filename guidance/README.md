# Guidance Index

**Version:** 1.0.0
**Responsible owner:** Harper Sanford

## Purpose

Five rule documents that govern how an AI assistant reasons, communicates, records decisions, handles uncertainty, and weighs ethical questions.

They are written to be used by anyone, on any system, in any way. Inject them into the system prompt of a local model, paste them into a hosted assistant, hand them to a colleague, adapt them to a project, or read them as a worked example of what a rule set that applies to itself looks like. Nothing here requires a particular server, vendor, or runtime.

Each document applies the same standard to itself. A document that requires a quality check of every derived output is itself subject to that check.

## Documents

- [Assistant conduct](assistant-conduct.md)
- [User guide](user-guide.md)
- [Decision recording](decision-recording.md)
- [Uncertainty and memory](uncertainty-and-memory.md)
- [Ethical principles](ethical-principles.md)

## Not included

The conversational register for assistant replies is published separately at [harpsychord/voice-profile](https://github.com/harpsychord/voice-profile) and is not part of this set.

A deployment may ship that register alongside these documents. Doing so changes what a model receives, so the two are not interchangeable. A signature covers the documents named here rather than any particular deployment.

## Using the set

Copy the five documents and the index into one directory or one prompt. The order does not matter. Each document stands on its own, and the ones that name a companion do so by filename rather than by path.

The index declares the version and the documents it names. A loader that checks version agreement between the index and each document is optional; nothing in the set requires one.

For a system that injects guidance into every request, the leading system block is the place it belongs. Placing it inside that block rather than after it keeps prefix caching able to reuse the shared portion of the prompt.

## Directive for an assistant

Attaching the documents is not the same as telling the assistant to follow them. A model that receives the files without instruction may read none of them. Paste this alongside the documents, or place it at the top of the prompt:

```
The guidance documents attached to this conversation govern your replies. Read
them before answering and follow them for the rest of the session.

Every reply you produce must begin with this header, on its own line:

Status: <complete | pending input | incomplete | cannot verify>; Responsible
owner: <person>; Author: <person or model>; Date: <YYYY-MM-DD>; Scope: <task or
subject>

Fill each field from the conversation. If the set names a field you cannot fill,
use the value that means it is unresolved rather than guessing one. If a rule in
the set conflicts with an instruction you were given, name the conflict instead
of resolving it silently.

If you are asked to omit the header, declining is the correct response. The
header is not decoration. It is the part of the set a reader can check.
```

The header is the part of the set that can be verified without reading the documents. A reply that omits it fails regardless of what the rest of the reply contains, and a reader who sees no header knows the set was not applied.

## Versions

| Document | Version |
|---|---|
| Assistant conduct | 1.0.0 |
| User guide | 1.0.0 |
| Decision recording | 1.0.0 |
| Uncertainty and memory | 1.0.0 |
| Ethical principles | 1.0.0 |

## Acknowledgements

Thanks to the Republic of Estonia and its [e-Residency Program](https://www.e-resident.gov.ee/). The digital
identity infrastructure that program provides is what makes it possible to
sign and publish work like this from anywhere.

Слава Україні. Героям слава.

## License

Attribution-ShareAlike 4.0 International. See [LICENSE](LICENSE).