# Guidance operations

How to run a server with the guidance set loaded, what each flag does, what a
refusal looks like, and how to sign the set so a deployment can prove where it
came from.

The rule documents themselves live in the `guidance/` directory. This file is
about operating them, not about what they say.

## Flags

All five are optional. A server started without them loads no guidance at all.

| Flag | Effect |
|---|---|
| `--guidance-dir <dir>` | Load the set from a directory containing `README.md`. |
| `--guidance-version <v>` | Require the index to declare that version. Refuse a mismatch. |
| `--enforce-guidance` | Validate each reply and record the result. Observation only. |
| `--strict-guidance` | With `--enforce-guidance`: treat a non-compliant reply as a failure and withhold it. |
| `--guidance-serve-on-violation` | With `--enforce-guidance`: serve the reply and mark the violation. |

`--strict-guidance` is described in the usage text as working with `--enforce-guidance`, but the
code does not require it: passing strict alone enables strict validation without the observation
counter. Passing both is the intended pairing.

## The three behaviours, and when to use each

**Observe.** `--enforce-guidance` alone. Every reply is validated, the result is
counted in `GenerateStats`, and the reply is served either way. Nothing about
serving changes. This is the default and the right starting point for a
deployment that has not measured its own failure rate.

**Serve and mark.** `--enforce-guidance --guidance-serve-on-violation`. The reply
reaches the user with the violation recorded beside it. Useful when the guidance
is advisory and losing an answer over a missing header is worse than serving it.

**Refuse.** `--enforce-guidance --strict-guidance`. Nothing non-compliant reaches
the wire. On a streaming reply the content is buffered, validated, then flushed or
refused. A refused stream replays at most twice before refusing outright, because
each replay is a new generation rather than a correction.

The default is observation. Refusal is opt-in so that a deployment can see its
own failure rate before turning it on.

## What a refusal looks like

A refusal is a policy outcome, not a server fault. It returns **422** with type
`guidance_violation_error`, never 503. The server is healthy; the reply did not
carry the header the loaded set mandates.

The body names what was missing, gives the header shape, and states that
`--enforce-guidance` instead of `--strict-guidance` would have served the reply:

```json
{
  "error": {
    "message": "Guidance violation: No header found in reply. The reply did not begin with the header the loaded guidance set mandates: Status: <complete | pending input | incomplete | cannot verify>; Responsible owner: <person>; Author: <person or model>; Date: <YYYY-MM-DD>; Scope: <task or subject>. ... running with --enforce-guidance instead of --strict-guidance records the violation and serves the reply anyway.",
    "type": "guidance_violation_error"
  }
}
```

All three HTTP routes return the same shape. The Anthropic adapter maps 422 to
`guidance_error` rather than `overloaded_error`.

On the CLI, `--strict-guidance` prints the violation to stderr and withholds the
reply. `--enforce-guidance` prints the violation and serves anyway.
`--guidance-serve-on-violation` prints the violation and serves.

## Metrics

Three series on `/metrics`:

| Series | Meaning |
|---|---|
| `xe_serve_guidance_validated_total` | Replies validated. |
| `xe_serve_guidance_validation_failed_total` | Replies that failed. |
| `xe_serve_guidance_replays_total` | Streaming regenerations attempted. |

A rising `failed` count with `validated` rising too is the signal to leave
`--strict-guidance` off.

## Signing the set

The set carries two files that the loader reads but does not serve:

- `SEAL.manifest` — a SHA-256 hash of every document named by the index, in index
  order. Detects a changed document.
- `SEAL.sig` — an Ed25519 signature over that manifest, base64. Proves who signed
  it, so the manifest cannot be rewritten along with the documents.

A manifest alone is not enough: whoever rewrote the documents could rewrite the
manifest too. The signature closes that, and only the private key holder can
produce one that verifies.

### Creating a seal

Sign with the release key. The private key is never in the repository and never
on a serving machine.

```
# the manifest is the hash list; sign it
xe-serve-seal <guidance-dir> <private-key.der>
```

The tool writes both files into the guidance directory. `SEAL.sig` is one line of
base64.

### Verifying

Verification is entirely local. It reads the manifest, hashes the documents, and
checks the signature against the public key compiled into the binary. No network
access, so an air-gapped deployment can verify its own copy.

The public key is set at build time:

```
cmake -B build -DXE_GUIDANCE_PUBKEY_HEX=<hex of the DER public key>
```

A build without a key ships an empty vector. Nothing can verify, the set loads
unsigned, and a warning is printed. That is deliberate: refusing to load would
break the offline deployments the seal exists to protect.

### What each state means

| State | Meaning |
|---|---|
| `Absent` | No `SEAL.manifest`. Nothing to check. Loads silently. |
| `Verified` | Hashes match and the signature verifies against the embedded key. |
| `Mismatch` | A document differs from the manifest. Warning, still loaded. |
| `Unsigned` | Hashes match but there is no signature, or it does not verify. Warning, still loaded. |
| `Forged` | Reserved for a signature that verifies against a different key. |

Nothing refuses to load on a seal failure. The warning is the enforcement, because
a deployment that cannot reproduce the signature still needs the guidance.

### The signing key

The release key is held outside the repository. Generate the public half with:

```
openssl genpkey -algorithm ED25519 -out guidance-signing.pem
openssl pkey -in guidance-signing.pem -pubout -outform DER -out guidance-pub.der
xxd -p -c 256 guidance-pub.der   # this hex goes into XE_GUIDANCE_PUBKEY_HEX
```

The private half signs the manifest at release time. Lose it and previously signed
sets cannot be re-signed; the documents stay valid but the seal cannot be renewed.

## Prefix caching and guidance

Guidance is injected into the leading system block, before the user turn. That is
the place it belongs for a server that injects per request: the shared portion of
the prompt stays shared, so the prefix cache can reuse it across requests that
differ only in the user turn.

Placing guidance after the user turn would split the cacheable prefix and lower
the hit rate. With `--prefix-cache-mb` set high enough, a long session holds its
reused blocks in VRAM rather than re-reading them.

## Troubleshooting

**The set loads but replies carry no header.** The model is not following the
rule. Check that the guidance directory is the one you think: the startup log
prints the path. A set with the header rule missing or diluted produces this.

**Every reply is refused.** The validator is stricter than the model's output.
Run with `--enforce-guidance` instead and read the `failed` count before turning
strict back on.

**`SEAL.sig` does not verify.** The binary was built without a key, or the key
changed. Rebuild with the matching `XE_GUIDANCE_PUBKEY_HEX`, or accept the
unsigned warning.

**The warning appears but the set serves.** That is correct. A seal failure is
reported, never enforced by refusal.