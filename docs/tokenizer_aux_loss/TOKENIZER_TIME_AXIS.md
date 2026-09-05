# Can we put the time axis in the ECG *tokenizer*?

**Aug 27 2026.** Yes — and it is a transpose. This document records what the tokenizer's token
axis actually is, verified empirically against the production checkpoint, and what changing it
would cost.

> **Prior art, in our own repo.** The axis fact is not new here: the docstring of
> `scripts/probe_axis_views.py` (Step 3.1) already states that the encoder emits
> "(B, 128 channels, 82 timesteps)", that "RVQ(dim=82) quantises the last dim", and that
> therefore "the bridge's kv positions are CHANNELS and no query can address a temporal window".
> What this document adds is (a) an empirical confirmation rather than a reading of the code,
> (b) the bits-per-token framing that connects the layout to the R0c depth result, (c) the
> demonstration that a transpose yields time-major tokens, and (d) the fact that the bridge
> already supports such a tokenizer by config alone. One correction to the older docstring: the
> 128-axis is **conv feature channels**, not ECG leads — the 12 leads are mixed by the first
> conv layer and are not recoverable as separate positions.

## 1. What a token is today (verified, not inferred)

`ScalableEncoder.forward` ends with `adaptive_avg_pool1d(h, out_len=82)` then a 1×1 conv to
`out_ch=128`, giving **(B, 128, 82)**. That tensor goes straight into
`ResidualVQ(dim=82)` (`ECG_Tokenizer_Quantizer`, `latent_dim = 82`).

`vector_quantize_pytorch` reads a 3-D input as `[batch, seq_len, feature_dim]`. With `dim=82`:

- **sequence position = conv feature channel** (128 of them)
- **quantised vector = that channel's entire 82-step time course**

Confirmed on `x1_split/tokenizer_aux_final.pt`: `ids` has shape **(B, 128, 8)** — 128 tokens,
8 codebooks.

**Which axis is time was tested, not assumed.** Zeroing the last 25% of the input waveform and
re-encoding:

| | mean abs change along the 82-axis |
|---|---|
| first quarter (positions 0–20) | **0.0000** |
| last quarter (positions 61–82) | 0.1798 |
| fraction of the 128 positions that changed at all | **100%** |

Early positions of the 82-axis are *exactly* unchanged by a late-time edit, and every one of the
128 positions responds. So the 82-axis is time (and strictly local), the 128-axis is features.

> **Therefore: each of the 128 tokens encodes one conv feature channel's whole ~10-second trace
> in 8 codes. Time lives INSIDE the quantised vector. The token sequence has no time ordering at
> all.** The source comment "Adjust the latent dimension based on input timesteps" says the
> quiet part out loud — the latent dim *is* the time dim.

## 2. Why this plausibly explains our measured shortcomings

> ## ⛔ CORRECTED Aug 27 — the depth row below is WRONG
>
> I originally offered the channel-major layout as an explanation for the R0c depth result
> ("codebook 0 gives 89%, the other seven add +0.028"). **A literature check refutes that.**
> Codebook-0 dominance is a *general RVQ property*, demonstrated repeatedly in systems that are
> **time-major**:
>
> | system | axis | finding |
> |---|---|---|
> | Language-Codec [preprint, arXiv:2402.12208] | time | "a single channel of codebook is sufficient to reconstruct a significant portion of the audio signal"; MCRVQ built specifically to fight level-0 hoarding |
> | MMM (Interspeech 2024) | time | 8 RVQ streams are *worse* than 1 for downstream ASR WER, at 8× the bitrate |
> | AudioGen (ICLR 2023) | time | more streams monotonically degrade generation quality |
> | BioCodec [preprint, arXiv:2510.09095] | time | closest analogue — EnCodec-style *biosignal* codec; Q1+Q2 carry the discriminative structure, later residuals capture noise |
> | AudioLM (TACL 2023) / SpeechTokenizer (ICLR 2024) / Mimi [preprint] | time | the entire semantic-vs-acoustic split exists *because* downstream content concentrates in level 0 |
>
> Our 89%/+0.028 is quantitatively in line with time-major audio systems. **An axis swap should
> not be expected to change the depth curve, and R0c is not evidence for a rebuild.** The
> reconstruction and downstream curves point opposite ways in every system, not just ours
> (RQ-VAE CVPR 2022 and SoundStream show depth keeps helping *reconstruction*).
>
> The `json_interpretation` row and the "why the bridge trick worked" row are unaffected — those
> concern temporal *addressability*, not depth. But they remain untested conjecture.
>
> One residual uncertainty worth a cheap test: our R0c sweep masked depth *at inference* under a
> bridge **trained** at depth 8. MMM's result suggests a bridge *trained* at depth 1–2 might match
> or beat depth 8. That is a config-only Stage-1/Stage-3 arm.

From `analysis/x1split_judge/DIAGNOSTICS_R0a_R0c.md`:

| measured shortcoming | what the channel-major layout predicts |
|---|---|
| Codebook 0 gives 89% of signal-attributable score; the other 7 add +0.028 | Each token has 8×9 = **72 bits to summarise 10 s of a channel**. That is a heavy temporal average; deeper levels refine a globally-smeared vector, so they buy little. |
| `json_interpretation` gets *worse* with depth (−0.033, CI excludes 0) | Structured findings are **localised in time**. With time inside the quantised vector, no code says *when*. Extra codes add global detail that competes with, rather than sharpens, localisation. |
| The time-axis bridge helped at all | It recovers time by transposing the **continuous** `z` and bypassing the discrete interface entirely. It works *because* the tokens themselves carry no time axis. |

These are consistent, not proven. The depth result could be a general RVQ property rather than a
consequence of this layout — a research agent is checking that independently, and it must not be
assumed.

## 3. What changing it costs

A time-major tokenizer means feeding the transpose and widening the codebook:

```python
z, ids, loss = self.quantizer(h.permute(0, 2, 1))   # (B, 82, 128)
# ResidualVQ(dim=128) instead of dim=82
```

Verified: same library, transposed input, `dim=128` → **ids (B, 82, 8)**, i.e. 82 time-ordered
tokens each covering ~122 ms across all 128 features.

| | tokens | quantised vector | bits/ECG | what one token means |
|---|---|---|---|---|
| current (channel-major) | 128 | 82-step time course | 9,216 | one feature channel, whole 10 s |
| time-major | 82 | 128 features at one instant | 5,904 | ~122 ms, all features |

Bit-rate drops because the token count drops; matching 9,216 bits would need ~12 codebooks, or a
larger codebook, or a finer `out_len`.

**The bridge already supports it with config alone** — no code change. The `codebook_dim` and
`num_steps` knobs added for R1 accept it; all four axis/kv combinations were run against a
synthetic time-major quantizer and produced correct kv geometry.

> ⚠️ **Naming hazard.** With a time-major tokenizer the bridge's `token_axis` values *invert*
> meaning: `token_axis: channel` would yield 82 kv positions that are actually time slices, and
> `token_axis: time` would transpose to 128 positions that are actually features. The knob names
> describe the transpose, not the semantics. Rename before anyone runs this, or it will be
> misconfigured.

## 4. Cost and what would have to be re-done

The quantizer change is small; the consequences are not. Everything downstream of the discrete
interface is shaped by 128 tokens:

- **tokenizer retrain** — the decoder (`Conv_Decoder`) expects (B, 128, L), so a transpose back
  is needed before reconstruction; the RVQ is re-initialised at `dim=128` and cannot warm-start
  from the current codebooks (different vector space, and the implicit-neural levels are
  MLP-conditioned).
- **Stage-1 bridge retrain** — `num_steps` 128→82, `codebook_dim` 82→128.
- **Stage-3 LLM retrain** — the whole point is to test transfer.
- No existing checkpoint is reusable. This is Step D territory (tokenizer retrain, medium risk),
  not a drop-in.

## 5. Recommendation

Worth doing, but **not before R1 reports**. R1 is measuring whether the champion's gain comes
from the time axis or from continuous `z`. Those two answers imply different things here:

- **If continuous `z` carries the gain** → the discrete interface is the bottleneck, and a
  time-major *tokenizer* is exactly the right fix: it puts into the tokens what the bridge is
  currently having to recover by bypassing them.
- **If the axis carries the gain** → we already capture most of the benefit in the bridge for
  free, and a tokenizer retrain buys much less.

Two cheap pre-checks, neither needing a tokenizer retrain. **Running now:**
`scripts/run_axis_depth_sweep.sh` — the Step-3.1 MIL probe on the tensor **reconstructed from
the current channel-major codes** at depth 1/2/4/8 (`--rvq_depth`, CPU so it cannot OOM the
training runs). This measures how much temporal localisation the *existing* discrete bottleneck
destroys, against the continuous-`z` baseline of time-token 0.86 vs channel-token 0.58.

**The more decisive one, and the one the rebuild decision actually needs:** quantize the
*transposed* `z` offline — k-means or FSQ over the 82 time-slice vectors at a few codebook sizes,
optionally 2-level residual — then run the same MIL time-token probe on those. That gives
continuous 0.86 versus discrete-time-tokens at k = 512/1024/4096, i.e. what a time-major
tokenizer would actually cost at the discrete interface, with **zero tokenizer training**. If
discrete time-slices hold ≥ ~0.83, the quantizer+decoder retrain is justified (encoder stays
frozen, so it is a partial rebuild); if they collapse, it is not.

## 6. What the literature says about the axis (added Aug 27)

- **Our layout is unoccupied, not merely unusual.** Across audio (SoundStream, EnCodec, Mimi),
  video (MagViT-v2, Cosmos), EEG (LaBraM, NeuroLM, TFM-Tokenizer, BioCodec, NeuroRVQ) and ECG
  (HeartLLM/DiagECG AAAI 2026, ECG-Byte MLHC 2025, HeartLang ICLR 2025, HeartcareGPT CVPR 2026),
  every *discrete* tokenizer quantizes a per-time-step, per-space-time-cell or per-beat vector —
  with channels folded into the feature dim or run as independent streams — or abandons indexing
  entirely for a learned 1-D latent. **No published discrete tokenizer quantizes per-channel time
  profiles.**
- **A quantizer-axis head-to-head does not exist** for any biosignal. Building one would be the
  first. Caveat worth keeping: nobody built channel-major, so the missing comparison is also weak
  evidence the field considered it closed by construction.
- **But an encoder-level head-to-head does exist, and our own Direction 1 page documents it** —
  so "no head-to-head exists" was half wrong. ST-MEM (ICLR 2024) Table 1: time-axis patching beats
  lead-axis under frozen linear eval (0.81 vs 0.78 PTB-XL), **the sign flips under full
  fine-tuning**, and a lead×time **grid with lead identity beats both** (0.84 / 0.94).
  K-MERL corroborates: −3.1 AUROC when lead-specific tokenization is removed.
- **Leads are the RGB analogy, not the H×W analogy** — a small fixed set with no translation
  invariance. Video tokenizers fold RGB into features and never make it a token axis.
- **Correction to Direction 1 §4.2b**, which claims "no system was found that emits one token per
  channel into an LLM": **Q-Heart** [preprint, arXiv:2505.06296] feeds exactly 12 lead tokens into
  Llama-1B and posts the strongest signal-based ECG-QA average in that review (0.614). The page
  contradicts itself — the counterexample sits in its own §6.2b table. The defensible narrower
  claim, which is still our novelty: *no discrete tokenizer anywhere quantizes per-channel, and no
  discrete channel-token stream has ever been fed to an LLM.*
- **Do not cite the NeurIPS 2025 workshop paper** "Towards Clinically Faithful ECG Reports via
  Quantization-Based Tokenization" as independent corroboration — it appears to be our own group's.
