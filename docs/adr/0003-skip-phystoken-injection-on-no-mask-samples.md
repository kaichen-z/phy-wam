---
status: accepted
---

# Skip PhysToken Injection on No-Mask Samples

Online GR1 PhysToken conditioning must distinguish a normal data outcome from a SAM3 system fault. If SAM3 runs successfully but returns no usable foreground mask, the canonical behavior is to skip PhysToken Injection rather than error, fall back to the raw image, or inject zero or placeholder PhysTokens: ordinary training and inference fall back to pure Reason1 conditioning, while PhysToken-Only Training treats that sample as a no-update step because no trainable PhysToken path remains once injection is skipped. If SAM3 itself fails at runtime (for example missing weights, OOM, or API errors), the run still errors instead of silently degrading to no-mask semantics. This keeps the PhysToken conditioning distribution honest, avoids teaching the resampler on fabricated inputs, and preserves visibility into real infrastructure failures.
