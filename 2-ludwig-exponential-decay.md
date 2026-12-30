Title: fix(lr_scheduler): start the exponential decay at the base learning rate
Repository: ludwig-ai/ludwig, into main
Branch: fix/exponential-decay-start

---

The exponential decay is documented as `lr *= decay_rate^(step / decay_steps)`, but the code uses `1 + step / decay_steps` as the exponent. Training therefore starts one full decay too low and never uses the configured learning rate, also not at the end of the warmup. With `staircase`, the exponent is rounded up, so the learning rate drops a second time right after the first step.

With `learning_rate: 1.0`, `decay_rate: 0.5` and `decay_steps: 10`:

| step | 0 | 1 | 9 | 10 | 20 |
|---|---|---|---|---|---|
| before | 0.5 | 0.467 | 0.268 | 0.25 | 0.125 |
| after | 1.0 | 0.933 | 0.536 | 0.5 | 0.25 |
| before, `staircase` | 0.5 | 0.25 | 0.25 | 0.25 | 0.125 |
| after, `staircase` | 1.0 | 1.0 | 1.0 | 0.5 | 0.25 |

The exponent is now `step / decay_steps`, rounded down with `staircase`. That is also what the description of `decay_steps` says: the learning rate has decayed by a factor of `decay_rate` when the training step reaches `decay_steps`. I removed the "plus one" from the sentence before it.

This raises the learning rate of existing configs that use `decay: exponential` by a factor of `1 / decay_rate`, which is about 4% with the default of 0.96. If the extra decay was on purpose, I can change the documentation instead.

`test_lr_scheduler_warmup_decay` asserted that the exponential schedule is below the base learning rate at the end of the warmup, unlike the linear and cosine ones. It now expects the base learning rate for all three. A new test checks both variants step by step. Both tests fail without the fix. I ran `tests/ludwig/modules/test_lr_scheduler.py`, not the full suite.

Assisted by Claude Code
