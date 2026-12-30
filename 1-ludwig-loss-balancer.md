Title: fix(loss_balancing): keep the optimizer from training the FAMO, GradNorm and Nash-MTL weights
Repository: ludwig-ai/ludwig, into main
Branch: fix/loss-balancer-weights

---

`famo`, `gradnorm` and `nash_mtl` set their task weights themselves, in `post_step`, after every optimizer step. The weights are also trainable parameters of the model, so the optimizer trains them as well, on the total loss.

It matters most for FAMO. For the optimizer, the easiest way to lower the total is to move weight to the task with the lowest loss, while FAMO is meant to help the tasks that make the least progress. Its own update moves a weight by `loss_balancing_lr` times the relative change of the loss, which is much smaller than a step of Adam. With one task that is easy to learn and one that is mostly noise, trained with Adam at 0.001 for 3000 steps, the weights end up as follows:

| | easy task | hard task |
|---|---|---|
| before | 0.97 | 0.03 |
| after | 0.48 | 0.52 |

For GradNorm and Nash-MTL the difference is small, because `post_step` moves their weights by 10% towards the target each time.

This sets `requires_grad=False` on these weights, so only `post_step` changes them. They stay parameters with the same names, so existing checkpoints still load, including the state of the optimizer. The log variances of `uncertainty` are meant to be learned and stay trainable.

Two existing tests asserted that the weights of FAMO and Nash-MTL receive a gradient. They now check that the gradient reaches the losses, and the `test_has_learnable_parameters` tests of the three balancers have a new name. The new tests check that a step of the optimizer leaves the weights of all three balancers alone, and that FAMO keeps equal weights when no loss changes. They fail without the fix. I ran `tests/ludwig/modules/test_loss_balancing.py`, `test_pareto_mtl.py` and `tests/ludwig/test_presets.py`, not the full suite.

Assisted by Claude Code
