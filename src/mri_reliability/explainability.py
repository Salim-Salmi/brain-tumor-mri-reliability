"""Batched Grad-CAM (moved verbatim from the original ``code/common.py``).
Explanation-instability scores computed from the maps are in ``signals.cam_signals``."""
import torch.nn.functional as F


# ---------------------------------------------------------------- Grad-CAM
class GradCAM:
    """Batched Grad-CAM (Selvaraju et al., 2017) for a fixed target class per sample.

    Because the network is in eval mode (BatchNorm uses running statistics), samples
    in a batch are independent, so backpropagating sum_i z_{i, c_i} yields per-sample
    gradients.
    """

    def __init__(self, model, layer):
        self.model, self.acts, self.grads = model, None, None
        layer.register_forward_hook(lambda m, i, o: setattr(self, "acts", o))
        layer.register_full_backward_hook(lambda m, gi, go: setattr(self, "grads", go[0]))

    def __call__(self, inp, target):
        self.model.zero_grad(set_to_none=True)
        inp = inp.clone().requires_grad_(True)
        logits = self.model(inp)
        logits.gather(1, target.view(-1, 1)).sum().backward()
        w = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * self.acts).sum(1))  # (N,h,w) raw (unnormalised)
        return logits.detach(), cam.detach()
