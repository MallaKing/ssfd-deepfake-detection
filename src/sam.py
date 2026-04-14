"""
src/sam.py
──────────
Sharpness-Aware Minimisation (SAM) Optimiser
Foret et al., "Sharpness-Aware Minimization for Efficiently Improving
Generalization", arXiv:2010.01412 — as used in the paper.

Why SAM instead of Adam?
────────────────────────
Standard Adam finds the nearest local minimum in the loss landscape.
These minima are often SHARP — small perturbations to the weights cause
large accuracy drops. This is exactly what happens at test time when the
data distribution shifts from FaceForensics++ to Celeb-DF or DFDC.

SAM instead finds FLAT minima by solving:
    min_w  max_{||ε||≤ρ}  L(w + ε)

i.e. it minimises the WORST-CASE loss within a ρ-ball around the current
weights. Flat minima remain low-loss under weight perturbation → robust
to distribution shift between training and unseen test datasets.

Two-step update
───────────────
Step 1 (first_step):
    Perturb weights toward steepest ascent direction:
        w̃ = w + ρ · ∇L / ||∇L||

Step 2 (second_step):
    Compute gradients at w̃, then update original weights:
        w ← w − lr · ∇_w̃ L

Usage
─────
    sam = SAM(model.parameters(), torch.optim.Adam, rho=0.05, lr=1e-3)

    # First forward + backward
    loss = compute_loss(model(x))
    loss.backward()
    sam.first_step(zero_grad=True)

    # Second forward + backward
    loss2 = compute_loss(model(x))
    loss2.backward()
    sam.second_step(zero_grad=True)

Authors: Sahaj Malla & Shahid Ubaid Maknoo
"""

import torch


class SAM(torch.optim.Optimizer):
    """
    Sharpness-Aware Minimisation optimiser.

    Wraps any base optimiser (Adam, SGD, etc.) and adds the two-step
    SAM update on top.

    Args:
        params          : model parameters (same as any optimiser)
        base_optimizer  : base optimiser CLASS (e.g. torch.optim.Adam)
        rho             : neighbourhood radius for perturbation. Default: 0.05.
        **kwargs        : keyword arguments forwarded to base_optimizer
                          (e.g. lr=1e-3, weight_decay=1e-4)
    """

    def __init__(self, params, base_optimizer, rho: float = 0.05, **kwargs):
        assert rho >= 0.0, f"Invalid rho value: {rho}"
        defaults = dict(rho=rho, **kwargs)
        super().__init__(params, defaults)

        # Instantiate the base optimiser with the same param groups
        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
        self.param_groups   = self.base_optimizer.param_groups

    # ── Step 1: perturb weights ───────────────────────────────────────────────

    @torch.no_grad()
    def first_step(self, zero_grad: bool = False):
        """
        Perturb weights in the gradient direction (climb to local max).
        Call after loss.backward() on the FIRST forward pass.

        Args:
            zero_grad: if True, zero gradients after perturbation.
        """
        grad_norm = self._grad_norm()
        for group in self.param_groups:
            scale = group["rho"] / (grad_norm + 1e-12)
            for p in group["params"]:
                if p.grad is None:
                    continue
                # ε_w = ρ · g / ||g||
                e_w = p.grad * scale.to(p)
                p.add_(e_w)                         # w̃ = w + ε_w
                self.state[p]["e_w"] = e_w          # store for step 2

        if zero_grad:
            self.zero_grad()

    # ── Step 2: restore and update ────────────────────────────────────────────

    @torch.no_grad()
    def second_step(self, zero_grad: bool = False):
        """
        Restore original weights, then apply the base optimiser update
        using gradients computed at the perturbed point.
        Call after loss.backward() on the SECOND forward pass.

        Args:
            zero_grad: if True, zero gradients after update.
        """
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                p.sub_(self.state[p]["e_w"])        # restore: w = w̃ − ε_w

        self.base_optimizer.step()                  # standard gradient step

        if zero_grad:
            self.zero_grad()

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _grad_norm(self) -> torch.Tensor:
        """Compute the global gradient L2 norm across all parameters."""
        shared_device = self.param_groups[0]["params"][0].device
        norm = torch.stack([
            p.grad.norm(p=2).to(shared_device)
            for group in self.param_groups
            for p in group["params"]
            if p.grad is not None
        ]).norm(p=2)
        return norm

    def step(self, closure=None):
        raise NotImplementedError(
            "SAM does not support .step(). "
            "Use .first_step() and .second_step() instead."
        )
