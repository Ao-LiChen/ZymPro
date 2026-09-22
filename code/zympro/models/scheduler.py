from __future__ import annotations

import torch

from .symmetry import sample_symmetric_noise, symmetrize_zero_diagonal


REACTION_MODE_KEEP = 0
REACTION_MODE_NUM_CLEAN_STATES = 6
REACTION_MODE_MASK = 6


class DDPMScheduler:
    """Small DDPM scheduler wrapper for Stage 1 TS pair diffusion."""

    def __init__(
        self,
        num_timesteps: int = 1000,
        beta_start: float = 1e-4,
        beta_end: float = 2e-2,
        schedule: str = "linear",
        timestep_sampling: str = "uniform",
        logit_normal_mean: float = 0.8,
        logit_normal_std: float = 1.7,
        uniform_mix_prob: float = 0.0,
        ddim_grid_steps: int = 25,
        ddim_grid_jitter: int = 0,
        high_noise_mix_prob: float = 0.0,
        high_noise_min_t: int | None = None,
        device: torch.device | None = None,
    ) -> None:
        self.num_timesteps = int(num_timesteps)
        schedule = str(schedule).lower()
        if schedule == "linear":
            betas = torch.linspace(beta_start, beta_end, self.num_timesteps, dtype=torch.float32, device=device)
        elif schedule == "cosine":
            betas = self._cosine_betas(self.num_timesteps, device=device)
        else:
            raise ValueError(f"unsupported beta schedule: {schedule}")
        self.schedule = schedule
        self.timestep_sampling = str(timestep_sampling or "uniform").lower()
        self.logit_normal_mean = float(logit_normal_mean)
        self.logit_normal_std = float(logit_normal_std)
        self.uniform_mix_prob = float(uniform_mix_prob)
        self.ddim_grid_steps = int(ddim_grid_steps)
        self.ddim_grid_jitter = int(ddim_grid_jitter)
        self.high_noise_mix_prob = float(high_noise_mix_prob)
        self.high_noise_min_t = None if high_noise_min_t is None else int(high_noise_min_t)
        alphas = 1.0 - betas
        self.betas = betas
        self.alphas = alphas
        self.alpha_bars = torch.cumprod(alphas, dim=0)

    @staticmethod
    def _cosine_betas(num_timesteps: int, *, device: torch.device | None = None, s: float = 0.008) -> torch.Tensor:
        steps = torch.arange(num_timesteps + 1, dtype=torch.float64, device=device)
        x = steps / float(num_timesteps)
        alpha_bars = torch.cos(((x + s) / (1.0 + s)) * torch.pi * 0.5).pow(2)
        alpha_bars = alpha_bars / alpha_bars[0].clamp_min(1e-12)
        betas = 1.0 - (alpha_bars[1:] / alpha_bars[:-1].clamp_min(1e-12))
        return betas.clamp(1e-8, 0.999).to(dtype=torch.float32)

    def to(self, device: torch.device) -> "DDPMScheduler":
        self.betas = self.betas.to(device)
        self.alphas = self.alphas.to(device)
        self.alpha_bars = self.alpha_bars.to(device)
        return self

    def sample_timesteps(self, batch_size: int, device: torch.device) -> torch.Tensor:
        if self.timestep_sampling in {"uniform", "randint"}:
            t = torch.randint(0, self.num_timesteps, (batch_size,), device=device, dtype=torch.long)
        elif self.timestep_sampling == "logit_normal_clean_biased":
            z = torch.randn((batch_size,), device=device) * self.logit_normal_std + self.logit_normal_mean
            # Positive means bias toward cleaner/lower-t samples for zympro where t=0 is clean.
            u = 1.0 - torch.sigmoid(z)
            t = torch.clamp((u * float(self.num_timesteps - 1)).round(), 0, self.num_timesteps - 1).long()
            mix = float(self.uniform_mix_prob)
            if mix > 0.0:
                uniform_t = torch.randint(0, self.num_timesteps, (batch_size,), device=device, dtype=torch.long)
                use_uniform = torch.rand((batch_size,), device=device) < mix
                t = torch.where(use_uniform, uniform_t, t)
        elif self.timestep_sampling in {"ddim_grid", "ddim_grid_uniform"}:
            steps = max(2, int(self.ddim_grid_steps))
            grid = torch.linspace(self.num_timesteps - 1, 0, steps, device=device).round().long().unique(sorted=True)
            choice = torch.randint(0, int(grid.numel()), (batch_size,), device=device, dtype=torch.long)
            t = grid.index_select(0, choice)
            jitter = int(self.ddim_grid_jitter)
            if jitter > 0:
                offsets = torch.randint(-jitter, jitter + 1, (batch_size,), device=device, dtype=torch.long)
                t = (t + offsets).clamp(0, self.num_timesteps - 1)
            mix = float(self.uniform_mix_prob)
            if mix > 0.0:
                uniform_t = torch.randint(0, self.num_timesteps, (batch_size,), device=device, dtype=torch.long)
                use_uniform = torch.rand((batch_size,), device=device) < mix
                t = torch.where(use_uniform, uniform_t, t)
        else:
            raise ValueError(f"unsupported timestep_sampling: {self.timestep_sampling}")

        high_mix = float(self.high_noise_mix_prob)
        if high_mix > 0.0:
            min_t = self.high_noise_min_t
            if min_t is None:
                min_t = int(round(0.9 * float(self.num_timesteps - 1)))
            min_t = max(0, min(int(min_t), self.num_timesteps - 1))
            high_t = torch.randint(min_t, self.num_timesteps, (batch_size,), device=device, dtype=torch.long)
            use_high = torch.rand((batch_size,), device=device) < high_mix
            t = torch.where(use_high, high_t, t)
        return t

    def alpha_bar(self, t: torch.Tensor) -> torch.Tensor:
        return self.alpha_bars.to(t.device).index_select(0, t.long())

    def reaction_mode_gamma(self, t: torch.Tensor) -> torch.Tensor:
        """Clean-state survival probability for absorbing-mask diffusion.

        The continuous scheduler stores ``alpha_bar`` only at indices
        ``0, ..., num_timesteps - 1``.  For reaction modes, those endpoints
        must be exactly clean and exactly masked, respectively, even though
        the underlying cosine/linear schedule does not have exact endpoints.
        """
        if self.num_timesteps < 2:
            raise ValueError("reaction-mode diffusion requires at least two timesteps")
        if not isinstance(t, torch.Tensor):
            raise TypeError("t must be a torch.Tensor")
        if t.dtype == torch.bool or t.dtype.is_floating_point or t.dtype.is_complex:
            raise TypeError(f"t must have an integer dtype, got {t.dtype}")
        if torch.any(t < 0) or torch.any(t >= self.num_timesteps):
            raise IndexError(
                "reaction-mode timestep is out of range: "
                f"expected [0, {self.num_timesteps - 1}]"
            )

        indices = t.long()
        alpha_bars = self.alpha_bars.to(indices.device)
        alpha_t = alpha_bars.index_select(0, indices.reshape(-1)).reshape(indices.shape)
        alpha_0 = alpha_bars[0]
        alpha_T = alpha_bars[-1]
        denom = alpha_0 - alpha_T
        if not torch.isfinite(denom) or denom <= 0:
            raise RuntimeError("alpha_bar schedule cannot define reaction-mode endpoints")

        gamma = ((alpha_t - alpha_T) / denom).clamp(0.0, 1.0)
        # Avoid endpoint drift from finite-precision arithmetic.
        gamma = torch.where(indices == 0, torch.ones_like(gamma), gamma)
        gamma = torch.where(
            indices == self.num_timesteps - 1,
            torch.zeros_like(gamma),
            gamma,
        )
        return gamma

    def q_sample_reaction_modes(
        self,
        clean_actions: torch.Tensor,
        t: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample ``A_t`` from the six-state absorbing-mask forward process.

        Only valid entries in the strict upper triangle are sampled.  They are
        mirrored afterwards; diagonal and invalid/padded entries are KEEP.
        """
        self._validate_reaction_mode_matrix(clean_actions, allow_mask=False, name="clean_actions")
        batch_size, num_atoms, _ = clean_actions.shape
        timesteps = self._reaction_mode_batch_timesteps(
            t,
            batch_size=batch_size,
            device=clean_actions.device,
            name="t",
        )
        pair_mask = self._reaction_mode_valid_mask(clean_actions, valid_mask)
        gamma = self.reaction_mode_gamma(timesteps)

        upper_triangle = torch.triu(
            torch.ones((num_atoms, num_atoms), dtype=torch.bool, device=clean_actions.device),
            diagonal=1,
        )
        eligible = pair_mask & upper_triangle.unsqueeze(0)
        state_upper = torch.full_like(clean_actions, REACTION_MODE_KEEP)
        num_eligible = int(eligible.sum().item())
        if num_eligible:
            draws = torch.rand(
                (num_eligible,),
                device=clean_actions.device,
                generator=generator,
            )
            gamma_per_pair = gamma.view(batch_size, 1, 1).expand_as(clean_actions)[eligible]
            sampled = torch.where(
                draws < gamma_per_pair,
                clean_actions[eligible],
                torch.full_like(clean_actions[eligible], REACTION_MODE_MASK),
            )
            state_upper[eligible] = sampled

        state = state_upper + state_upper.transpose(-1, -2)
        return state, gamma

    def reverse_reveal_reaction_modes(
        self,
        state_t: torch.Tensor,
        clean_probs: torch.Tensor,
        t: torch.Tensor,
        s: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Reveal masked action states for a reverse jump from ``t`` to ``s``.

        ``clean_probs`` contains a categorical distribution over the six clean
        actions.  Already revealed actions are immutable; only MASK entries can
        change.  The reverse direction requires ``s <= t``.
        """
        self._validate_reaction_mode_matrix(state_t, allow_mask=True, name="state_t")
        if clean_probs.shape != state_t.shape + (REACTION_MODE_NUM_CLEAN_STATES,):
            raise ValueError(
                "clean_probs must have shape "
                f"{state_t.shape + (REACTION_MODE_NUM_CLEAN_STATES,)}, "
                f"got {tuple(clean_probs.shape)}"
            )
        if not clean_probs.dtype.is_floating_point:
            raise TypeError(f"clean_probs must have a floating dtype, got {clean_probs.dtype}")
        if clean_probs.device != state_t.device:
            raise ValueError("clean_probs and state_t must be on the same device")

        batch_size, num_atoms, _ = state_t.shape
        timesteps_t = self._reaction_mode_batch_timesteps(
            t,
            batch_size=batch_size,
            device=state_t.device,
            name="t",
        )
        timesteps_s = self._reaction_mode_batch_timesteps(
            s,
            batch_size=batch_size,
            device=state_t.device,
            name="s",
        )
        if torch.any(timesteps_s > timesteps_t):
            raise ValueError("reaction-mode reverse step requires s <= t")

        gamma_t = self.reaction_mode_gamma(timesteps_t)
        gamma_s = self.reaction_mode_gamma(timesteps_s)
        denom = 1.0 - gamma_t
        reveal_prob = torch.where(
            denom > torch.finfo(gamma_t.dtype).eps,
            (gamma_s - gamma_t) / denom.clamp_min(torch.finfo(gamma_t.dtype).eps),
            torch.zeros_like(gamma_t),
        ).clamp(0.0, 1.0)
        # The clean endpoint is absorbing in reverse too: no valid MASK may
        # survive a jump to s=0, including the degenerate t=s=0 call.
        reveal_prob = torch.where(timesteps_s == 0, torch.ones_like(reveal_prob), reveal_prob)

        pair_mask = self._reaction_mode_valid_mask(state_t, valid_mask)
        upper_triangle = torch.triu(
            torch.ones((num_atoms, num_atoms), dtype=torch.bool, device=state_t.device),
            diagonal=1,
        )
        eligible = pair_mask & upper_triangle.unsqueeze(0)
        state_upper = torch.full_like(state_t, REACTION_MODE_KEEP)
        state_upper[eligible] = state_t[eligible]

        masked_upper = eligible & (state_t == REACTION_MODE_MASK)
        num_masked = int(masked_upper.sum().item())
        if num_masked:
            draws = torch.rand(
                (num_masked,),
                device=state_t.device,
                generator=generator,
            )
            reveal_per_pair = reveal_prob.view(batch_size, 1, 1).expand_as(state_t)[masked_upper]
            reveal = draws < reveal_per_pair
            if torch.any(reveal):
                masked_probs = clean_probs[masked_upper]
                probs_to_sample = masked_probs[reveal]
                if not torch.all(torch.isfinite(probs_to_sample)):
                    raise ValueError("clean_probs contains non-finite values at reveal positions")
                if torch.any(probs_to_sample < 0):
                    raise ValueError("clean_probs contains negative values at reveal positions")
                normalizer = probs_to_sample.sum(dim=-1, keepdim=True)
                if torch.any(normalizer <= 0):
                    raise ValueError("clean_probs must have positive mass at reveal positions")
                probs_to_sample = probs_to_sample / normalizer
                sampled_actions = torch.multinomial(
                    probs_to_sample,
                    num_samples=1,
                    replacement=True,
                    generator=generator,
                ).squeeze(-1)
                masked_indices = masked_upper.nonzero(as_tuple=True)
                reveal_indices = tuple(index[reveal] for index in masked_indices)
                state_upper[reveal_indices] = sampled_actions.to(dtype=state_upper.dtype)

        state_s = state_upper + state_upper.transpose(-1, -2)
        return state_s, reveal_prob

    @staticmethod
    def _validate_reaction_mode_matrix(
        state: torch.Tensor,
        *,
        allow_mask: bool,
        name: str,
    ) -> None:
        if not isinstance(state, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if state.ndim != 3 or state.shape[-2] != state.shape[-1]:
            raise ValueError(f"{name} must have shape [B, N, N], got {tuple(state.shape)}")
        if state.dtype == torch.bool or state.dtype.is_floating_point or state.dtype.is_complex:
            raise TypeError(f"{name} must have an integer dtype, got {state.dtype}")
        max_state = REACTION_MODE_MASK if allow_mask else REACTION_MODE_NUM_CLEAN_STATES - 1
        if state.numel() and (torch.any(state < 0) or torch.any(state > max_state)):
            raise ValueError(f"{name} values must lie in [0, {max_state}]")

    @staticmethod
    def _reaction_mode_batch_timesteps(
        t: torch.Tensor,
        *,
        batch_size: int,
        device: torch.device,
        name: str,
    ) -> torch.Tensor:
        if not isinstance(t, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if t.dtype == torch.bool or t.dtype.is_floating_point or t.dtype.is_complex:
            raise TypeError(f"{name} must have an integer dtype, got {t.dtype}")
        t = t.to(device=device)
        if t.ndim == 0:
            return t.long().expand(batch_size)
        if t.ndim != 1 or t.shape[0] != batch_size:
            raise ValueError(f"{name} must be scalar or have shape [{batch_size}], got {tuple(t.shape)}")
        return t.long()

    @staticmethod
    def _reaction_mode_valid_mask(
        state: torch.Tensor,
        valid_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        if valid_mask is None:
            return torch.ones_like(state, dtype=torch.bool)
        if not isinstance(valid_mask, torch.Tensor):
            raise TypeError("valid_mask must be a torch.Tensor")
        if valid_mask.dtype != torch.bool:
            raise TypeError(f"valid_mask must have dtype bool, got {valid_mask.dtype}")
        if valid_mask.shape != state.shape:
            raise ValueError(
                f"valid_mask must have shape {tuple(state.shape)}, got {tuple(valid_mask.shape)}"
            )
        if valid_mask.device != state.device:
            raise ValueError("valid_mask and state must be on the same device")
        if not torch.equal(valid_mask, valid_mask.transpose(-1, -2)):
            raise ValueError("valid_mask must be symmetric")
        return valid_mask

    def timestep_gate(self, t: torch.Tensor) -> torch.Tensor:
        """TS-to-product guidance gate g_t = sqrt(alpha_bar_t)."""
        return self.alpha_bar(t).sqrt()

    def clean_fraction(self, t: torch.Tensor, *, schedule: str = "linear") -> torch.Tensor:
        """Fraction of the clean target revealed when t=0 is clean and t=T-1 is the source state."""
        denom = max(int(self.num_timesteps) - 1, 1)
        progress = 1.0 - t.to(dtype=torch.float32) / float(denom)
        progress = progress.clamp(0.0, 1.0)
        if str(schedule or "linear").lower() == "cosine":
            progress = torch.sin(progress * torch.pi * 0.5).pow(2)
        elif str(schedule or "linear").lower() != "linear":
            raise ValueError(f"unsupported clean-fraction schedule: {schedule}")
        return progress

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        ab = self.alpha_bar(t).to(dtype=x0.dtype)
        view = (x0.shape[0],) + (1,) * (x0.ndim - 1)
        out = ab.sqrt().view(view) * x0 + (1.0 - ab).sqrt().view(view) * noise
        if x0.ndim == 3 and x0.shape[1] == x0.shape[2]:
            out = symmetrize_zero_diagonal(out)
        return out

    def q_sample_zero_to_x0(
        self,
        x0: torch.Tensor,
        t: torch.Tensor,
        *,
        schedule: str = "linear",
        noise: torch.Tensor | None = None,
        noise_scale: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Deterministic zero-to-target interpolation with optional tiny perturbation."""
        frac = self.clean_fraction(t, schedule=schedule).to(device=x0.device, dtype=x0.dtype)
        view = (x0.shape[0],) + (1,) * (x0.ndim - 1)
        clean_state = frac.view(view) * x0
        out = clean_state
        if noise is not None and float(noise_scale) > 0.0:
            out = out + float(noise_scale) * (1.0 - frac).view(view) * noise.to(device=x0.device, dtype=x0.dtype)
        if x0.ndim == 3 and x0.shape[1] == x0.shape[2]:
            out = symmetrize_zero_diagonal(out)
            clean_state = symmetrize_zero_diagonal(clean_state)
        return out, clean_state

    def q_sample_symmetric(self, x0: torch.Tensor, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        noise = sample_symmetric_noise(tuple(x0.shape), device=x0.device, dtype=x0.dtype)
        return self.q_sample(x0, t, noise), noise

    def predict_x0(self, xt: torch.Tensor, eps_hat: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        ab = self.alpha_bar(t).to(dtype=xt.dtype).clamp_min(1e-8)
        view = (xt.shape[0],) + (1,) * (xt.ndim - 1)
        x0_hat = (xt - (1.0 - ab).sqrt().view(view) * eps_hat) / ab.sqrt().view(view)
        if xt.ndim == 3 and xt.shape[1] == xt.shape[2]:
            x0_hat = symmetrize_zero_diagonal(x0_hat)
        return x0_hat

    def ddpm_step(self, xt: torch.Tensor, eps_hat: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """One ancestral DDPM reverse step. Used for inference smoke paths."""
        beta_t = self.betas.to(xt.device).index_select(0, t.long()).to(dtype=xt.dtype)
        alpha_t = self.alphas.to(xt.device).index_select(0, t.long()).to(dtype=xt.dtype)
        ab_t = self.alpha_bar(t).to(dtype=xt.dtype)
        view = (xt.shape[0],) + (1,) * (xt.ndim - 1)
        mean = (xt - beta_t.view(view) / (1.0 - ab_t).sqrt().view(view) * eps_hat) / alpha_t.sqrt().view(view)
        noise = sample_symmetric_noise(tuple(xt.shape), device=xt.device, dtype=xt.dtype)
        nonzero = (t > 0).to(dtype=xt.dtype).view(view)
        out = mean + nonzero * beta_t.sqrt().view(view) * noise
        return symmetrize_zero_diagonal(out)
