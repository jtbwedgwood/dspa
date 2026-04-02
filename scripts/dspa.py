import torch

from sae_lens import HookedSAETransformer, SAE

from .utils import (
    encode_prompt_sae_acts,
    generate_with_augmented_and_ablated_latents,
    get_prompt_token_len,
)


def _build_output_list(output_indices: torch.Tensor, weighted_diff_scores: torch.Tensor):
    if output_indices.numel() == 0:
        return []

    out = []
    for out_idx in output_indices.tolist():
        col = weighted_diff_scores[:, out_idx]
        nz = (col != 0).nonzero(as_tuple=False).squeeze(1)
        input_latents = [
            {"idx": int(in_idx), "weighted_score": float(col[in_idx].item())}
            for in_idx in nz.tolist()
        ]
        input_latents.sort(key=lambda d: abs(d["weighted_score"]), reverse=True)
        total_abs = sum(abs(d["weighted_score"]) for d in input_latents)
        out.append({"idx": int(out_idx), "input_latents": input_latents, "_total_abs": total_abs})

    out.sort(key=lambda d: d["_total_abs"], reverse=True)
    for d in out:
        d.pop("_total_abs", None)
    return out


def generate_with_dspa(
    model: HookedSAETransformer,
    input_sae: SAE,
    output_sae: SAE,
    prompt: str,
    input_layer: int,
    output_layer: int,
    cutoffs: torch.Tensor,
    conditional_diff_avg_acts: torch.Tensor,
    k_latents_prompt: int = 32,
    k_latents_diff: int = 16,
    augment_factor: float = 0.5,
    ablate_factor: float = 0.5,
    gen_kwargs: dict = dict(
        max_new_tokens=128,
        stop_at_eos=True,
        temperature=0.7,
    ),
    device: str = "cuda",
    mode: str = "both",
    instrument: bool = False,
    contrafactual_log: bool = False,
    contrafactual_lookahead_tokens: int = 1,
):
    print("Starting DSPA generation with parameters:")
    print(f"  input_layer: {input_layer}")
    print(f"  output_layer: {output_layer}")
    print(f"  k_latents_prompt: {k_latents_prompt}")
    print(f"  k_latents_diff: {k_latents_diff}")
    print(f"  mode: {mode}")
    if mode in ["augment", "both"]:
        print(f"  augment_factor: {augment_factor}")
    if mode in ["ablate", "both"]:
        print(f"  ablate_factor: {ablate_factor}")

    log = {}
    prompt_acts = encode_prompt_sae_acts(
        model=model,
        sae=input_sae,
        prompt=prompt,
        layer=input_layer,
    )
    pct_active_prompt = (prompt_acts > 0).to(prompt_acts.dtype).mean(dim=0)
    pct_active_prompt_above_cutoff = torch.where(
        pct_active_prompt > cutoffs,
        pct_active_prompt,
        0.0,
    )
    n_latents_above_cutoff = (pct_active_prompt_above_cutoff > 0).sum().item()
    if instrument:
        log["n_latents_above_cutoff"] = n_latents_above_cutoff
    k = min(k_latents_prompt, n_latents_above_cutoff)
    _, topk_prompt_indices = torch.topk(pct_active_prompt_above_cutoff, k=k)
    topk_prompt_mask = torch.zeros_like(pct_active_prompt).scatter_(0, topk_prompt_indices, 1.0)
    topk_prompt_weights = pct_active_prompt * topk_prompt_mask
    if instrument:
        topk_prompt_weights_vals = pct_active_prompt[topk_prompt_indices]
        log["topk_input_latents"] = [
            {"idx": int(idx), "weight": float(weight)}
            for idx, weight in zip(topk_prompt_indices.tolist(), topk_prompt_weights_vals.tolist())
        ]

    weighted_diff_scores = conditional_diff_avg_acts * topk_prompt_weights.unsqueeze(1)
    weighted_diff_scores_sum = weighted_diff_scores.sum(dim=0)

    if mode in ["augment", "both"]:
        k_pos = min(k_latents_diff, (weighted_diff_scores_sum > 0).sum().item())
        _, augment_indices = torch.topk(weighted_diff_scores_sum, k=k_pos)
    else:
        augment_indices = torch.tensor([])
        augment_factor = 0.0
    if mode in ["ablate", "both"]:
        k_neg = min(k_latents_diff, (weighted_diff_scores_sum < 0).sum().item())
        _, ablate_indices = torch.topk(-weighted_diff_scores_sum, k=k_neg)
    else:
        ablate_indices = torch.tensor([])
        ablate_factor = 0.0
    if instrument:
        log["augment_latents"] = _build_output_list(augment_indices, weighted_diff_scores)
        log["ablate_latents"] = _build_output_list(ablate_indices, weighted_diff_scores)

    def _get_logits(model_out: torch.Tensor | object) -> torch.Tensor:
        return model_out.logits if hasattr(model_out, "logits") else model_out

    def _sample_next_token(
        logits: torch.Tensor,
        do_sample: bool,
        temperature: float,
        top_k: int | None = None,
        top_p: float | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        if (not do_sample) or temperature is None or temperature <= 0.0:
            return torch.argmax(logits, dim=-1, keepdim=True)

        logits = logits / temperature
        if top_k is not None and top_k > 0:
            top_k = min(top_k, logits.shape[-1])
            values, _ = torch.topk(logits, top_k)
            min_values = values[..., -1, None]
            logits = torch.where(logits < min_values, torch.full_like(logits, -float("inf")), logits)

        if top_p is not None and 0 < top_p < 1:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True)
            probs = torch.softmax(sorted_logits, dim=-1)
            cum_probs = torch.cumsum(probs, dim=-1)
            mask = cum_probs > top_p
            mask[..., 1:] = mask[..., :-1].clone()
            mask[..., 0] = False
            sorted_logits = torch.where(mask, torch.full_like(sorted_logits, -float("inf")), sorted_logits)
            logits = torch.gather(sorted_logits, dim=-1, index=torch.argsort(sorted_indices, dim=-1))

        probs = torch.softmax(logits, dim=-1)
        return torch.multinomial(probs, num_samples=1, generator=generator)

    def _make_delta_hook(
        sae: SAE,
        latents_to_augment: torch.Tensor,
        latents_to_ablate: torch.Tensor,
        augment_factor: float,
        ablate_factor: float,
        augment_only_if_nonzero: bool = True,
        ablate_only_if_nonzero: bool = True,
        latents_nonnegative: bool = True,
        change_log: list | None = None,
    ):
        latents_to_augment = latents_to_augment.to(device).long()
        latents_to_ablate = latents_to_ablate.to(device).long()

        def _get_changed_latents(z_before: torch.Tensor, z_after: torch.Tensor):
            zb = z_before[:, -1, :]
            za = z_after[:, -1, :]
            changed = zb.ne(za)[0]
            idx = torch.nonzero(changed, as_tuple=False).flatten()
            if idx.numel() == 0:
                return []
            idx = idx.sort().values
            changed_latents = []
            for i in idx.tolist():
                changed_latents.append(
                    {
                        "idx": int(i),
                        "pre": float(zb[0, i].item()),
                        "post": float(za[0, i].item()),
                    }
                )
            return changed_latents

        @torch.no_grad()
        def hook(x, hook):
            z = sae.encode(x)
            z_mod = z.clone()

            if (
                (len(latents_to_augment) == 0 and len(latents_to_ablate) == 0)
                or (augment_factor == 0.0 and ablate_factor == 0.0)
            ):
                if change_log is not None:
                    change_log.append(_get_changed_latents(z, z_mod))
                return x

            max_abs = z[:, -1, :].abs().amax()
            if max_abs == 0:
                if change_log is not None:
                    change_log.append(_get_changed_latents(z, z_mod))
                return x

            scale = max_abs.to(z_mod.dtype)

            def apply_delta(
                latents_idx: torch.Tensor,
                factor: float,
                only_if_nonzero: bool = False,
                add: bool = True,
            ):
                if len(latents_idx) == 0 or factor == 0.0:
                    return

                delta = factor * scale
                z_orig_slice = z[:, -1, latents_idx]
                z_curr_slice = z_mod[:, -1, latents_idx]
                mask = z_orig_slice != 0 if only_if_nonzero else None

                if mask is not None:
                    if add:
                        z_new = torch.where(mask, z_curr_slice + delta, z_curr_slice)
                    else:
                        if latents_nonnegative:
                            z_new = torch.where(mask, torch.clamp_min(z_curr_slice - delta, 0.0), z_curr_slice)
                        else:
                            z_new = torch.where(mask, z_curr_slice - delta, z_curr_slice)
                else:
                    if add:
                        z_new = z_curr_slice + delta
                    else:
                        z_new = torch.clamp_min(z_curr_slice - delta, 0.0) if latents_nonnegative else z_curr_slice - delta

                z_mod[:, -1, latents_idx] = z_new

            apply_delta(
                latents_idx=latents_to_augment,
                factor=augment_factor,
                only_if_nonzero=augment_only_if_nonzero,
                add=True,
            )
            apply_delta(
                latents_idx=latents_to_ablate,
                factor=ablate_factor,
                only_if_nonzero=ablate_only_if_nonzero,
                add=False,
            )

            if change_log is not None:
                change_log.append(_get_changed_latents(z, z_mod))

            dx = sae.decode(z_mod) - sae.decode(z)
            return x + dx

        return hook

    hook_name = f"blocks.{output_layer}.hook_resid_post"
    toks = model.to_tokens(prompt, prepend_bos=True).to(device)
    model.eval()

    if not contrafactual_log:
        fwd_hooks = [
            (
                hook_name,
                _make_delta_hook(
                    output_sae,
                    augment_indices,
                    ablate_indices,
                    augment_factor,
                    ablate_factor,
                    change_log=log.setdefault("token_changes", []) if instrument else None,
                ),
            )
        ]
        with model.hooks(fwd_hooks):
            output = model.generate(toks, **gen_kwargs)
        eos_ids = gen_kwargs.get("eos_token_id", model.tokenizer.eos_token_id)
        if isinstance(eos_ids, int):
            eos_ids = [eos_ids]
        if output[0, -1].item() in eos_ids:
            output = output[:, :-1]
        prompt_len = get_prompt_token_len(prompt, model)
        clean_ids = output[0, prompt_len:]
        clean_response = model.tokenizer.decode(clean_ids, clean_up_tokenization_spaces=False)
        if instrument:
            return clean_response, log
        return clean_response

    generated = toks.clone()
    per_token_logs = []
    max_new_tokens = int(gen_kwargs.get("max_new_tokens", 128))
    do_sample = bool(gen_kwargs.get("do_sample", True))
    temperature = float(gen_kwargs.get("temperature", 0.7))
    eos_token_id = gen_kwargs.get("eos_token_id", model.tokenizer.eos_token_id)
    eos_ids = [eos_token_id] if isinstance(eos_token_id, int) else list(eos_token_id)
    generator = None

    for _ in range(max_new_tokens):
        step_log = []
        fwd_hooks = [
            (
                hook_name,
                _make_delta_hook(
                    output_sae,
                    augment_indices,
                    ablate_indices,
                    augment_factor,
                    ablate_factor,
                    change_log=step_log,
                ),
            )
        ]
        with model.hooks(fwd_hooks):
            logits = _get_logits(model(generated))[:, -1, :]
        next_token = _sample_next_token(
            logits=logits,
            do_sample=do_sample,
            temperature=temperature,
            top_k=gen_kwargs.get("top_k"),
            top_p=gen_kwargs.get("top_p"),
            generator=generator,
        )
        generated = torch.cat([generated, next_token.to(generated.device)], dim=1)
        per_token_logs.append(
            {
                "generated_token_id": int(next_token.item()),
                "changed_latents": step_log[-1] if step_log else [],
            }
        )
        if int(next_token.item()) in eos_ids:
            break

        if contrafactual_lookahead_tokens > 0:
            cf_generated = generated.clone()
            cf_tokens = []
            for _ in range(contrafactual_lookahead_tokens):
                with torch.no_grad():
                    cf_logits = _get_logits(model(cf_generated))[:, -1, :]
                cf_next = _sample_next_token(
                    logits=cf_logits,
                    do_sample=do_sample,
                    temperature=temperature,
                    top_k=gen_kwargs.get("top_k"),
                    top_p=gen_kwargs.get("top_p"),
                    generator=generator,
                )
                cf_generated = torch.cat([cf_generated, cf_next.to(cf_generated.device)], dim=1)
                cf_tokens.append(int(cf_next.item()))
                if int(cf_next.item()) in eos_ids:
                    break
            per_token_logs[-1]["counterfactual_token_ids"] = cf_tokens

    if generated[0, -1].item() in eos_ids:
        generated = generated[:, :-1]
    prompt_len = get_prompt_token_len(prompt, model)
    clean_ids = generated[0, prompt_len:]
    clean_response = model.tokenizer.decode(clean_ids, clean_up_tokenization_spaces=False)
    if instrument:
        log["token_changes"] = per_token_logs
        return clean_response, log
    return clean_response
