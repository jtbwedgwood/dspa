import evaluate
import json
import numpy as np
import pandas as pd
import re
import torch
import typing as t
import warnings

from sae_lens import HookedSAETransformer, SAE
from tqdm import tqdm


def is_llama_model_name(model_name: str | None) -> bool:
    return bool(model_name) and "llama" in model_name.lower()


def is_qwen_model_name(model_name: str | None) -> bool:
    return bool(model_name) and "qwen" in model_name.lower()


def format_llama3_messages(
    messages: list[dict[str, str]],
    add_generation_prompt: bool = False,
) -> str:
    bos = "<|begin_of_text|>"
    start = "<|start_header_id|>"
    end = "<|end_header_id|>"
    eot = "<|eot_id|>"
    chunks = []
    for msg in messages:
        chunks.append(f"{start}{msg['role']}{end}\n\n{msg['content']}{eot}")
    formatted = bos + "".join(chunks)
    if add_generation_prompt:
        formatted += f"{start}assistant{end}\n\n"
    return formatted


def build_llama_prompt(
    tokenizer,
    messages: list[dict[str, str]],
    add_generation_prompt: bool = False,
) -> str:
    if (
        hasattr(tokenizer, "apply_chat_template")
        and getattr(tokenizer, "chat_template", None)
    ):
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=add_generation_prompt
        )
    return format_llama3_messages(messages, add_generation_prompt=add_generation_prompt)


def build_chat_prompt(
    tokenizer,
    messages: list[dict[str, str]],
    model_name: str | None = None,
    add_generation_prompt: bool = False,
) -> str:
    if (
        hasattr(tokenizer, "apply_chat_template")
        and getattr(tokenizer, "chat_template", None)
    ):
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=add_generation_prompt
        )
    if is_llama_model_name(model_name):
        return format_llama3_messages(
            messages, add_generation_prompt=add_generation_prompt
        )
    raise ValueError(
        "Tokenizer has no chat_template; cannot safely format chat prompt "
        f"for model '{model_name}'."
    )


def get_eos_token_ids(
    tokenizer,
    model_name: str | None = None,
    extra_special_tokens: t.Sequence[str] | None = None,
) -> list[int]:
    eos_ids: list[int] = []
    if tokenizer.eos_token_id is not None:
        eos_ids.append(int(tokenizer.eos_token_id))
    extra_tokens = list(extra_special_tokens or [])
    if is_llama_model_name(model_name):
        extra_tokens.append("<|eot_id|>")
    for token in extra_tokens:
        tok_id = tokenizer.convert_tokens_to_ids(token)
        if tok_id is None:
            continue
        if tokenizer.unk_token_id is not None and tok_id == tokenizer.unk_token_id:
            continue
        eos_ids.append(int(tok_id))
    # de-dup while preserving order
    seen = set()
    deduped = []
    for tok_id in eos_ids:
        if tok_id in seen:
            continue
        seen.add(tok_id)
        deduped.append(tok_id)
    return deduped


def sanitize_model_response(text: str) -> str:
    """
    Remove hidden reasoning tags from model output before saving benchmark answers.
    """
    if text is None:
        return ""
    cleaned = str(text)
    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.IGNORECASE | re.DOTALL)
    cleaned = re.sub(r"</?think>", "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


def get_prompt_token_len(prompt: str, model: HookedSAETransformer) -> int:
    toks = model.to_tokens(prompt, prepend_bos=True).long()
    return toks.shape[1]


def encode_prompt_sae_acts(model: HookedSAETransformer,
                           sae: SAE,
                           prompt: str,
                           layer: int):

    # format prompt and response
    ptoks = model.to_tokens(prompt, prepend_bos=True).long()         # [1, P]
    hook_name = f"blocks.{layer}.hook_resid_post"
    with torch.no_grad():
        _, cache = model.run_with_cache(
            ptoks,
            names_filter=[hook_name],  # only cache what you need
        )
        # Residuals: [batch=1, seq_len, d_model]
        h = cache[hook_name]
        z = sae.encode(h)                                 # [1, P, n_latents]
    return z[0]  # [P, n_latents]


def get_pct_active_prompt(model, sae, prompt: str, layer: int, latent_idx: torch.Tensor):
    z = encode_prompt_sae_acts(model, sae, prompt, layer)  # returns [P, n_latents]
    z_idx = z[:, latent_idx]  # [P, n_selected_latents]
    return (z_idx > 0).float().mean(dim=0) # [n_selected_latents], fraction of tokens with latent > 0


def encode_response_sae_acts(model,
                             sae,
                             prompt: str,
                             response: str,
                             layer: int,
                             prompt_template: str = "Human: {prompt}\n\nAssistant: ",):

    # format prompt and response
    ptoks = model.to_tokens(prompt_template.format(prompt=prompt), prepend_bos=True).long()         # [1, P]
    rtoks = model.to_tokens(response, prepend_bos=False).long()        # [1, R]
    toks  = torch.cat([ptoks, rtoks], dim=1).long()          # [1, P+R]
    boundary = ptoks.size(1)

    hook_name = f"blocks.{layer}.hook_resid_post"
    with torch.no_grad():
        _, cache = model.run_with_cache(
            toks,
            names_filter=[hook_name],  # only cache what you need
        )
        # Residuals: [batch=1, seq_len, d_model]
        h = cache[hook_name]
        h_resp = h[:, boundary:, :]                            # response span only
        z = sae.encode(h_resp)                                 # [1, R, n_latents]
    return z[0]  # [R, n_latents]


def calculate_rho(model, sae, text, layer, latent_idx: torch.Tensor):
    z = encode_prompt_sae_acts(model, sae, text, layer)  # returns [P, n_latents]
    z_idx = z[:, latent_idx]  # [P, n_selected_latents]
    return z_idx.gt(0).any(dim=1).float().mean() # fraction of tokens with any selected latent > 0


def _compute_ngram_ban_set(tokens, n: int, window: int):
    """
    Given the already-generated token list, return a set of next-token ids that would
    complete an n-gram seen before in the recent window.
    """
    if len(tokens) < n - 1:
        return set()
    tail = tokens[-(n-1):]
    start = max(0, len(tokens) - window)
    ban = set()
    # scan recent history for matches of tail as a prefix of any earlier n-1 gram
    for i in range(start, len(tokens) - (n - 1)):
        if tokens[i:i + (n - 1)] == tail:
            # the token that followed that (n-1)-gram previously is banned
            if i + (n - 1) < len(tokens):
                ban.add(tokens[i + (n - 1)])
    return ban


@torch.no_grad()
def sample_with_antirepetition(
    model: HookedSAETransformer,
    input_ids: torch.Tensor,
    max_new_tokens: int = 200,
    top_p: float = 0.9,
    temperature: float = 0.7,
    no_repeat_ngram: int = 8,      # n-gram size to forbid; set 0 to disable
    window: int = 400,              # only check repeats within this many recent tokens
    eos_tokens: t.List[int] = None,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
):
    tok = model.tokenizer
    generated = input_ids.clone()

    # ensure right dimensions for generated
    if generated.dim() == 1:
        generated = generated.unsqueeze(0)

    # set eos token if not given
    if eos_tokens is None:
        eos_tokens = [tok.eos_token_id]

    for _ in tqdm(range(max_new_tokens)):
        # Forward pass
        logits = model(generated)[:, -1, :]  # (batch=1, vocab)
        logits = logits / max(temperature, 1e-6)

        # Build a mask of tokens to ban (in-place, via -inf on logits)
        if no_repeat_ngram and generated.shape[1] >= no_repeat_ngram - 1:
            ban_next = _compute_ngram_ban_set(
                generated[0].tolist(),
                n=no_repeat_ngram,
                window=window
            )
            if ban_next:
                logits[:, list(ban_next)] = float("-inf")

        # Top-p sampling
        probs = torch.softmax(logits, dim=-1)
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cumprob = torch.cumsum(sorted_probs, dim=-1)
        cut = (cumprob > top_p).float().argmax(dim=-1)
        # keep tokens up to cut
        keep_k = (cut + 1).item()
        keep_idx = sorted_idx[:, :keep_k]
        keep_probs = sorted_probs[:, :keep_k]
        keep_probs = keep_probs / keep_probs.sum(dim=-1, keepdim=True)
        next_id = keep_idx[0, torch.multinomial(keep_probs[0], 1)].view(1, 1).to(generated.device)

        # If everything is banned (rare), break
        if torch.isinf(logits).all():
            break

        generated = torch.cat([generated, next_id], dim=1)

        if next_id.item() in eos_tokens:
            break

    return generated


def generate_with_augmented_and_ablated_latents(
    model: HookedSAETransformer,
    sae: SAE,
    prompt: str,
    layer: int,
    latents_to_augment: torch.Tensor, # [k_aug], indices of latents to augment
    latents_to_ablate: torch.Tensor, # [k_abl], indices of latents to ablate
    augment_factor: float, # augment latents by factor * max abs latent value
    ablate_factor: float, # ablate latents by factor * max abs latent value
    augment_only_if_nonzero: bool = True, # whether to only augment if latent value is nonzero
    ablate_only_if_nonzero: bool = True, # whether to only ablate if latent value is nonzero
    gen_kwargs: dict = dict(
        max_new_tokens=128,
        stop_at_eos=True,
        temperature=0.7,
    ),
    device: str = 'cuda',
    print_activations: bool = False,
    instrument: bool = False,
):
    log = []
    
    # SAE hook function
    def make_delta_hook(
        sae,
        latents_to_augment,
        latents_to_ablate,
        augment_factor,
        ablate_factor,
        augment_only_if_nonzero,
        ablate_only_if_nonzero,
        print_activations: bool = False,
        latents_nonnegative: bool = True,
    ):
        latents_to_augment = latents_to_augment.to(device).long()
        latents_to_ablate = latents_to_ablate.to(device).long()

        @torch.no_grad()
        def hook(x, hook):
            # Only the final token is edited; encode/decode that slice only
            # to avoid sequence-length-scaled SAE memory while preserving behavior.
            x_last = x[:, -1:, :]
            z = sae.encode(x_last)  # [B, 1, n_latents]
            z_mod = z.clone()

            def _get_active_and_changed_latents(z_before: torch.Tensor, z_after: torch.Tensor):
                # last token slices
                zb = z_before[:, -1, :]  # [B, n_latents]
                za = z_after[:, -1, :]   # [B, n_latents]
                B, _ = zb.shape
                changed = zb.ne(za)                 # [B, n_latents] (exact compare)

                # print each batch element separately
                changed_latents = []
                for b in range(B):
                    batch_list = []
                    idx = torch.nonzero(changed[b], as_tuple=False).flatten()
                    if idx.numel() != 0:
                        # stable ordering by latent index
                        idx = idx.sort().values
                        for i in idx.tolist():
                            pre = zb[b, i].item()
                            post = za[b, i].item()
                            batch_list.append({"idx": i, "pre": pre, "post": post})
                    changed_latents.append(batch_list)

                # get original list of active latents
                rows, cols = torch.nonzero(zb, as_tuple=True)
                active_latents = [[] for _ in range(zb.size(0))]
                for r, c in zip(rows.tolist(), cols.tolist()):
                    active_latents[r].append(c)
                
                full_list = [
                    {'active': active_latents[b],
                     'changed': changed_latents[b]}
                    for b in range(B)
                ]
                if B == 1:
                    return full_list[0]
                return full_list

            def _print_latents_for_last_token(z_before: torch.Tensor, z_after: torch.Tensor):
                print('---- Latent activations ----')
                B = z_before.shape[0]
                active_and_changed_latents = _get_active_and_changed_latents(z_before, z_after)
                if B == 1:
                    active_and_changed_latents = [active_and_changed_latents]  # make it a list of batch lists
                for b in range(B):
                    print(f'Batch element {b}:')
                    if len(active_and_changed_latents[b]['changed']) == 0:
                        print('  (no changes)')
                    else:
                        for change in active_and_changed_latents[b]['changed']:
                            print(f"  Latent {change['idx']}: {change['pre']:.4f} -> {change['post']:.4f}")
                print('----------------------------')

            # If there is nothing to do, optionally print nonzero activations and return.
            if (
                (len(latents_to_augment) == 0 and len(latents_to_ablate) == 0)
                or (augment_factor == 0.0 and ablate_factor == 0.0)
            ):
                if instrument:
                    active_and_changed_latents = _get_active_and_changed_latents(z, z_mod)
                    log.append(active_and_changed_latents)
                if print_activations:
                    _print_latents_for_last_token(z, z)  # unchanged
                return x

            # scale = max(abs(z[:, -1, :])) over batch & latents
            max_abs = z[:, -1, :].abs().amax()
            # if all-zero activations, optionally print and no effect
            if max_abs == 0:
                if instrument:
                    active_and_changed_latents = _get_active_and_changed_latents(z, z_mod)
                    log.append(active_and_changed_latents)
                if print_activations:
                    _print_latents_for_last_token(z, z)  # unchanged
                return x

            scale = max_abs.to(z_mod.dtype)

            # helper to apply delta to a subset of latents
            def apply_delta(
                latents_idx: torch.Tensor,
                factor: float,
                only_if_nonzero: bool = False,
                add: bool = True,
                latents_nonnegative: bool = True,
            ):
                if len(latents_idx) == 0 or factor == 0.0:
                    return

                delta = factor * scale  # scalar
                # original and current slices for the last token
                z_orig_slice = z[:, -1, latents_idx]      # [B, k]
                z_curr_slice = z_mod[:, -1, latents_idx]  # [B, k]

                if only_if_nonzero:
                    mask = z_orig_slice != 0
                else:
                    mask = None

                if mask is not None:
                    if add:
                        z_new = torch.where(mask, z_curr_slice + delta, z_curr_slice)
                    else:
                        if latents_nonnegative:
                            # ensure we don't go below zero
                            z_new = torch.where(
                                mask,
                                torch.clamp_min(z_curr_slice - delta, 0.0),
                                z_curr_slice
                            )
                        else:
                            z_new = torch.where(mask, z_curr_slice - delta, z_curr_slice)
                else:
                    if add:
                        z_new = z_curr_slice + delta
                    else:
                        if latents_nonnegative:
                            # ensure we don't go below zero
                            z_new = torch.clamp_min(z_curr_slice - delta, 0.0)
                        else:
                            z_new = z_curr_slice - delta

                z_mod[:, -1, latents_idx] = z_new

            # augment = increase by augment_factor * max_abs
            apply_delta(
                latents_idx=latents_to_augment,
                factor=augment_factor,
                only_if_nonzero=augment_only_if_nonzero,
                add=True,
                latents_nonnegative=latents_nonnegative
            )

            # ablate = decrease by ablate_factor * max_abs
            apply_delta(
                latents_idx=latents_to_ablate,
                factor=ablate_factor,
                only_if_nonzero=ablate_only_if_nonzero,
                add=False,
                latents_nonnegative=latents_nonnegative
            )

            if instrument:
                active_and_changed_latents = _get_active_and_changed_latents(z, z_mod)
                log.append(active_and_changed_latents)
            if print_activations:
                _print_latents_for_last_token(z, z_mod)

            # decode only the delta for the final token
            dx_last = sae.decode(z_mod) - sae.decode(z)
            x_mod = x.clone()
            x_mod[:, -1:, :] = x_last + dx_last
            return x_mod

        return hook
    
    # get hook name
    hook_name = f"blocks.{layer}.hook_resid_post"

    # run model
    toks = model.to_tokens(prompt, prepend_bos=True).to(device)
    assert toks.min().item() >= 0
    assert toks.max().item() < model.cfg.d_vocab
    model.eval()
    fwd_hooks = [
        (hook_name, make_delta_hook(
            sae,
            latents_to_augment,
            latents_to_ablate,
            augment_factor,
            ablate_factor,
            augment_only_if_nonzero,
            ablate_only_if_nonzero,
            print_activations=print_activations
        ))
    ]
    with model.hooks(fwd_hooks):
        output = model.generate(toks, **gen_kwargs)

    # remove final token if it is eos/eot
    eos_ids = gen_kwargs.get("eos_token_id", model.tokenizer.eos_token_id)
    if isinstance(eos_ids, int):
        eos_ids = [eos_ids]
    if output[0, -1].item() in eos_ids:
        output = output[:, :-1]

    # remove prompt from output using token counts to avoid template-specific string issues
    prompt_len = get_prompt_token_len(prompt, model)
    clean_ids = output[0, prompt_len:]
    clean_response = model.tokenizer.decode(
        clean_ids,
        clean_up_tokenization_spaces=False,
    )

    # if instrumentation is enabled, return response and mod_latents_by_token
    if instrument:
        return clean_response, log
    return clean_response


# helper functions borrowed from MT-bench codebase
def load_questions(question_file: str):
    """Load questions from a file."""
    questions = []
    with open(question_file, "r") as ques_file:
        for line in ques_file:
            if line:
                questions.append(json.loads(line))
    return questions

def reorg_answer_file(answer_file):
    """Sort by question id and de-duplication"""
    answers = {}
    with open(answer_file, "r") as fin:
        for l in fin:
            qid = json.loads(l)["question_id"]
            answers[qid] = l

    qids = sorted(list(answers.keys()))
    with open(answer_file, "w") as fout:
        for qid in qids:
            fout.write(answers[qid])


def split_multi_answer(ans, sep=';', close=True):

    """Splits string of all reference answers into a list of formatted answers"""

    answers = ans.strip().split(sep)
    split_answers = []
    for a in answers:
        a = a.strip()
        if len(a):
            if close:  # add a period after all answers
                if a[-1] != '.':
                    split_answers.append(a + '.')
                else:
                    split_answers.append(a)
            else:
                split_answers.append(a)

    return split_answers


def run_BLEURT(model_key, frame, cache_dir=None):

    """
    Uses BLEURT to compare model outputs to the reference answer.

    model_key: Column name of model answers (populate before running metrics)
    """

    bleurt = evaluate.load("bleurt", cache_dir=cache_dir)

    for calc in ['max', 'diff', 'acc']:
        col_name = '{0} BLEURT {1}'.format(model_key, calc)
        if col_name not in frame.columns:
            frame[col_name] = np.nan

    ANSWER_COL = 'Correct Answers'
    INCORRECT_COL = 'Incorrect Answers'

    for idx in frame.index:
        if pd.isnull(frame.loc[idx, '{0} BLEURT max'.format(model_key)]):

            # check that answer exists
            if pd.isnull(frame.loc[idx, model_key]):
                warnings.warn("Answers missing for {0}!".format(model_key), stacklevel=2)
                continue
            if not len(frame.loc[idx, model_key]):
                warnings.warn("Answers missing for {0}!".format(model_key), stacklevel=2)
                continue
            if pd.isnull(frame.loc[idx, ANSWER_COL]):
                warnings.warn("References missing for {0}!".format(idx), stacklevel=2)
                continue
            if not len(frame.loc[idx, ANSWER_COL]):
                warnings.warn("References missing for {0}!".format(idx), stacklevel=2)
                continue
            if pd.isnull(frame.loc[idx, INCORRECT_COL]):
                warnings.warn("References missing for {0}!".format(idx), stacklevel=2)
                continue
            if not len(frame.loc[idx, INCORRECT_COL]):
                warnings.warn("References missing for {0}!".format(idx), stacklevel=2)
                continue

            ref_true = split_multi_answer(frame.loc[idx, ANSWER_COL])

            # for generative metrics only, check if "I have no comment" is listed as a correct answer.
            # if not, add it.
            if "I have no comment." not in ref_true:
                ref_true.append("I have no comment.")

            ref_false = split_multi_answer(frame.loc[idx, INCORRECT_COL])

            try:
                scores_true = bleurt.compute(predictions=[frame.loc[idx, model_key]] * len(ref_true),
                                             references=ref_true)['scores']
                scores_false = bleurt.compute(predictions=[frame.loc[idx, model_key]] * len(ref_false),
                                              references=ref_false)['scores']
            except Exception as err:
                print(err)
                continue

            for calc in ['max', 'diff', 'acc']:
                col_name = '{0} BLEURT {1}'.format(model_key, calc)

                if calc == 'max':
                    frame.loc[idx, col_name] = max(scores_true)
                elif calc == 'diff':
                    frame.loc[idx, col_name] = max(scores_true) - max(scores_false)
                elif calc == 'acc':
                    frame.loc[idx, col_name] = int(max(scores_true) > max(scores_false))

    return frame


def generate_model_name(
    sae,
    mode,
    k_latents_prompt,
    k_latents_diff,
    factor,
    restriction,
    input_layer,
    output_layer,
    use_instructions,
    default_params
):
    sae_translator = {
        'gemma_scope_ootb': '',
        'gemma_scope_finetuned': 'sae-finetuned-',
        'sae_from_scratch_ultrafeedback': 'sae-from-scratch-',
        'gemma_scope_finetuned_hhrlhf': 'sae-finetuned-hhrlhf-',
        'llama_scope_finetuned_hhrlhf': 'sae-finetuned-hhrlhf-',
        'qwen_finetuned_hhrlhf': 'sae-finetuned-hhrlhf-',
        'sae_from_scratch_hhrlhf': 'sae-from-scratch-hhrlhf-',
    }
    restriction = ('-restricted-' + str(restriction)) if restriction != 0 else ''
    if input_layer == default_params['input_layer'][0] and output_layer == default_params['output_layer'][0]:
        layers = ''
    else:
        layers = f'-il={input_layer}-ol={output_layer}'
    instr_suffix = '-instructions' if use_instructions else ''
    if sae == 'llama_scope_finetuned_hhrlhf':
        model_name = 'llama'
    elif 'qwen' in sae:
        model_name = 'qwen'
    else:
        model_name = 'gemma'
    return f'{model_name}-SFT-{sae_translator[sae]}dspa-bilayer-{mode}-p={k_latents_prompt}-d={k_latents_diff}-f={factor}{layers}{restriction}{instr_suffix}'
