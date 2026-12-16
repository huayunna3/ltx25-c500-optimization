"""LTX-2.5 文本序列按实际 token 数分桶（128 的倍数）。

开关文件 /data/ltx25/ltxops/ENABLE_SEQLEN_BUCKET 存在时生效；删除即恢复固定 1024。
强制测试分桶：/data/ltx25/ltxops/SEQ_FIXED 内容为 128/256/512/1024 时，直接使用该固定长度（用于 A/B 测试）。
不修改 site-packages，按 _prepare_prompt_context 包装；日志写 /data/ltx25/logs/seqlen.log。
"""
import os

_DIR = os.path.dirname(os.path.abspath(__file__))
FLAG = os.path.join(_DIR, "ENABLE_SEQLEN_BUCKET")
FIXED_FILE = os.path.join(_DIR, "SEQ_FIXED")
LOG = os.path.join(_DIR, "..", "logs", "seqlen.log")
_applied = False


def _log(msg):
    try:
        with open(LOG, "a") as f:
            f.write(msg + "\n")
    except Exception:
        pass


def _apply():
    global _applied
    if _applied:
        return
    import vllm_omni.diffusion.models.ltx2.ltx2_conditioning as cond

    cls = getattr(cond, "LTXTextConditioningMixin", None)
    if cls is None:
        _log("SEQLEN_FAIL no LTXTextConditioningMixin")
        return
    orig = getattr(cls, "_prepare_prompt_context", None)
    if orig is None or getattr(orig, "_seqlen_patched", False):
        _applied = True
        return

    def _count_tokens(tokenizer, text, bos_id, cap):
        enc = tokenizer(
            text.strip(),
            padding=False,
            truncation=True,
            max_length=cap,
            return_tensors=None,
        )
        ids = enc.input_ids
        if not ids or ids[0] != bos_id:
            ids = [bos_id, *ids][:cap]
        return len(ids)

    def _choose_bucket(self, prompt, negative_prompt, prompt_embeds, negative_prompt_embeds, orig_max):
        if not os.path.exists(FLAG):
            return orig_max
        if prompt_embeds is not None or orig_max is None or orig_max <= 0:
            return orig_max
        try:
            if os.path.exists(FIXED_FILE):
                fixed = int(open(FIXED_FILE).read().strip())
                if fixed > 0:
                    return int(min(fixed, int(orig_max)))
        except Exception:
            pass
        tok = getattr(self, "tokenizer", None)
        if tok is None:
            return orig_max
        bos = getattr(tok, "bos_token_id", None)
        if bos is None:
            return orig_max
        texts = []
        if isinstance(prompt, str):
            texts.append(prompt)
        elif isinstance(prompt, (list, tuple)):
            texts.extend(t for t in prompt if isinstance(t, str))
        if getattr(self, "do_classifier_free_guidance", False) and negative_prompt_embeds is None:
            if isinstance(negative_prompt, str):
                texts.append(negative_prompt)
            elif isinstance(negative_prompt, (list, tuple)):
                texts.extend(t for t in negative_prompt if isinstance(t, str))
        if not texts:
            return orig_max
        try:
            n = max(_count_tokens(tok, t, bos, int(orig_max)) for t in texts)
        except Exception:
            return orig_max
        b = ((n + 127) // 128) * 128
        b = max(128, min(b, int(orig_max)))
        return int(b)

    def patched(self, *args, **kwargs):
        try:
            if os.path.exists(FLAG):
                orig_max = kwargs.get("max_sequence_length")
                if orig_max is None and len(args) >= 8:
                    orig_max = args[7]
                new_max = _choose_bucket(
                    self,
                    kwargs.get("prompt"),
                    kwargs.get("negative_prompt"),
                    kwargs.get("prompt_embeds"),
                    kwargs.get("negative_prompt_embeds"),
                    orig_max,
                )
                if new_max != orig_max:
                    kwargs["max_sequence_length"] = new_max
                elif orig_max is not None:
                    # 确保 keyword 存在（原调用一般是 keyword）
                    kwargs["max_sequence_length"] = orig_max
                try:
                    tok = getattr(self, "tokenizer", None)
                    n_txt = 0
                    if tok is not None and kwargs.get("prompt_embeds") is None:
                        bos = getattr(tok, "bos_token_id", None)
                        texts = []
                        p = kwargs.get("prompt")
                        if isinstance(p, str):
                            texts.append(p)
                        elif isinstance(p, (list, tuple)):
                            texts.extend(t for t in p if isinstance(t, str))
                        if texts and bos is not None:
                            n_txt = max(_count_tokens(tok, t, bos, int(orig_max or 1024)) for t in texts)
                    _log(
                        f"CHOOSE\tpid={os.getpid()}\torig={orig_max}\tnew={new_max}\ttokens={n_txt}"
                    )
                except Exception:
                    pass
        except Exception as ex:
            _log("WRAP_FAIL " + repr(ex))
        return orig(self, *args, **kwargs)

    patched._seqlen_patched = True
    cls._prepare_prompt_context = patched
    _applied = True
    _log(f"APPLIED\tpid={os.getpid()}\tflag={os.path.exists(FLAG)}")


if __name__ == "__main__":
    _log("standalone import ok")
