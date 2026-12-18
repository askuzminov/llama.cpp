from __future__ import annotations

# The fork's qwen4exp converter: the upstream class (conversion/qwen4exp.py), which exports the MTP draft head itself
# since c061df198 and writes the same metadata, plus fallbacks for MTP names its filter does not catch (a `model.mtp.`
# prefix). conversion/__init__.py imports this module after the upstream one, so the registration below replaces the
# upstream text model. scripts/fork/copies.txt tracks the upstream file it follows.

from .base import ModelBase
from .qwen4exp import Qwen4ExpTextModel


# the names of upstream 74e7f4465: a qwen4 checkpoint of any of them converts through this class
@ModelBase.register("Qwen4ExpForConditionalGeneration", "Qwen4ExpForCausalLM",
                    "Qwen4MoeForConditionalGeneration", "Qwen4MoeForCausalLM",
                    "Qwen4ForConditionalGeneration", "Qwen4ForCausalLM")
class Qwen4ExpTextModelFork(Qwen4ExpTextModel):
    """The checkpoint also carries a NextN/MTP draft head under `mtp.*`, exported as a
    trailing block; pass --no-nextn to leave it out.
    """

    supports_mtp_export = True
    no_mtp = False

    # The MTP head is one trunk-shaped block (full attention + MoE, wrapped in
    # hyper-connections) plus a combiner, so once _QwenMtpMixin renames
    # `mtp.layers.0.*` to the trailing block index its tensors ride the existing
    # qwen4exp mappings unchanged. The combiner is the one head-level piece left:
    # c061df198 fuses fc_embedding and fc_hidden into eh_proj itself.

    _MTP_MIXER_PREFIX = "mtp.hyper_connection_mixer."

    @classmethod
    def filter_tensors(cls, item):
        # the head carries its own copy of the trunk's hc_head_* output mixer,
        # which qwen4exp has in place of a final norm; it is unindexed in the
        # checkpoint and per-block in the GGUF
        name, gen = item
        if name.startswith("model." + cls._MTP_MIXER_PREFIX):
            name = name.replace("model.", "", 1)
        if name.startswith(cls._MTP_MIXER_PREFIX):
            if cls.no_mtp:
                return None
            assert cls._original_block_count is not None
            return f"model.layers.{cls._original_block_count}.{name[len('mtp.'):]}", gen
        return super().filter_tensors((name, gen))
