# Third-Party Licenses & Attribution

All original code, scripts, tokenizers, and documentation in this repository are released under the **MIT License** (see `LICENSE`).

The open-weight model checkpoints hosted at [`generallyjustmina/fongbe-tonal-asr`](https://huggingface.co/generallyjustmina/fongbe-tonal-asr) are fine-tuned derivatives of the following commercially-licensed open pretrained models. Users must comply with each respective upstream license when redistributing or using a specific checkpoint:

| Release Checkpoint | Upstream Pretrained Backbone | Upstream License | Commercial Use |
| --- | --- | --- | --- |
| `mega_m1_v4_w2vbert` (ONNX & PyTorch) | [`facebook/w2v-bert-2.0`](https://huggingface.co/facebook/w2v-bert-2.0) | MIT | Allowed |
| `qwen3_w5_slerp` (ONNX & PyTorch) | [`Qwen/Qwen3-ASR-0.6B`](https://huggingface.co/Qwen/Qwen3-ASR-0.6B) | Apache-2.0 | Allowed |
| `fcfr_17l_w5` (ONNX & PyTorch) | [`nvidia/stt_fr_fastconformer_hybrid_large_pc`](https://huggingface.co/nvidia/stt_fr_fastconformer_hybrid_large_pc) | CC-BY-4.0 | Allowed (with attribution) |
| `whetten_fon_101m_w5` (ONNX & PyTorch) | [`whettenr/asr-fon-with-diacritics`](https://huggingface.co/whettenr/asr-fon-with-diacritics) | Apache-2.0 | Allowed |
| `whisper_large_v3_turbo_fongbe_p02c` (BF16 PyTorch) | [`openai/whisper-large-v3-turbo`](https://huggingface.co/openai/whisper-large-v3-turbo) | MIT | Allowed |
| Auxiliary LMs / BiTone / Joint CRF / T09v2 AED | Trained from scratch | MIT | Allowed |

## Dataset Notice

No competition audio files, transcripts, or CSV tables from the Zindi *Frugal Tonal ASR Challenge for Fongbe* (or the J'aime Ma Langue corpus) are included in this repository or in the Hugging Face model repository. Please obtain training/evaluation datasets directly from their original authorized sources.
