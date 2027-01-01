"""Local DeepECG-Bench generator for the locked E4 cycle 3 model."""

import os
import sys
from contextlib import redirect_stdout
from typing import ClassVar

from deepecg_bench.inputs import Needs
from deepecg_bench.models import Answer

WEIGHTS = (
    "/media/data1/models/ECG_Tokenizer/hillclimb/ECG_Tokenizer_LLM_Finetuning/"
    "ECG_tokenizer_MedGemma/fepo1gfw_20261226-201755/checkpoint_epoch_1.pt"
)
DIGEST = "c72bc8f375d9fc934204c6626a5712d638adf6c738d19841a4ccc539d65701b3"


class LockedE4:
    name = "locked_e4"
    needs = Needs(signal=True)
    batch_size = 1
    card: ClassVar[dict[str, str]] = {
        "weights": "DeepECG-Tok fepo1gfw epoch 1 sha256 " + DIGEST,
        "input": "12 standard leads, 250 Hz, 2500 samples, mV",
        "prompt": "scripts.evaluate_endpoint_pyes_calibrated.build_prompt_text on the supplied question",
        "decoding": "E1 A1 greedy, no repetition penalty or n-gram ban, 256 tokens for JSON and 96 otherwise",
        "post_processing": "none",
        "training": "MHI and MIMIC. MHI validation for selection, no benchmark tuning.",
        "data_handling": "local",
    }

    def __init__(self, device="cuda"):
        if device != "cpu" and (
            device != "cuda" or os.getenv("CUDA_VISIBLE_DEVICES") not in {"1", "2", "3"}
        ):
            raise ValueError(
                "Use one permitted GPU via run_when_gpu_free.sh or CPU for synthetic testing"
            )
        with redirect_stdout(sys.stderr):
            import torch

            from scripts.hillclimb import e1_decoding_readout as e1

            if e1.sha256(WEIGHTS) != DIGEST:
                raise ValueError("Locked checkpoint mismatch")
            self.device = torch.device(device)
            self.model, self.tokenizer, self.config = e1.load_model(
                WEIGHTS, self.device
            )
            self.e1 = e1

    def answer(self, batch):
        import torch

        answers = []
        for question, record in batch:
            if (
                record.fs != 250
                or record.signal is None
                or record.signal.shape != (12, 2500)
            ):
                raise ValueError("Expected a 12-lead 250 Hz signal of 10 seconds")
            signal = torch.as_tensor(
                record.signal, dtype=torch.float32, device=self.device
            ).unsqueeze(0)
            cap = (
                self.e1.JSON_NEW_TOKENS
                if "json" in question.prompt.lower()
                else self.e1.NEW_TOKENS
            )
            with redirect_stdout(sys.stderr):
                text, _ = self.e1.generate(
                    self.model,
                    self.tokenizer,
                    signal,
                    question.prompt,
                    self.device,
                    self.config,
                    self.e1.ARM_OVERRIDES["A1"],
                    cap,
                )
            answers.append(Answer(text=text, raw=text))
        return answers
