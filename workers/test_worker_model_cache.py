"""Cache regression tests using lightweight stand-ins for ML runtimes."""
import importlib
import sys
import tempfile
import types
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch


class Talker:
    def __init__(self, adapters=()):
        self.peft_config = {name: object() for name in adapters}
        self.selected = []
        self.loads = []

    def set_adapter(self, name):
        self.selected.append(name)

    def load_adapter(self, path, adapter_name, is_trainable):
        self.loads.append((path, adapter_name, is_trainable))
        self.peft_config[adapter_name] = object()

    def unload(self):
        return Talker()


class QwenModel:
    loads = 0

    def __init__(self):
        self.model = types.SimpleNamespace(talker=Talker())
        self.prompt_calls = 0

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        cls.loads += 1
        return cls()

    def generate_multimodal(self, **kwargs):
        return ([], "generated")

    def create_voice_clone_prompt(self, **kwargs):
        self.prompt_calls += 1
        return {"prompt": kwargs}


class PeftModel:
    @classmethod
    def from_pretrained(cls, base, path, adapter_name, is_trainable):
        return Talker([adapter_name])


class Tokenizer:
    loads = 0

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        cls.loads += 1
        return cls()

    def __call__(self, texts, **kwargs):
        return {}

    def batch_decode(self, generated, skip_special_tokens=True):
        return ["translated"]


class TranslationModel:
    loads = 0

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        cls.loads += 1
        return cls()

    def eval(self):
        return self

    def to(self, device):
        return self

    def generate(self, **kwargs):
        return [[1]]


def load_workers():
    models = types.ModuleType("_meais_models")
    models.force_cpu = lambda: False
    models.has_cuda = lambda: False
    models.has_torch = lambda: True
    models.has_package = lambda name: True
    models.models_dir = lambda: Path(".")
    models.read_audio_samples = lambda *args: None
    models.request_model_id = lambda data, parameters, *names, default=None: (
        data.get(names[0]) or default
    )
    models.resolve_model_dir = lambda model: Path(model)
    models.resolve_model_files = lambda *args, **kwargs: [Path("weights")]
    models.resample_samples = lambda samples, *args: samples
    models.runtime_info = lambda *args: {}
    models.valid_model_id = lambda model: True
    models.write_wav_samples = lambda *args: None
    models.canonical_model_id = lambda model: model
    models.has_onnxruntime = lambda: False
    models.ort_providers = lambda: []

    wire = types.ModuleType("_meais_wire")
    for name in ("Cancelled", "DomainError", "InvalidRequest", "ModelMissing"):
        setattr(wire, name, type(name, (Exception,), {}))
    wire.check_cancelled = lambda: None
    wire.emit_log = lambda *args, **kwargs: None
    wire.emit_progress = lambda *args, **kwargs: None
    wire.run_worker_main = lambda *args, **kwargs: None

    torch = types.ModuleType("torch")
    torch.float32 = "float32"
    torch.bfloat16 = "bfloat16"
    torch.inference_mode = nullcontext
    qwen = types.ModuleType("qwen_tts")
    qwen.Qwen3TTSModel = QwenModel
    peft = types.ModuleType("peft")
    peft.PeftModel = PeftModel
    transformers = types.ModuleType("transformers")
    transformers.AutoTokenizer = Tokenizer
    transformers.AutoModelForSeq2SeqLM = TranslationModel

    sys.path.insert(0, str(Path(__file__).parent))
    try:
        dependencies = {
            "_meais_models": models,
            "_meais_wire": wire,
            "torch": torch,
            "qwen_tts": qwen,
            "peft": peft,
            "transformers": transformers,
        }
        with patch.dict(sys.modules, dependencies):
            names = ("books_worker", "dubbing_worker")
            before = {name: sys.modules.pop(name, None) for name in names}
            try:
                books = importlib.import_module("books_worker")
                dubbing = importlib.import_module("dubbing_worker")
                yield books, dubbing
            finally:
                for name, original in before.items():
                    if original is None:
                        sys.modules.pop(name, None)
                    else:
                        sys.modules[name] = original
    finally:
        sys.path.pop(0)


class WorkerModelCacheTests(unittest.TestCase):
    def test_tts_adapters_and_clone_prompts_are_reused(self):
        for books, _ in load_workers():
            QwenModel.loads = 0
            model = books._load_tts("base")
            self.assertIs(model, books._load_tts("base"))
            self.assertEqual(QwenModel.loads, 1)
            books._apply_voice_adapter(model, {"voice_model_id": "voice-a"})
            self.assertEqual(QwenModel.loads, 1)
            talker = model.model.talker
            books._apply_voice_adapter(model, {"voice_model_id": "voice-b"})
            books._apply_voice_adapter(model, {"voice_model_id": "voice-a"})
            self.assertEqual(talker.selected, ["voice-b", "voice-a"])
            self.assertEqual(len(talker.loads), 1)
            with tempfile.TemporaryDirectory() as directory:
                reference = Path(directory) / "reference.wav"
                reference.write_bytes(b"reference")
                books._cached_voice_clone_prompt(model, reference, "", request_id="one")
                books._cached_voice_clone_prompt(model, reference, "", request_id="two")
                books._cached_voice_clone_prompt(model, reference, "transcript", request_id="three")
            self.assertEqual(model.prompt_calls, 2)

            books._apply_voice_adapter(model, {})
            self.assertIsNone(books._apply_voice_adapter(model, {}))

    def test_dubbing_translation_and_qwen_prompts_are_cached(self):
        for books, dubbing in load_workers():
            Tokenizer.loads = 0
            TranslationModel.loads = 0
            request = {"texts": ["hello"], "source_language": "en", "target_language": "ru"}
            dubbing.translate("request", request)
            dubbing.translate("request", request)
            self.assertEqual(Tokenizer.loads, 1)
            self.assertEqual(TranslationModel.loads, 1)
            with tempfile.TemporaryDirectory() as directory:
                reference = Path(directory) / "reference.wav"
                reference.write_bytes(b"reference")
                model = books._load_tts("dubbing-base")
                dubbing._qwen_clone_prompt(model, reference, "", None, "request")
                dubbing._qwen_clone_prompt(model, reference, "", None, "request")
            self.assertEqual(model.prompt_calls, 1)


if __name__ == "__main__":
    unittest.main()
