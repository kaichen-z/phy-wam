from cosmos_predict2._src.reason1.tokenizer import processor


def test_processor_uses_explicit_cache_dir(monkeypatch, tmp_path):
    calls = []

    class DummyTokenizer:
        eos_token_id = 1
        pad_token_id = 0

        def convert_tokens_to_ids(self, token):
            return 123

    class DummyProcessor:
        tokenizer = DummyTokenizer()

    def fake_from_pretrained(path):
        calls.append(path)
        return DummyProcessor()

    def fail_get_checkpoint_path(uri):
        raise AssertionError(f"unexpected checkpoint lookup for {uri}")

    monkeypatch.setattr(processor.AutoProcessor, "from_pretrained", fake_from_pretrained)
    monkeypatch.setattr(
        "cosmos_predict2._src.imaginaire.utils.checkpoint_db.get_checkpoint_path",
        fail_get_checkpoint_path,
    )

    processor.Processor("Qwen/Qwen2.5-VL-7B-Instruct", cache_dir=str(tmp_path))

    assert calls == [str(tmp_path)]
