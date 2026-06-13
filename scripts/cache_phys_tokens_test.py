import sys
from types import SimpleNamespace

import torch

from scripts.cache_phys_tokens import extract_generated_all_layer_hidden_states, generate_cache


class FakeInputs(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def to(self, device):  # noqa: ARG002
        return self


class FakeModel:
    device = torch.device("cpu")

    def __init__(self):
        self.forward_inputs = None

    def generate(self, **kwargs):  # noqa: ARG002
        return SimpleNamespace(sequences=torch.tensor([[10, 11, 12, 20, 21]]))

    def __call__(self, **kwargs):
        self.forward_inputs = kwargs
        input_ids = kwargs["input_ids"]
        batch_size, sequence_len = input_ids.shape
        hidden_dim = 2
        final_layer = torch.stack(
            [
                torch.full((sequence_len, hidden_dim), batch_idx * 100, dtype=torch.bfloat16)
                + torch.arange(sequence_len, dtype=torch.bfloat16).unsqueeze(1)
                for batch_idx in range(batch_size)
            ],
            dim=0,
        )
        return SimpleNamespace(hidden_states=(torch.zeros_like(final_layer), final_layer))


class FakeProcessor:
    def apply_chat_template(self, messages, tokenize: bool, add_generation_prompt: bool):  # noqa: ARG002
        return "prompt"

    def __call__(self, **kwargs):  # noqa: ARG002
        return FakeInputs(
            input_ids=torch.tensor([[10, 11, 12]]),
            attention_mask=torch.tensor([[1, 1, 1]]),
        )

    def batch_decode(self, token_ids, skip_special_tokens: bool, clean_up_tokenization_spaces: bool):  # noqa: ARG002
        return ["Name: object"]


def test_extract_generated_all_layer_hidden_states_uses_full_sequence_forward():
    model = FakeModel()
    inputs = FakeInputs(
        input_ids=torch.tensor([[10, 11, 12]]),
        attention_mask=torch.tensor([[1, 1, 1]]),
        pixel_values=torch.tensor([3.0]),
        image_grid_thw=torch.tensor([[1, 1, 1]]),
    )
    sequences = torch.tensor([[10, 11, 12, 20, 21]])

    states = extract_generated_all_layer_hidden_states(model, inputs, sequences, input_len=3)

    assert torch.equal(model.forward_inputs["input_ids"], sequences)
    assert torch.equal(model.forward_inputs["pixel_values"], inputs.pixel_values)
    assert torch.equal(model.forward_inputs["image_grid_thw"], inputs.image_grid_thw)
    assert states.dtype == torch.bfloat16


def test_extract_generated_all_layer_hidden_states_slices_generated_positions_only():
    model = FakeModel()
    inputs = FakeInputs(
        input_ids=torch.tensor([[10, 11, 12]]),
        attention_mask=torch.tensor([[1, 1, 1]]),
    )
    sequences = torch.tensor([[10, 11, 12, 20, 21]])

    states = extract_generated_all_layer_hidden_states(model, inputs, sequences, input_len=3)

    expected_positions = torch.tensor([[[3, 3], [4, 4]]], dtype=torch.bfloat16)
    off_by_one_positions = torch.tensor([[[2, 2], [3, 3]]], dtype=torch.bfloat16)
    assert torch.equal(states, expected_positions)
    assert not torch.equal(states, off_by_one_positions)


def test_extract_generated_all_layer_hidden_states_extends_attention_mask_to_full_sequence():
    model = FakeModel()
    inputs = FakeInputs(
        input_ids=torch.tensor([[10, 11, 12]]),
        attention_mask=torch.tensor([[1, 1, 1]], dtype=torch.long),
    )
    sequences = torch.tensor([[10, 11, 12, 20, 21]])

    extract_generated_all_layer_hidden_states(model, inputs, sequences, input_len=3)

    assert torch.equal(model.forward_inputs["attention_mask"], torch.tensor([[1, 1, 1, 1, 1]]))


class FakeAllLayerModel:
    """Returns ``num_decoder_layers + 1`` hidden-state tensors (embedding + decoder layers).

    Each tensor is filled so that the value uniquely encodes ``(layer_index, position)``,
    where ``layer_index == 0`` is the embedding layer. This lets tests verify both the
    stacking order and that the embedding layer is excluded.
    """

    def __init__(self, num_decoder_layers: int = 28, hidden_dim: int = 3584):
        self.num_decoder_layers = num_decoder_layers
        self.hidden_dim = hidden_dim
        self.forward_inputs = None

    def __call__(self, **kwargs):
        self.forward_inputs = kwargs
        input_ids = kwargs["input_ids"]
        _batch_size, sequence_len = input_ids.shape
        positions = torch.arange(sequence_len, dtype=torch.bfloat16).unsqueeze(1)
        hidden_states = tuple(
            (
                torch.full((1, sequence_len, self.hidden_dim), layer_index * 1000.0, dtype=torch.bfloat16)
                + positions
            )
            for layer_index in range(self.num_decoder_layers + 1)
        )
        return SimpleNamespace(hidden_states=hidden_states)


def test_forward_returns_one_embedding_plus_one_per_decoder_layer():
    model = FakeAllLayerModel(num_decoder_layers=28, hidden_dim=3584)
    sequences = torch.tensor([[10, 11, 12, 20, 21]])

    outputs = model(input_ids=sequences, attention_mask=torch.ones_like(sequences))

    # 1 embedding layer + 28 decoder layers == 29 hidden-state tensors.
    assert len(outputs.hidden_states) == 29


def test_extract_all_layer_hidden_states_shape_excludes_embedding():
    model = FakeAllLayerModel(num_decoder_layers=28, hidden_dim=3584)
    inputs = FakeInputs(
        input_ids=torch.tensor([[10, 11, 12]]),
        attention_mask=torch.tensor([[1, 1, 1]]),
    )
    sequences = torch.tensor([[10, 11, 12, 20, 21]])
    input_len = 3
    t_gen = sequences.shape[1] - input_len  # 2

    all_layers = extract_generated_all_layer_hidden_states(model, inputs, sequences, input_len)

    # Leading dim is the 28 decoder layers (embedding layer dropped), not 29.
    assert all_layers.shape == (28, t_gen, 3584)
    # The embedding layer (layer_index == 0) is filled with values < 1000 (0*1000 + position);
    # every retained layer starts at layer_index >= 1, so its minimum value is >= 1000.
    assert all_layers.min().item() >= 1000.0


def test_extract_all_layer_last_layer_matches_raw_final_decoder_layer():
    model = FakeAllLayerModel(num_decoder_layers=28, hidden_dim=3584)
    inputs = FakeInputs(
        input_ids=torch.tensor([[10, 11, 12]]),
        attention_mask=torch.tensor([[1, 1, 1]]),
    )
    sequences = torch.tensor([[10, 11, 12, 20, 21]])
    input_len = 3

    all_layers = extract_generated_all_layer_hidden_states(model, inputs, sequences, input_len)
    raw_outputs = model(input_ids=sequences, attention_mask=torch.ones_like(sequences))

    assert torch.equal(all_layers[-1], raw_outputs.hidden_states[-1][0, input_len:, :])


def test_generate_cache_returns_all_layer_states_without_legacy_decoder_states(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "qwen_vl_utils",
        SimpleNamespace(process_vision_info=lambda messages: (["image"], None)),
    )
    model = FakeModel()
    processor = FakeProcessor()

    cache_values = generate_cache(model, processor, image=object(), prompt="describe physics")

    decoder_states_all_layers, generated_token_ids, generated_text = cache_values
    assert len(cache_values) == 3
    assert decoder_states_all_layers.shape == (1, 2, 2)
    assert torch.equal(generated_token_ids, torch.tensor([20, 21]))
    assert generated_text == "Name: object"
