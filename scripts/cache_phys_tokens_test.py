from types import SimpleNamespace

import torch

from scripts.cache_phys_tokens import extract_generated_final_layer_hidden_states


class FakeInputs(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


class FakeModel:
    def __init__(self):
        self.forward_inputs = None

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


def test_extract_generated_final_layer_hidden_states_uses_full_sequence_forward():
    model = FakeModel()
    inputs = FakeInputs(
        input_ids=torch.tensor([[10, 11, 12]]),
        attention_mask=torch.tensor([[1, 1, 1]]),
        pixel_values=torch.tensor([3.0]),
        image_grid_thw=torch.tensor([[1, 1, 1]]),
    )
    sequences = torch.tensor([[10, 11, 12, 20, 21]])

    states = extract_generated_final_layer_hidden_states(model, inputs, sequences, input_len=3)

    assert torch.equal(model.forward_inputs["input_ids"], sequences)
    assert torch.equal(model.forward_inputs["pixel_values"], inputs.pixel_values)
    assert torch.equal(model.forward_inputs["image_grid_thw"], inputs.image_grid_thw)
    assert states.dtype == torch.bfloat16


def test_extract_generated_final_layer_hidden_states_slices_generated_positions_only():
    model = FakeModel()
    inputs = FakeInputs(
        input_ids=torch.tensor([[10, 11, 12]]),
        attention_mask=torch.tensor([[1, 1, 1]]),
    )
    sequences = torch.tensor([[10, 11, 12, 20, 21]])

    states = extract_generated_final_layer_hidden_states(model, inputs, sequences, input_len=3)

    expected_positions = torch.tensor([[3, 3], [4, 4]], dtype=torch.bfloat16)
    off_by_one_positions = torch.tensor([[2, 2], [3, 3]], dtype=torch.bfloat16)
    assert torch.equal(states, expected_positions)
    assert not torch.equal(states, off_by_one_positions)


def test_extract_generated_final_layer_hidden_states_extends_attention_mask_to_full_sequence():
    model = FakeModel()
    inputs = FakeInputs(
        input_ids=torch.tensor([[10, 11, 12]]),
        attention_mask=torch.tensor([[1, 1, 1]], dtype=torch.long),
    )
    sequences = torch.tensor([[10, 11, 12, 20, 21]])

    extract_generated_final_layer_hidden_states(model, inputs, sequences, input_len=3)

    assert torch.equal(model.forward_inputs["attention_mask"], torch.tensor([[1, 1, 1, 1, 1]]))
