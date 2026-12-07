import json

import numpy as np
from outlines_core import Index, Vocabulary
from outlines_core.json_schema import build_regex_from_schema

from outlines.backends.outlines_core import OutlinesCoreLogitsProcessor
from outlines.generator import SteerableGenerator


SCHEMA = json.dumps(
    {
        "type": "object",
        "properties": {
            "id": {"type": "integer"},
            "name": {"type": "string"},
        },
        "required": ["id", "name"],
        "additionalProperties": False,
    }
)

# `"` comes first so that, when the model is allowed to keep writing a string,
# it closes the string instead of looping on another allowed character.
TOKENS = ["\"", "{", "}", ",", ":", "i", "d", "n", "a", "m", "e", "0", "1"]
TOKEN_IDS = {token: token_id + 1 for token_id, token in enumerate(TOKENS)}
ID_TO_TOKEN = {token_id: token for token, token_id in TOKEN_IDS.items()}
VOCABULARY_SIZE = len(TOKENS) + 1


def json_processor():
    vocabulary = Vocabulary(
        0, {token: [token_id] for token, token_id in TOKEN_IDS.items()}
    )
    index = Index(build_regex_from_schema(SCHEMA, ""), vocabulary)
    return OutlinesCoreLogitsProcessor(index, "numpy")


class StreamingModel:
    """Deterministically drive a logits processor one token at a time."""

    def __init__(self):
        self.stream_processors = []
        self.call_processors = []

    def generate(self, model_input, output_type=None, **kwargs):
        self.call_processors.append(output_type)
        return ""

    def generate_stream(self, model_input, output_type=None, **kwargs):
        self.stream_processors.append(output_type)

        def stream():
            input_ids = np.zeros((1, 0), dtype=np.int32)
            for _ in range(100):
                logits = np.zeros((1, VOCABULARY_SIZE), dtype=np.float32)
                biased_logits = output_type(input_ids, logits)
                token_id = int(np.argmax(biased_logits[0]))
                if token_id == 0:
                    return
                input_ids = np.concatenate(
                    [input_ids, np.array([[token_id]], dtype=np.int32)],
                    axis=1,
                )
                yield ID_TO_TOKEN[token_id]

        return stream()


def collect_interleaved(first_stream, second_stream):
    first_output = ""
    second_output = ""
    first_finished = False
    second_finished = False

    while not (first_finished and second_finished):
        if not first_finished:
            try:
                first_output += next(first_stream)
            except StopIteration:
                first_finished = True

        if not second_finished:
            try:
                second_output += next(second_stream)
            except StopIteration:
                second_finished = True

    return json.loads(first_output), json.loads(second_output)


def test_interleaved_streams_keep_independent_processor_state():
    model = StreamingModel()
    generator = SteerableGenerator.from_processor(model, json_processor())

    first_stream = generator.stream("first")
    second_stream = generator.stream("second")

    assert len(model.stream_processors) == 2
    assert model.stream_processors[0] is not model.stream_processors[1]

    first_result, second_result = collect_interleaved(
        first_stream, second_stream
    )

    assert first_result == {"id": 0, "name": ""}
    assert second_result == {"id": 0, "name": ""}


def test_serial_calls_still_reuse_the_generator_processor():
    model = StreamingModel()
    generator = SteerableGenerator.from_processor(model, json_processor())

    generator("first")
    generator("second")

    assert model.call_processors[0] is model.call_processors[1]
