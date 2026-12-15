---
layout: null
---
{% include examples/beam_search_torch.py %}


def step(prefix):
    return torch.tensor(ROWS[prefix], dtype=torch.float64).log()


{% include examples/beam_search_demo.py %}
