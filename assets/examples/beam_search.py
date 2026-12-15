---
layout: null
---
{% include examples/beam_search_numpy.py %}


def step(prefix):
    with np.errstate(divide="ignore"):
        return np.log(ROWS[prefix])


{% include examples/beam_search_demo.py %}
