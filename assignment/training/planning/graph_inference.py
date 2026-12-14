"""Capture repeated neural forwards for both agents, checking against eager output."""

import torch


def storage(tensor):
    # Copy the distinct entries of broadcast inputs to reproduce the eager strides.
    key = tuple(
        slice(0, 1) if n > 1 and s == 0 else slice(None) for n, s in zip(tensor.shape, tensor.stride())
    )
    slab = tensor[key].clone(memory_format=torch.preserve_format)
    return slab.expand_as(tensor), slab, key


def graph_calls(module, name, allow):
    original = getattr(module, name)
    cache = {}

    def run(*args, **kwargs):
        if not allow(*args, **kwargs):
            return original(*args, **kwargs)
        values = (*args, *kwargs.values())
        key = tuple((tuple(v.shape), v.stride(), v.dtype) if torch.is_tensor(v) else v for v in values)
        if key not in cache:
            static = [storage(v) if torch.is_tensor(v) else (v, None, None) for v in values]
            params = [v[0] for v in static]

            def forward():
                return original(*params[: len(args)], **dict(zip(kwargs.keys(), params[len(args) :])))

            with torch.autocast(
                "cuda",
                enabled=torch.is_autocast_enabled(),
                dtype=torch.get_autocast_dtype("cuda"),
                cache_enabled=False,
            ):
                expected = forward()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    output = forward()
                graph.replay()
                torch.testing.assert_close(output, expected, rtol=0, atol=0)
            cache[key] = graph, output, static
        graph, result, static = cache[key]
        for val, (_, slab, idx) in zip(values, static):
            if slab is not None:
                slab.copy_(val[idx])
        graph.replay()
        return result.clone()

    setattr(module, name, run)


def accelerate(agent):
    if getattr(agent, "graph_mode", False):
        return
    graph_calls(agent.policy, "forward", lambda z, x, t, **kw: len(x) in (8, 16) and x.shape[1] == 16)
    graph_calls(agent.encoder, "rollout", lambda z, a, h: len(z) == 16 and h == 16 and z.shape[1] == 3)
    agent.graph_mode = True
