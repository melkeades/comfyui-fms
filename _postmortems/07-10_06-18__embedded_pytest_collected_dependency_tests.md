# Embedded pytest collected dependency tests

## Problem

`pytest` was absent from the embedded Python, and a repo-local install under
`_deps` made a default discovery run collect third-party `colorama` tests. The
hyphenated custom-node directory also caused pytest to import the root
`__init__.py` without package context.

## Solution

Keep pytest isolated under `_deps`, limit collection to this repo's `tests`
directory, and allow the Comfy entrypoint to fall back to direct imports:

```python
try:
    from .nodes import NODE_CLASS_MAPPINGS
except ImportError:
    from nodes import NODE_CLASS_MAPPINGS
```

Run with an explicit repo-local dependency path and target:

```text
python -c "... pytest.main(['-q', 'tests'])"
```
