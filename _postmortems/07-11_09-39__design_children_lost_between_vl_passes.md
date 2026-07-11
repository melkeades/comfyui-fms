# Design children lost between VL passes

## Problem

The design first pass could box an entire page or panel and mention nested
visuals in its prose without giving those children their own boxes. The
structure-only second pass then accepted only UI labels, so semantic children
such as food, records, tickets, and decorative assets belonged to neither
spatial inventory. Background prose also had no renderable geometry.

## Cause

The passes used incompatible definitions of "covered": the first prompt
treated a coherent carrier as sufficient, while the second model saw detailed
parent prose and inferred that mentioned children were already grounded.

## Solution

Make pass 1 independently ground prominent semantic children:

```text
A visible carrier may be a parent anchor, but it never substitutes for
independently visible semantic subjects inside it.
```

Give pass 2 both a controlled structural category and a useful description:

```json
{"bbox":[0,0,1000,1000],"category":"background_region","description":"gray canvas"}
```

Pass only the leading grounded subject into the second-pass context, rather
than detailed parent prose that lists ungrounded children:

```python
subject = re.split(r"[,.;]|\b(?:with|featuring|containing)\b", desc, maxsplit=1)[0]
```

The revised four-image probe independently recovered the tomato, white/yellow
cards, vinyl record, ticket stubs, fruit plate, and visible design background
regions. First and second passes remain separate; no OCR, fusion, or SAM was
used in the acceptance run.
