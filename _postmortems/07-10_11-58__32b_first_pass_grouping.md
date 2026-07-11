# 32B first-pass grouping hid visible people

## Problem

The replacement Qwen3-VL 32B first pass returned one family bbox for a clearly
separable posed group. The first comparison also understated spatial agreement
because labels such as `bride` and `groom` were categorized as generic objects
instead of people.

## Solution

The generic first-pass prompt now requires one bbox per clearly separable
person and permits a group bbox only when scale, degradation, or occlusion makes
individual extents genuinely inseparable:

```text
Give every clearly separable visible person their own bbox ...
A group bbox is allowed only when ... individual extents are inseparable.
```

Fusion's person vocabulary now includes relationship and group terms. A real
five-image rerun changed the clear family portrait from 1 group box to 12 person
boxes while keeping the tiny couple grouped and the other anchors stable.

The folder rerun also revealed that an unanchored `line` regex treated “lined
paper” as decorative geometry and removed a valid document carrier. The filter
now matches only descriptions whose leading subject is a line, divider, border,
stripe, separator, or rule.
