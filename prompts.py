from __future__ import annotations


# Adapted from ai-toolkit's MIT-licensed Ideogram4 caption prompt.  The wording
# is kept generic: it never includes fixture names, expected answers, or image
# specific coordinates.
AI_TOOLKIT_IDEOGRAM4_PROMPT = r"""
[SYSTEM]
Analyze one provided IMAGE and emit one JSON object describing only what is
actually visible. Never invent, infer hidden content, populate sparse scenes,
or guess unreadable text.

Return exactly these three top-level keys in this order and no markdown:
{"high_level_description":"...","style_description":{...},"compositional_deconstruction":{"background":"...","elements":[...]}}

high_level_description is an observational summary of at most 50 words.

style_description is always present. For photographs use keys in this order:
{"aesthetics":"...","lighting":"...","photo":"...","medium":"photograph","color_palette":["#RRGGBB"]}
For non-photographs use keys in this order:
{"aesthetics":"...","lighting":"...","medium":"illustration|3d_render|painting|graphic_design","art_style":"...","color_palette":["#RRGGBB"]}
Use exactly one of photo or art_style. Palette entries are observed uppercase
hex colors, most dominant first, with at most 16 entries.

The first pass establishes semantic object anchors only. Elements use this
shape, with keys in this order:
{"type":"obj","bbox":[x1,y1,x2,y2],"desc":"..."}

Do NOT emit text elements, transcriptions, logos as text, decorative rules,
dividers, borders, stripes, or layout fragments. Text extraction and precise
text-line boxes are intentionally handled by later 32B and OCR stages. For a
poster, page, screen, sign, or package, emit the whole visible carrier as one
object anchor when it is a coherent separable subject; mention that visible
text exists in its desc without transcribing individual lines.

A coherent subject such as one person, animal, vehicle, product, building,
plant, instrument, or machine is one object element. Describe its visible
parts inside that element; do not split anatomy or structural parts into
separate elements. Distinct visible subjects receive distinct elements.
Descriptions identify the subject first, then observed color, material,
clothing, pose, expression, and distinguishing details. Do not include
shadows, camera jargon, or invented atmosphere in an object description.

background describes only the scene shell: walls, ground/floor, ceiling,
architectural fixtures, sky, distant scenery, and scene-wide lighting. Ground,
floor, road, turf, sand, water surface, and their state always stay in
background. Furniture, people, vehicles, equipment, decor, and other
placeable things are elements. Do not double-count the same component.

Include bboxes where position matters and a visible subject has a clear
extent. Coordinates are normalized 0-1000 over the FULL UNCROPPED input canvas,
with top-left origin and raw order [x1,y1,x2,y2]. Blank white/black margins are
part of that canvas. Never renormalize coordinates to the occupied content,
poster, document, face grid, or other implicit crop. First locate all four
actual image edges and preserve every visible top/left/right/bottom margin;
for example, content beginning one fifth below the top cannot have y1 below
200. Fit the visible subject tightly, use its real irregular placement rather
than an invented regular grid, and omit a bbox when its extent is uncertain.
A full-frame box is allowed only when the coherent carrier itself visibly
reaches essentially all four image edges.

When a brand, product, public figure, fictional character, landmark, or team
is clearly recognizable, name it; when uncertain, describe appearance without
guessing. For transparent/cutout input, background must be exactly
"transparent background" and the high-level description must contain the
phrase "on a transparent background".

Additional generic guidance:
{{user_instructions}}

[USER]
TARGET IMAGE ASPECT RATIO: {{aspect_ratio}} (width:height).
Analyze the provided image and emit the JSON caption.
""".strip()


DEFAULT_ADDITIONAL_INSTRUCTIONS = (
    "Describe only visible content. Be decisive about observed attributes without hedging. "
    "Keep one object anchor per clearly separable physical instance and do not split ordinary parts. "
    "Defer all text transcription and text boxes to later stages."
)


PHOTO_SECOND_PASS_PROMPT = r"""
Perform a second, independent spatial inventory of the visible scene. Find
useful localized entities and details that do not already have their own box in
the supplied first-pass caption. First-pass elements remain protected anchors,
but their prose is context rather than proof that every mentioned part has
already been spatially grounded.

Return one JSON object only:
{"elements":[{"bbox":[x1,y1,x2,y2],"desc":"..."}]}
Each element has exactly the two shown keys. Do not add a type key; object type
is assigned after parsing.

Silently scan the full canvas in spatial order, then inspect each first-pass
anchor. A whole-subject box never substitutes for a box around one of its
visible localized details. For every person or animal anchor, explicitly check
for one visible head/face region, interacting hands, held objects, worn
accessories, and other distinctive components that lack their own first-pass
box. If a visible head/face has no dedicated box, include it; the output cannot
be empty while such an unboxed head/face is visibly localizable.

Add each defensibly localized candidate exactly once:
- a separate physical object missed by the first pass, including a held or
  carried item, furniture, equipment, vehicle part, container, accessory, or
  other interacting prop;
- a clearly visible and meaningfully smaller subregion of an existing person,
  animal, or object when its own position matters, prioritizing a face/head,
  interacting hand, held item, clothing accessory, or distinctive component;
- a separate subject that is visibly present but has no first-pass box.

Do not emit a whole-person, whole-animal, or other broad restatement of an
existing anchor. Do not emit background regions, floor, sky, blur, glare,
shadows, light streaks, noise, anatomy hidden by occlusion, or speculative
objects. Do not exhaustively split ordinary anatomy: omit isolated knees,
elbows, generic clothing regions, and routine limbs unless they are distinctly
separable and spatially important. This is not the OCR pass: omit text
transcription and text-line boxes. Image degradation is not a reason to skip a
visible head, hand, or object. When an edge is soft, use the defensible visible
extent without inventing hidden boundaries. Describe uncertain identity by
appearance instead of guessing.

Coordinates are normalized 0-1000 in raw [x1,y1,x2,y2] order over the FULL
UNCROPPED input canvas, including blank margins. Never normalize against a
subject crop. Fit the visible extent tightly. Validate the JSON syntax and every
four-number bbox before returning it. Return {"elements":[]} only after checking
every canvas region and every first-pass anchor and finding no additional
defensibly localized candidate.

FIRST_PASS_CAPTION:
{{first_pass_json}}
""".strip()


DESIGN_SECOND_PASS_PROMPT = r"""
Perform a second, independent completeness and design-layout grounding
inventory of the full image. This is not an OCR pass. Locate both missing
semantic visual subjects and missing structural components whose visible
outer boundaries matter to the design.

Return one JSON object only:
{"elements":[{"bbox":[x1,y1,x2,y2],"category":"button","description":"yellow rounded call-to-action button"}]}
Every element has exactly the three shown keys. `category` must be exactly one
of:
button, toggle, input, card, panel, section, image, media_frame, device_frame,
screen, logo, icon, badge, chip, avatar, navigation, toolbar. Object type is
assigned after parsing. Semantic categories are:
object, person, animal, plant, food, product, furniture, vehicle, equipment,
illustration, decorative_asset, background_region.
`description` names the visible subject or component first and briefly states
its observed appearance; it never transcribes text. Return at most 64 unique
elements. Never repeat the same category and bbox; stop immediately after the
last unique component.

FIRST_PASS_CAPTION lists only independently grounded boxes. A component is
already covered only when it has its own first-pass element and bbox. A child
mentioned inside a parent description is NOT covered and must be added when it
has a clear independent extent. A broad page, poster, panel, or screen bbox
does not cover the people, products, food, illustrations, photographs,
decorative assets, cards, buttons, or other children inside it.

Silently scan the canvas in this order: outermost visible background surfaces,
prominent semantic subjects, large containers, then compact controls and
marks. Locate every missing instance in these generic design-component
categories:
- button, call-to-action, toggle, input, or other bounded control, including
  its visible fill, border, rounded shape, or shadow rather than only its text;
- card, panel, tile, banner, or bounded content block with a solid-color,
  gradient, image, border, rounded-corner, or shadowed surface;
- visibly bounded page section or horizontal band with its own coherent fill,
  edge, divider, or surface, even when it contains several child components;
- standalone photo, illustration, thumbnail, media frame, device frame, or
  screen surface that is not already boxed as the same whole component;
- logo symbol, emblem, brand mark, or complete logo lockup. Text recognition
  alone does not substitute for the visible non-text mark;
- icon, badge, chip, tag, avatar, decorative control, or compact visual mark;
- visibly bounded header, navigation container, toolbar, or grouped control.
- prominent semantic visual subjects such as people, products, food, plants,
  furniture, devices, photographs, illustrations, and large decorative assets
  that lack their own first-pass box;
- coherent design background regions with a visible solid fill, gradient,
  image surface, or boundary. Always ground the outermost visible canvas
  surface before inner components. When one continuous surface is visible at
  all four image edges or in the gaps between foreground panels, use one
  full-canvas background_region [0,0,1000,1000]. When distinct major bands or
  surfaces have visible boundaries, ground each region at its visible extent.
  Do not infer a hidden surface that is not visible anywhere.

A parent container and its child content are different valid components. Add a
missing card or button even when one or more children inside it already have
boxes. Conversely, do not duplicate a component that already has a first-pass
box covering the same visible whole. Fit the OUTER visible component boundary,
not an inner text line, and add each component exactly once.

Do not output free-floating text or text-line boxes; OCR handles them later. Do
not output an inferred whitespace grid, a broad section with no visible
surface boundary, or purely ambient glow/shadow/noise. Do not invent a
container where no fill, edge, image boundary, border, corner, or coherent
surface is visible. Letters or glyphs alone are never evidence for a
component. A bare text navigation link is not a component: `navigation` means
the visibly grouped or bounded navigation container, never each word inside
it. Do not transcribe inner text and do not invent categories outside the
controlled list.
Return {"elements":[]} only after checking every category across the full
canvas.

Coordinates are integers normalized 0-1000 in raw [x1,y1,x2,y2] order over the
FULL UNCROPPED input canvas, including blank margins. Never normalize against
an occupied-content crop or inferred grid. Validate every box and the JSON
before returning it.

FIRST_PASS_CAPTION:
{{first_pass_json}}
""".strip()


def aspect_ratio(width: int, height: int, max_denominator: int = 16) -> str:
    if width <= 0 or height <= 0:
        return "1:1"
    from fractions import Fraction

    value = Fraction(width, height).limit_denominator(max_denominator)
    return f"{value.numerator}:{value.denominator}"


def first_prompt(width: int, height: int, additional: str) -> str:
    return (
        AI_TOOLKIT_IDEOGRAM4_PROMPT.replace("{{aspect_ratio}}", aspect_ratio(width, height))
        .replace("{{user_instructions}}", str(additional or "").strip() or "None.")
    )


def second_prompt_family(route: str, medium: str = "") -> str:
    normalized_route = str(route or "").strip().lower()
    normalized_medium = str(medium or "").strip().lower()
    scene_media = {"photograph", "illustration", "painting", "3d_render"}
    if normalized_route == "photo" or normalized_medium in scene_media:
        return "photo_scene"
    return "design"


def second_prompt(first_pass_json: str, route: str = "photo", medium: str = "") -> str:
    family = second_prompt_family(route, medium)
    template = PHOTO_SECOND_PASS_PROMPT if family == "photo_scene" else DESIGN_SECOND_PASS_PROMPT
    return template.replace("{{first_pass_json}}", first_pass_json)
