from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from design_ocr import DesignOCREngine  # noqa: E402


def records_by_stem(path: Path) -> dict[str, dict]:
    items = json.loads(path.read_text(encoding="utf-8"))["items"]
    return {Path(str(item["source_path"])).stem.casefold(): item for item in items}


def draw_boxes(image: Image.Image, boxes, label: str) -> Image.Image:
    output = image.convert("RGB").copy()
    draw = ImageDraw.Draw(output)
    width = max(3, round(max(output.size) / 900))
    for box in boxes or []:
        points = [(round(float(x)), round(float(y))) for x, y in box]
        draw.line(points + [points[0]], fill="#ff3ea5", width=width)
    draw.rectangle((0, 0, 700, 54), fill="#111111")
    draw.text((12, 12), label, fill="white")
    return output


def make_grid(cards: list[Image.Image], columns: int, path: Path) -> None:
    rendered = []
    for source in cards:
        image = source.copy()
        image.thumbnail((620, 465), Image.Resampling.LANCZOS)
        card = Image.new("RGB", (640, 485), "#080808")
        card.paste(image, ((640 - image.width) // 2, (485 - image.height) // 2))
        rendered.append(card)
    rows = (len(rendered) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * 640, rows * 485), "#050505")
    for index, card in enumerate(rendered):
        sheet.paste(card, ((index % columns) * 640, (index // columns) * 485))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", default="design-unclip-sweep-v1")
    parser.add_argument(
        "--fused-records",
        default="_artifacts/full_cycle/shifty-design-20260711-v2/03-fusion/records.json",
    )
    parser.add_argument("--targets", nargs="+", required=True)
    args = parser.parse_args()

    records = records_by_stem(Path(args.fused_records))
    root = REPO_ROOT / "_artifacts" / "ocr_tuning" / args.run_name
    engine = DesignOCREngine("CUDAExecutionProvider", 0)
    ratios = (0.4, 0.7, 1.0, 1.3, 1.6)
    cards = []
    audit = []
    for target in args.targets:
        record = records[Path(target).stem.casefold()]
        source = Path(str(record["source_path"]))
        image = Image.open(source).convert("RGB")
        engine.engine.max_side_len = 1600
        for ratio in ratios:
            output = engine.engine(image, use_rec=False, unclip_ratio=ratio)
            boxes = list(output.boxes) if output.boxes is not None else []
            cards.append(draw_boxes(image, boxes, f"{source.stem} | unclip={ratio} | boxes={len(boxes)}"))
            audit.append({"source": str(source), "unclip_ratio": ratio, "boxes": [box.tolist() for box in boxes]})
    make_grid(cards, len(ratios), root / "unclip-sweep-grid.png")
    (root / "boxes.json").write_text(json.dumps({"items": audit}, indent=2), encoding="utf-8")
    print(root / "unclip-sweep-grid.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
