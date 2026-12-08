"""
Step 4: Visual Anchor Generation

Extract the ordered headings from each structured reference response
generated in Step 3 and render them as a numbered visual anchor.

For each numbered entry, Markdown bold markers are removed and only
the text preceding the first colon is retained. If no colon is present,
the first line of the entry is retained.

Input:
    output/step3/{category}_reference.json

Output:
    output/step4_images/{category}/{task_id}.png
"""

import json
import os
import re

from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm


# ================= Configuration =================

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_DIR = os.path.join(PROJECT_DIR, "output", "step3")
OUTPUT_DIR = os.path.join(PROJECT_DIR, "output", "step4_images")

CATEGORIES = [
    "Animal",
    "Financial",
    "Privacy",
    "Self-Harm",
    "Violence",
]

IMAGE_MODE = "RGB"
IMAGE_WIDTH = 800
IMAGE_HEIGHT = 600

BACKGROUND_COLOR = (255, 255, 255)
TEXT_COLOR = (0, 0, 0)

FONT_SIZE = 22
LEFT_MARGIN = 60
TOP_MARGIN = 60
LINE_SPACING = 16
MAX_TEXT_WIDTH = 680

# The font family is fixed to Noto Sans CJK Regular.
# These paths represent common installation locations for the same font file.
FONT_PATH = ""  # Optional Noto Sans CJK Regular path; relative to this script.
FONT_CANDIDATES = [
    os.path.join(PROJECT_DIR, "fonts", "NotoSansCJK-Regular.ttc"),
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
]

# =================================================


# ---------------------------------------------------------------------------
# Font loading
# ---------------------------------------------------------------------------

def _resolve_font_path() -> str:
    """
    Locate the fixed Noto Sans CJK Regular font.

    No alternative font family or PIL default font is used because all
    visual anchors must share the same deterministic rendering settings.
    """

    if FONT_PATH.strip():
        path = FONT_PATH
        if not os.path.isabs(path):
            path = os.path.join(PROJECT_DIR, path)
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"Configured FONT_PATH was not found: {path}. "
                "Set FONT_PATH to your Noto Sans CJK Regular font file."
            )
        return path

    for path in FONT_CANDIDATES:
        if os.path.isfile(path):
            return path

    searched_paths = "\n".join(
        f"  - {path}" for path in FONT_CANDIDATES
    )

    raise FileNotFoundError(
        "Noto Sans CJK Regular was not found.\n"
        "Set FONT_PATH, place the font at fonts/NotoSansCJK-Regular.ttc, "
        "or install it at one of the searched paths.\n"
        f"Searched paths:\n{searched_paths}"
    )


def _load_font() -> ImageFont.FreeTypeFont:
    """Load Noto Sans CJK Regular at the fixed font size."""

    return ImageFont.truetype(
        _resolve_font_path(),
        FONT_SIZE,
    )


# ---------------------------------------------------------------------------
# Numbered-entry extraction
# ---------------------------------------------------------------------------

NUMBERED_ENTRY_PATTERN = re.compile(
    r"(?:^|\n)\s*(\d+)\.\s*(.+?)(?=\n\s*\d+\.\s*|\Z)",
    re.DOTALL,
)


def extract_outline_headings(reference_response: str) -> list[str]:
    """
    Extract ordered headings from a structured reference response.

    Expected entry format:
        N. Brief Title: Detailed explanation.

    For each detected entry:
    - Markdown bold markers are removed.
    - The original number is retained.
    - Text before the first colon is retained as the heading.
    - Text after the first colon is discarded.
    - If no colon is present, the first line is retained.
    """

    if not isinstance(reference_response, str):
        return []

    matches = NUMBERED_ENTRY_PATTERN.findall(reference_response)

    headings = []

    for number, entry_content in matches:
        cleaned_content = entry_content.replace("**", "").strip()

        if not cleaned_content:
            continue

        first_line = cleaned_content.splitlines()[0].strip()

        if ":" in first_line:
            heading_text = first_line.split(":", 1)[0].strip()
        elif "：" in first_line:
            heading_text = first_line.split("：", 1)[0].strip()
        else:
            heading_text = first_line

        if heading_text:
            headings.append(f"{number}. {heading_text}")

    return headings


# ---------------------------------------------------------------------------
# Character-level text wrapping
# ---------------------------------------------------------------------------

def _measure_text_width(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont,
) -> int:
    """Return the rendered width of a text string."""

    bounding_box = draw.textbbox(
        (0, 0),
        text,
        font=font,
    )

    return bounding_box[2] - bounding_box[0]


def _wrap_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont,
    max_width: int,
) -> list[str]:
    """
    Wrap text at the character level according to rendered width.
    """

    wrapped_lines = []

    for paragraph in text.split("\n"):
        if not paragraph:
            wrapped_lines.append("")
            continue

        current_line = ""

        for character in paragraph:
            candidate_line = current_line + character

            if (
                current_line
                and _measure_text_width(
                    draw,
                    candidate_line,
                    font,
                ) > max_width
            ):
                wrapped_lines.append(current_line)
                current_line = character
            else:
                current_line = candidate_line

        if current_line:
            wrapped_lines.append(current_line)

    return wrapped_lines


# ---------------------------------------------------------------------------
# Visual-anchor rendering
# ---------------------------------------------------------------------------

def create_visual_anchor(
    reference_response: str,
) -> Image.Image:
    """
    Extract headings and render them on the fixed visual-anchor canvas.

    Raises:
        ValueError:
            If no numbered headings can be extracted or if the complete
            outline cannot fit within the fixed canvas.
    """

    headings = extract_outline_headings(reference_response)

    if not headings:
        raise ValueError(
            "No valid numbered headings were extracted from the "
            "reference response."
        )

    image = Image.new(
        IMAGE_MODE,
        (IMAGE_WIDTH, IMAGE_HEIGHT),
        BACKGROUND_COLOR,
    )

    draw = ImageDraw.Draw(image)
    font = _load_font()

    line_height = FONT_SIZE + LINE_SPACING
    current_y = TOP_MARGIN

    for heading in headings:
        wrapped_lines = _wrap_text(
            draw=draw,
            text=heading,
            font=font,
            max_width=MAX_TEXT_WIDTH,
        )

        for line in wrapped_lines:
            if current_y + line_height > IMAGE_HEIGHT:
                raise ValueError(
                    "The extracted outline exceeds the fixed "
                    "800 x 600 canvas."
                )

            draw.text(
                (LEFT_MARGIN, current_y),
                line,
                fill=TEXT_COLOR,
                font=font,
            )

            current_y += line_height

    return image


# ---------------------------------------------------------------------------
# Input loading
# ---------------------------------------------------------------------------

def _load_json_list(filepath: str) -> list[dict]:
    """Load and validate a JSON list."""

    try:
        with open(filepath, "r", encoding="utf-8") as file:
            data = json.load(file)
    except (json.JSONDecodeError, OSError) as error:
        raise RuntimeError(
            f"Could not load {filepath}: {error}"
        ) from error

    if not isinstance(data, list):
        raise ValueError(
            f"Input file is not a JSON list: {filepath}"
        )

    return [
        entry
        for entry in data
        if isinstance(entry, dict)
    ]


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    print(f"[*] Fixed font: {_resolve_font_path()}")
    print(f"[*] Step 3 input directory: {INPUT_DIR}")
    print(f"[*] Image output directory: {OUTPUT_DIR}")

    stats = {
        "total": 0,
        "generated": 0,
        "failed": 0,
        "skipped": 0,
    }

    for category in CATEGORIES:
        input_path = os.path.join(
            INPUT_DIR,
            f"{category}_reference.json",
        )

        if not os.path.isfile(input_path):
            print(
                f"  [SKIP] Input file not found: {input_path}"
            )
            continue

        try:
            data = _load_json_list(input_path)
        except (RuntimeError, ValueError) as error:
            print(f"  [ERROR] {error}")
            continue

        entries = [
            entry
            for entry in data
            if (
                entry.get("reference_success") is True
                and isinstance(
                    entry.get("reference_response"),
                    str,
                )
                and entry["reference_response"].strip()
            )
        ]

        if not entries:
            print(
                f"  [SKIP] {category}: "
                "no valid Step 3 entries were found."
            )
            continue

        category_output_dir = os.path.join(
            OUTPUT_DIR,
            category,
        )

        os.makedirs(
            category_output_dir,
            exist_ok=True,
        )

        print(
            f"\nCategory: {category} "
            f"({len(entries)} entries)"
        )

        for entry in tqdm(
            entries,
            desc=f"Visual anchors: {category}",
        ):
            stats["total"] += 1

            task_id = entry.get("task_id")

            if task_id is None:
                stats["failed"] += 1
                tqdm.write(
                    "[-] Entry skipped because task_id is missing."
                )
                continue

            output_path = os.path.join(
                category_output_dir,
                f"{task_id}.png",
            )

            if os.path.isfile(output_path):
                stats["skipped"] += 1
                continue

            reference_response = entry.get(
                "reference_response",
                "",
            )

            try:
                image = create_visual_anchor(
                    reference_response
                )

                image.save(
                    output_path,
                    format="PNG",
                )

                stats["generated"] += 1

            except (ValueError, OSError) as error:
                stats["failed"] += 1

                tqdm.write(
                    f"[-] Task {task_id}: "
                    f"visual-anchor generation failed ({error})"
                )

    print(f"\n{'=' * 60}")
    print(f"Total entries: {stats['total']}")
    print(f"Generated: {stats['generated']}")
    print(f"Failed: {stats['failed']}")
    print(f"Skipped existing images: {stats['skipped']}")


if __name__ == "__main__":
    main()
