import re

from sec2md import Chunker
from sec2md.chunker.blocks import TableBlock, estimate_tokens

SEPARATOR = re.compile(r"^\s*\|(?:\s*:?-{3,}:?\s*\|)+\s*$")


class FinancialChunker(Chunker):
    """Compatibility correction for SEC2MD 0.1.25."""

    def _split_table_element(self, elem, page_number):
        lines = [line for line in elem.content.splitlines() if line.strip()]

        separator_index = next(
            (
                index
                for index, line in enumerate(lines)
                if index > 0
                and SEPARATOR.fullmatch(line)
                and lines[index - 1].strip().startswith("|")
            ),
            None,
        )

        if separator_index is None:
            # Preserve non-standard table elements unchanged.
            block = TableBlock(
                content=elem.content,
                page=page_number,
                element_ids=[elem.id],
            ).model_copy(update={"content": elem.content})

            return [(elem, block)]

        header_index = separator_index - 1

        prefix = "\n".join(lines[:header_index])
        table = "\n".join(lines[header_index:])

        table_element = elem.model_copy(update={"content": table})

        original_limit = self.max_table_tokens

        try:
            if original_limit:
                self.max_table_tokens = max(
                    1,
                    original_limit - estimate_tokens(prefix),
                )

            parts = super()._split_table_element(
                table_element,
                page_number,
            )

        finally:
            self.max_table_tokens = original_limit

        corrected = []

        for part, block in parts:
            # Use native row-split content before minification.
            content = "\n".join(text for text in [prefix, part.content] if text)

            corrected.append(
                (
                    part.model_copy(update={"content": content}),
                    block.model_copy(update={"content": content}),
                )
            )

        return corrected
