from functools import lru_cache

from langchain_text_splitters import RecursiveCharacterTextSplitter
from transformers import AutoTokenizer

MODEL_NAME = "BAAI/bge-small-en-v1.5"
MODEL_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
TOKEN_LIMIT = 512


@lru_cache(maxsize=1)
def get_tokenizer():
    return AutoTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REVISION)


def count_tokens(text):
    return len(
        get_tokenizer().encode(
            text,
            add_special_tokens=True,
            truncation=False,
            verbose=False,
        )
    )


@lru_cache(maxsize=1)
def get_splitter():
    return RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
        get_tokenizer(),
        chunk_size=450,
        chunk_overlap=32,
        separators=["\n\n", "\n", "; ", ". ", " ", ""],
    )


def rebuild_chunk(chunk, blocks):
    ids = {element_id for block in blocks for element_id in (block.element_ids or [])}

    return chunk.model_copy(
        update={
            "blocks": blocks,
            "elements": [element for element in chunk.elements if element.id in ids],
            "vector": None,
        }
    )


def finalize_chunk(chunk):
    if count_tokens(chunk.embedding_text) <= TOKEN_LIMIT:
        return [chunk]

    unique_blocks = []
    seen = set()

    for block in chunk.blocks:
        key = (
            block.block_type,
            block.page,
            tuple(block.element_ids or []),
            block.content,
        )

        if key not in seen:
            unique_blocks.append(block)
            seen.add(key)

    cleaned = rebuild_chunk(chunk, unique_blocks)

    if count_tokens(cleaned.embedding_text) <= TOKEN_LIMIT:
        return [cleaned]

    output = []

    for block in unique_blocks:
        single = rebuild_chunk(chunk, [block])

        if count_tokens(single.embedding_text) <= TOKEN_LIMIT:
            output.append(single)
            continue

        if block.block_type != "Text":
            raise ValueError(f"Oversized non-prose block requires review: {block.element_ids}")

        for text in get_splitter().split_text(block.content):
            fragment = block.model_copy(update={"content": text})

            output.append(rebuild_chunk(chunk, [fragment]))

    if not output:
        raise ValueError("No finalized chunks generated")

    for item in output:
        if count_tokens(item.embedding_text) > TOKEN_LIMIT:
            raise ValueError("Embedding token limit exceeded")

        if not item.element_ids:
            raise ValueError("Source provenance missing")

    return output
