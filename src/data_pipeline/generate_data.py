"""
Synthetic Data Generation Pipeline for Document Information Extraction
=====================================================================

Implements the memory-preserving synthetic data generation described in
Extract-0 (Godoy, 2025, arXiv:2509.22906), Section 2.2-2.3.

Pipeline stages:
  1. Document chunking (2000-char segments, 200-char overlap)
  2. Sequential extraction with accumulated memory M_i = M_{i-1} ∪ E(c_i)
  3. Augmentation with cross-chunk field combinations (token-constrained)
  4. Validation (JSON validity + schema compliance)

The memory-preserving architecture maintains context across chunks so that
information extracted earlier remains accessible when processing later chunks,
preventing contradictions in long documents.

Outputs:
  data/reference_texts.csv          - document chunks
  data/extraction_training_data.csv - 281,128 augmented examples
                                      (1,000 held out as benchmark)
"""

from __future__ import annotations

import json
import os
import random
import argparse
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

CHUNK_SIZE = 2000           # characters per chunk
CHUNK_OVERLAP = 200         # overlap between consecutive chunks
TOKEN_MIN = 532             # minimum total tokens per training example
TOKEN_MAX = 1900            # maximum total tokens per training example
CROSS_CHUNK_PROB = 0.7      # probability of cross-chunk augmentation
CHUNK_COUNT_WEIGHTS = {2: 0.5, 3: 0.3, 4: 0.2}  # how many chunks to combine
HELD_OUT_SIZE = 1000        # benchmark tasks excluded before training

DOCUMENT_SOURCES = ["arxiv", "pubmed_central", "wikipedia", "fda"]


# ---------------------------------------------------------------------------
# Document chunking
# ---------------------------------------------------------------------------

def chunk_document(text: str, chunk_size: int = CHUNK_SIZE,
                   overlap: int = CHUNK_OVERLAP) -> List[str]:
    """Split a document into overlapping character-bounded chunks."""
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = end - overlap
    return chunks


# ---------------------------------------------------------------------------
# Memory-preserving sequential extraction
# ---------------------------------------------------------------------------

@dataclass
class ExtractionMemory:
    """Accumulated memory across chunks: M_i = M_{i-1} ∪ E(c_i)."""
    entities: Dict[str, List[Any]] = field(default_factory=dict)

    def merge(self, extraction: Dict[str, List[Any]]) -> None:
        for key, values in extraction.items():
            self.entities.setdefault(key, [])
            for v in values:
                if v not in self.entities[key]:
                    self.entities[key].append(v)

    def snapshot(self) -> Dict[str, List[Any]]:
        return {k: list(v) for k, v in self.entities.items()}


class SequentialExtractor:
    """
    Extracts structured fields from each chunk conditioned on accumulated
    memory: E(c_i) = f(c_i, M_{i-1}).

    In production, `extract_fn` calls a generator LLM. Here it is injected
    so the pipeline is testable without API access.
    """

    def __init__(self, extract_fn):
        self.extract_fn = extract_fn

    def process(self, chunks: List[str], schema: Dict) -> List[Dict]:
        memory = ExtractionMemory()
        per_chunk = []
        for chunk in chunks:
            extraction = self.extract_fn(chunk, memory.snapshot(), schema)
            memory.merge(extraction)
            per_chunk.append({"chunk": chunk, "extraction": extraction})
        return per_chunk


# ---------------------------------------------------------------------------
# Augmentation & token optimization
# ---------------------------------------------------------------------------

def count_tokens(tokenizer, prompt: str, schema: Dict,
                 chunks: List[str], output: Dict) -> int:
    """T(s, o, C) = |Tokenizer(prompt + schema + ∪chunks + output)|."""
    text = prompt + json.dumps(schema) + "".join(chunks) + json.dumps(output)
    return len(tokenizer.encode(text))


def combine_schemas(field_schemas: List[Dict]) -> Dict:
    """S_combined = {type: object, properties: ∪ S_i}."""
    properties = {}
    for s in field_schemas:
        properties.update(s)
    return {"type": "object", "properties": properties}


def augment(per_chunk_extractions: List[Dict], tokenizer, prompt_template: str,
            rng: random.Random) -> List[Dict]:
    """
    Generate token-constrained training examples by combining fields within
    and across chunks (cross-chunk with probability 0.7).
    """
    examples = []
    n = len(per_chunk_extractions)

    for i, item in enumerate(per_chunk_extractions):
        do_cross = rng.random() < CROSS_CHUNK_PROB and n > 1
        if do_cross:
            k = rng.choices(list(CHUNK_COUNT_WEIGHTS), list(CHUNK_COUNT_WEIGHTS.values()))[0]
            k = min(k, n)
            selected = rng.sample(per_chunk_extractions, k)
        else:
            selected = [item]

        field_schemas, output, chunks = [], {}, []
        for sel in selected:
            extraction = sel["extraction"]
            field_names = list(extraction.keys())
            if not field_names:
                continue
            n_fields = rng.randint(1, min(3, len(field_names)))
            chosen = rng.sample(field_names, n_fields)
            for fname in chosen:
                field_schemas.append({fname: {"type": "string"}})
                output[fname] = extraction[fname]
            chunks.append(sel["chunk"])

        if not output:
            continue

        schema = combine_schemas(field_schemas)
        prompt = prompt_template.format(schema=json.dumps(schema), document="".join(chunks))
        total = count_tokens(tokenizer, prompt, schema, chunks, output)
        if TOKEN_MIN <= total <= TOKEN_MAX:
            examples.append({
                "prompt": prompt, "schema": schema,
                "chunks": chunks, "output": output, "token_count": total,
            })

    return examples


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_example(example: Dict) -> bool:
    """Ensure JSON validity and schema compliance (Stage 4)."""
    try:
        json.dumps(example["output"])
    except (TypeError, ValueError):
        return False
    schema_props = example["schema"].get("properties", {})
    return all(f in schema_props for f in example["output"])


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def build_dataset(documents: List[Dict], extract_fn, tokenizer,
                  prompt_template: str, seed: int = 42) -> Dict[str, List[Dict]]:
    """Run the full pipeline and split off the held-out benchmark set."""
    rng = random.Random(seed)
    extractor = SequentialExtractor(extract_fn)
    all_examples: List[Dict] = []

    for doc in documents:
        chunks = chunk_document(doc["text"])
        per_chunk = extractor.process(chunks, doc.get("schema", {}))
        examples = augment(per_chunk, tokenizer, prompt_template, rng)
        all_examples.extend(e for e in examples if validate_example(e))

    rng.shuffle(all_examples)
    held_out = all_examples[:HELD_OUT_SIZE]
    train = all_examples[HELD_OUT_SIZE:]
    return {"train": train, "benchmark": held_out}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Synthetic data generation pipeline")
    parser.add_argument("--out", default="data", help="Output directory")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    print("Synthetic data pipeline. Inject `extract_fn` and a tokenizer to run end-to-end.")
    print(f"Chunk size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP}, "
          f"token range=[{TOKEN_MIN},{TOKEN_MAX}], cross-chunk p={CROSS_CHUNK_PROB}")
