# How the agent reads a paper longer than its context window

The model runs with a 16,384-token context window (gemma4:12b-it-qat on Ollama). One paper converted to
text is 25,000 to 35,000 tokens, and OpenVLA is 37 pages. So no paper is ever sent whole. This note covers
how a paper is cut into pieces, what is kept between the pieces, and how a contradiction with a row the
model can no longer see gets caught.

## 1. The paper is cut by structure, not by token count

```
PDF ─ pdfread ─┬─ body text, column by column (tables cut out) ── fact chunks: 3 pages each, pages 1-9
               └─ tables, each on its own (cells + boxes) ─────── one table per prompt, up to 8 per paper
```

* **Reading order.** `pdfread.column_text` finds the gutter of a two-column page from where the gaps
  between words line up, and reads the left column before the right one. A sentence is never spliced
  together from two columns, so a quote copied from the prompt is a quote `find_quote` can locate.
* **Fact chunks.** The body (up to the references, at most 9 pages) goes out 3 pages at a time. That is
  where a paper says what models and data it uses and how it trains them. Each prompt is sized before
  it is sent (`kdb_tools.guard`, about 3.5 characters per token, capped at 75 % of the context). A chunk
  that would not fit is trimmed from its end, never from the middle, which is where the server would
  cut it without telling anyone.
* **Tables.** Each results table is found on whatever page it sits, appendix included (OpenVLA's
  LIBERO table is on page 37). It goes out alone, as cells with column and row ids. Tables printed side
  by side are split at the gutter. A table printed in several blocks under one caption (OpenVLA-OFT's
  Table I has three blocks, each with different policy inputs) is read as one table in parts, and each
  part gets its own heading as its setup.
* **Truncation check.** After every request the harness compares the prompt tokens the server reports
  with what it sent. A server count below half of the estimate is logged as a cut prompt.

## 2. What is kept between chunks

The model keeps no memory between prompts. The only state that crosses chunks is in code and in the lake.

| Carried forward | Where | Why |
|---|---|---|
| Every model, dataset and paper name and alias already in the lake | `entities.Registry`, from the lake; rows this ingest adds join it as they are found | the next chunk's prompt lists `KNOWN MODELS` and `KNOWN DATASETS`, so the model reuses a name instead of inventing a second one (π0 / pi0 / pi-zero all go to one row through `normalize_name`) |
| The facts each chunk returned, already checked | a list in `ingest.read_facts` | the merge into rows runs once, at the end, over every chunk |
| The paper's own model | the `presented_here` facts, or the title's prefix when that is not a benchmark or a dataset | the table prompts resolve "Ours" to it |
| Ontology labels | the Term pages, put in each prompt as menus | conditions are chosen from terms, never made up |
| Highlights | `evidence.Evidence.marks` | written into the annotated copy in one pass at the end |

Every quote is checked before it is kept: the output validator looks it up on its page with
`find_quote`. A quote copied with small slips is snapped to the exact sentence on the page (difflib
over the sentences and word windows of that page, then checked again). A quote that names the wrong
entity, or a dataset quote that never says how the data was collected, goes back to the model with
the reason. After the last retry, whatever is still wrong is dropped, not written.

## 3. Noticing a contradiction with a row the model cannot see

Contradictions are found by code against the lake, not by the model. The model only ever sees one
chunk, and the rows it would contradict may come from a paper ingested hours earlier.

1. A results row records its conditions as Term IRIs: benchmark, suite, task, embodiment and
   perturbation, plus the metric. The variant comes from the row label ("standard" when the paper uses
   the model as-is).
2. After the new paper's rows are built, `ingest.contests` loads every older results row from the lake
   (an SQL query, not the model). It keys each row by (model, task, benchmark, suite, embodiment,
   perturbation, normalized column, metric family). Normalizing the column means "Spatial",
   "LIBERO-Spatial SR (%)" and "Spatial SR" count as the same column.
3. A new row whose key matches a row from an older paper, with a number that differs by more than
   0.05 points (a value in [0, 1] is scaled when the other value is a percentage), is a contradiction.
   The exception: when any older paper reports this very number for the model on this suite, the new
   paper is copying it, not disputing it.
4. The agent then writes a `contested` row. The claim is `<oldest row IRI>#evidence/0` and
   `disputed_by` is `[<new row IRI>#evidence/0]`. Its evidence holds both table cells, each
   highlighted in its own annotated PDF.

Two rules stop false disputes. Only rows in the model's standard setup are compared, so a
"zero-shot" or "w/o wrist camera" row never contests the standard number. Rows under different
conditions never share a key, so a perturbed LIBERO-Plus number is never set against a clean LIBERO
number.

## 4. Cost per paper

On an RTX 4060 (8 GB), gemma4:12b-it-qat at about 15 output tokens/s takes 10 to 15 minutes per paper:
3 fact chunks, plus one request per candidate table, plus retries. Usage for each ingest is logged as
requests, input tokens and output tokens.
