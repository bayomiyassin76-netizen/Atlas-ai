# Atlas AI — Dataset Licences

Atlas is only truly Yassin's if the training data is clean. A model trained
on pirated or terms-violating text carries that problem forever, and it can
never be sold or published safely. So: **public-domain and permissively
licensed text only, recorded per source, checked at download time.**

Licences change and this file is not legal advice. The licence that counts
is the one on the source's own page on the day of download — record it then
(see the recording rule at the bottom).

## Approved source types

| Source | Licence (verify at download) | Notes |
|---|---|---|
| Project Gutenberg | Public domain in the US for most titles; per-book status shown on each book page | Check each book individually — some are still copyrighted outside the US, and Gutenberg's trademark terms apply to their editions. Strip Gutenberg headers/footers. |
| Standard Ebooks | Public domain texts, CC0 editions | Clean, proofread editions of public-domain books. Good quality per token. |
| Wikipedia dumps | CC BY-SA (attribution + share-alike) | Share-alike is an obligation, not a ban: attribution must travel with derivative datasets. Decide deliberately before mixing into a corpus meant for a sold product. |
| Wikitext (HF) | CC BY-SA | Derived from Wikipedia; same share-alike note. |
| TinyStories (HF) | CDLA-Sharing (verify current card) | Synthetic simple stories; ideal first corpus for Atlas-10M/50M to learn basic English. Sharing terms apply to the dataset. |
| Stack Exchange data dump | CC BY-SA | Q&A text; attribution + share-alike, plus personal-data filtering needed. |
| US federal government works | Public domain (17 USC 105) | Reports, manuals, NASA/NOAA text. State/local government works are NOT automatically public domain. |
| OpenAssistant / similar instruction sets | Apache-2.0 (verify card) | Only relevant much later, for chat tuning, not base pretraining. |
| Dolma / FineWeb (HF) | ODC-BY style terms (verify card) | Large web corpora with documented licences; still filter and record the exact version used. |
| Yassin's own writing | His | Game design docs, notes, stories. Small but 100% owned. |
| Text generated for Atlas by Muse | Project-owned output | Sample text in `core/train.py` / `core/smoke_numpy.py` is this. Useful for smoke tests, too small/repetitive for real training. |

## What NOT to use

- **Pirated books / BookCorpus-style scrapes** of copyrighted novels.
- **The Pile as a blanket download** — it mixes subsets with very different
  licences; use individual subsets only after checking each one.
- **OpenWebText / raw Common Crawl dumps** — the crawl licence does not
  grant rights in the underlying pages; most pages are copyrighted.
- **Scraping sites against their terms** (news sites, forums, social media,
  Reddit after its API terms change, etc.), paywalled content, or anything
  behind a login.
- **Other models' outputs at scale** from providers whose terms restrict
  training competing models — check terms before any synthetic-data plan.
- **Personal data**: names, emails, phone numbers, private messages,
  anything identifying real people. Filter before training, not after.
- **Code with copyleft licences** (GPL etc.) unless the obligation is
  understood and accepted in writing in the dataset card.

## Per-source recording rule (no exceptions)

Every corpus shard that enters training gets one row in the dataset card
(`data/DATASET_CARD.md`, created when the first real corpus is built):

```
source name | URL | licence name + version | date downloaded |
who downloaded it | attribution text required | filters applied |
token count | SHA256 of the shard file
```

Rules that follow from it:

1. No row, no training. If the licence cannot be named, the shard is out.
2. Share-alike sources (CC BY-SA, CDLA-Sharing) stay in clearly marked
   shards so the obligation can be honoured or the shard removed later.
3. The tokenizer is trained only on recorded shards — it is part of the
   model and inherits the same cleanliness requirement.
4. If a source's licence is later found to be wrong, the shard list makes
   it possible to know exactly which checkpoints saw it.
