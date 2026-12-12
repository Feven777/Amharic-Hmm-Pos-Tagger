# Chapter 3: Data and Preprocessing

## 3.1 Raw WIC Corpus Format Inspection

Before implementing the preprocessing pipeline, the raw Walta Information Center corpus (`data/raw/wic.vert.gz`) was inspected directly. Although the corpus is commonly cited as containing approximately 210,000 tokens and 30 POS tags, all figures reported below are directly measured from our downloaded copy.

The raw file contains **204,821** lines in vertical format (one token or structural tag per line, with zero blank lines):

* **Token and POS tag columns:** Valid token lines contain **3 tab-separated columns**:
  * Column 0: Amharic surface word (or punctuation token), e.g., `ልዩ`, `ፕሮጀክቶች`, `50ሺ`, `በ6.8ሚሊየን`, `።`
  * Column 1: Manual WIC POS tag, e.g., `ADJ`, `N`, `NUMCR`, `NUMP`, `PUNC`
  * Column 2: Latin transliteration, e.g., `lyu`, `projektoc`, `50xi`, `be6.8miliyen`, `::` (ignored during modeling)
* **Document (article) boundaries:** Marked by opening `<doc id="...">` tags (**1,065** articles total; e.g., `<doc id="mes01a1.htm">`). The corpus does not contain closing `</doc>` tags, so each new `<doc>` tag closes the preceding article.
* **Header and metadata markup:** Every article contains a `<title>...</title>` block (**1,065** opening and **1,065** closing tags) followed by a self-closing `<dateline ... />` metadata tag (**1,065** occurrences, e.g., `<dateline place="አዳማ" month="መስከረም" date="1/1994/(WIC)/" />`). Dateline tags contain no POS-tagged tokens and are skipped.
* **Sentence boundaries:** The raw WIC file contains **no** explicit `<s>` or `</s>` sentence tags. Sentences are bounded by `</title>` tags, article boundaries (`<doc>`), and sentence-final punctuation tokens (`።`, `፧`, `?`, `!`).
* **Punctuation representation:** Ethiopic and ASCII punctuation marks (`።`, `፣`, `፤`, `"`, `/`, `-`, `!`, `፡`, `.`) appear on separate lines as standalone tokens, overwhelmingly tagged as `PUNC`.
* **Malformed lines detected:**
  1. **16 lines** with only 2 tab-separated columns (missing the POS tag column, e.g., `።\t::`, `1\t1`, `75\t75`, `1 298\t1 298`).
  2. **31 lines** with 3 columns where the word field is empty (e.g., `\tPUNC\t`, `\tV\t`).
  3. **8 lines** containing UTF-8 decoding corruption / embedded C1 control bytes (`\x91`, `\x93`, `\x97`) in the word and transliteration fields (e.g., `\x93\tPUNC\t`, `ከጎበ\x97ቸው\tVP\tkegobecew`).
  4. **0 lines** with more than 3 columns and **0 lines** with an empty tag field.

---

## 3.2 Preprocessing Decisions and Exact Counts

All preprocessing follows the five rules in Section 3.1 of the specification: every sentence is preserved as an ordered sequence of `(word, tag)` pairs, original word order and sentence boundaries are maintained, every retained token has exactly one POS tag, and the original 31-tag WIC tagset is preserved without renaming or merging.

| Decision / Event | Action Taken | Exact Count |
| :--- | :--- | ---: |
| Raw lines read | Parsed sequentially from `data/raw/wic.vert.gz` | 204,821 |
| Article boundary tags (`<doc>`) | Used to group sentences by parent article | 1,065 |
| Title tags (`<title>`, `</title>`) | Used to separate article titles from body text | 2,130 |
| Metadata tags (`<dateline ... />`) | Skipped (no POS-tagged tokens) | 1,065 |
| Missing POS tag (2-column lines) | Dropped (`!= 3` columns); boundary preserved when dropped line was `።\t::` | 16 |
| Empty word field (3-column lines) | Dropped | 31 |
| Control-character / UTF-8 corrupted tokens | Dropped | 8 |
| **Total malformed token lines dropped** | **0.0274% of all 200,561 token lines** | **55** |
| **Valid `(word, tag)` tokens retained** | **Exported with exact original WIC tags** | **200,506** |
| Sentences closed by sentence-final punctuation | Closed after `።`, `፧`, `?`, or `!` | 8,057 |
| Sentences closed by `</title>` tag | Titles without trailing sentence-final punctuation | 14 |
| Sentences closed by dropped boundary token | Preserved boundary on malformed line `።\t::` (line 10941) | 1 |
| **Total sentences produced** | **Ordered sequences across all 1,065 articles** | **8,072** |

### Additional Design Policies

* **Punctuation handling:** All punctuation tokens are **kept** with their original WIC POS tags (`PUNC`, etc.). Retaining punctuation preserves sentence-ending and clause-boundary cues that strengthen HMM transition probabilities.
* **Tagset policy:** The original **31-tag** WIC tagset is kept completely unchanged.
* **Output format:** Each subset is saved as a UTF-8 tab-separated file (`.tsv`) with columns `Sentence ID`, `Word`, and `POS tag`. Using tab delimiters prevents delimiter collisions with comma and quotation punctuation tokens.
* **Shared tokenization rules (for Tasks 4 and 6):** `src/preprocessing/tokenizer.py` implements matching tokenization rules for raw Amharic input (separating Ethiopic/ASCII punctuation as individual tokens while keeping WIC-style alphanumeric compounds such as `50ሺ` and `በ6.8ሚሊየን` and common Amharic abbreviations such as `ዓ.ም.` intact).

---

## 3.3 Article-Level Train / Validation / Test Split

To prevent topical and lexical leakage across subsets, WIC was split **by article** (not by sentence) so that no news article contributes sentences to more than one subset. Articles were shuffled deterministically with **`random_seed = 42`** and partitioned into **80% training (853 articles)**, **10% validation (106 articles)**, and **10% test (106 articles)**.

The test set (`data/processed/test.tsv`) is held out strictly for final evaluation in Task 5 and does not influence any preprocessing, smoothing, or modeling decisions.

### Corpus Summary Table

| Subset | Articles (% of total) | Sentences (% of total) | Tokens (% of total) | Word Types | Unique Tags | Avg. Sentence Length |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Train** | 853 (80.09%) | 6,456 (79.98%) | 160,264 (79.93%) | 29,422 | 31 | 24.82 |
| **Validation** | 106 (9.95%) | 772 (9.56%) | 19,243 (9.60%) | 7,135 | 29 | 24.93 |
| **Test** | 106 (9.95%) | 844 (10.46%) | 20,999 (10.47%) | 7,457 | 29 | 24.88 |
| **Overall** | **1,065 (100.00%)** | **8,072 (100.00%)** | **200,506 (100.00%)** | **33,906** | **31** | **24.84** |

*Note on tag coverage:* All **31** POS tags are observed in the training set. The validation and test splits each contain **29** unique tags because the two rarest tags in the entire corpus—`PREPC` (5 occurrences) and `INT` (2 occurrences)—occur exclusively in training articles.

---

## 3.4 WIC POS Tag Inventory

The table below reports the full original 31-tag WIC inventory sorted by frequency across the processed corpus (200,506 tokens total):

| Rank | POS Tag | Total Count | Share (%) | Train Count | Val Count | Test Count |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 1 | `N` | 71,283 | 35.5516% | 56,966 | 6,848 | 7,469 |
| 2 | `NP` | 33,456 | 16.6858% | 26,749 | 3,259 | 3,448 |
| 3 | `VP` | 15,410 | 7.6856% | 12,440 | 1,465 | 1,505 |
| 4 | `PUNC` | 13,780 | 6.8726% | 11,019 | 1,343 | 1,418 |
| 5 | `V` | 12,533 | 6.2507% | 10,040 | 1,174 | 1,319 |
| 6 | `ADJ` | 8,925 | 4.4512% | 7,240 | 804 | 881 |
| 7 | `VREL` | 7,478 | 3.7296% | 5,943 | 709 | 826 |
| 8 | `NUMCR` | 5,791 | 2.8882% | 4,635 | 551 | 605 |
| 9 | `PREP` | 5,536 | 2.7610% | 4,386 | 516 | 634 |
| 10 | `VN` | 5,236 | 2.6114% | 4,108 | 530 | 598 |
| 11 | `NC` | 4,627 | 2.3077% | 3,665 | 492 | 470 |
| 12 | `NUMP` | 2,520 | 1.2568% | 2,004 | 247 | 269 |
| 13 | `NPC` | 2,376 | 1.1850% | 1,913 | 206 | 257 |
| 14 | `ADV` | 2,306 | 1.1501% | 1,843 | 162 | 301 |
| 15 | `ADJP` | 2,281 | 1.1376% | 1,812 | 229 | 240 |
| 16 | `PRONP` | 1,514 | 0.7551% | 1,200 | 164 | 150 |
| 17 | `CONJ` | 1,371 | 0.6838% | 1,088 | 121 | 162 |
| 18 | `PRON` | 1,042 | 0.5197% | 812 | 115 | 115 |
| 19 | `AUX` | 1,001 | 0.4992% | 802 | 86 | 113 |
| 20 | `VPC` | 864 | 0.4309% | 672 | 89 | 103 |
| 21 | `NUMOR` | 256 | 0.1277% | 211 | 21 | 24 |
| 22 | `ADJC` | 233 | 0.1162% | 176 | 31 | 26 |
| 23 | `VC` | 190 | 0.0948% | 152 | 19 | 19 |
| 24 | `UNC` | 170 | 0.0848% | 129 | 26 | 15 |
| 25 | `ADJPC` | 95 | 0.0474% | 83 | 6 | 6 |
| 26 | `PRONPC` | 80 | 0.0399% | 61 | 12 | 7 |
| 27 | `PRONC` | 67 | 0.0334% | 52 | 9 | 6 |
| 28 | `NUMPC` | 49 | 0.0244% | 36 | 4 | 9 |
| 29 | `NUMC` | 29 | 0.0145% | 20 | 5 | 4 |
| 30 | `PREPC` | 5 | 0.0025% | 5 | 0 | 0 |
| 31 | `INT` | 2 | 0.0010% | 2 | 0 | 0 |
| — | **Total** | **200,506** | **100.0000%** | **160,264** | **19,243** | **20,999** |

The tag distribution is heavily skewed, which is characteristic of Amharic news text: nominal categories (`N` and `NP`) alone account for **52.24%** of all tokens, and the top 5 tags (`N`, `NP`, `VP`, `PUNC`, `V`) cover **73.05%** of the corpus, whereas the bottom 11 tags each account for less than **0.15%** of tokens. This class imbalance directly motivates reporting macro-averaged F1 alongside overall accuracy and weighted F1 in Task 5.

---

## 3.5 Reproducibility and Verification

All processed datasets (`data/processed/{train,val,test}.tsv`) and report artifacts (`reports/preprocessing/{corpus_summary.csv,tag_inventory.csv,preprocessing_log.json}`) are reproduced identically in one command:

```bash
python -m src.preprocessing.preprocess_wic --seed 42
```

Automated verification tests (`python -m pytest -v`) confirm zero article overlap across splits, strict `(word, tag)` sequence alignment per sentence, malformed-line accounting, and byte-level determinism across repeated runs.