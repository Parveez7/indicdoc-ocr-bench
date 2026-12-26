# Dataset card: indicdoc-eval 1.0.0

176 synthetic document images with exact ground truth, in English, Hindi and Kannada.

| Slice | Images | Languages | Fields |
|---|---:|---|---|
| `printed_english` | 24 | English | none |
| `mixed_indic` | 32 | 16 English + Hindi, 16 English + Kannada | none |
| `invoice` | 24 | English | seller, invoice number, date, tax, total |
| `form` | 24 | English | name, date of birth, phone, city, PIN code |
| `receipt` | 24 | English | date, total, number of items |
| `phone_photo` | 48 | as the source page | as the source page |

There is no handwriting slice yet.

## How it is made

`generate_dataset.py` draws pages with Pillow and then damages some of them with OpenCV.

- The text comes from `src/indicdoc/synth/corpus.py`, which was written for this project.
- Page layouts vary: three invoice layouts, three form layouts, two receipt fonts, several label wordings and font sizes.
- Every string that is drawn is also recorded, so the ground truth cannot drift from the image.
- Lines are ordered top to bottom and left to right. Strings on the same baseline form one line.

The `phone_photo` slice takes six clean pages per condition (one notice, one Hindi page, one Kannada page, one invoice, one form, one receipt) and applies one effect:

| Condition | What it does | Levels 1 to 3 |
|---|---|---|
| `tilt` | page on a desk, rotated | about 2.5, 5.5 and 9 degrees |
| `perspective` | page on a desk, seen at an angle | corners move 3.5%, 6.5% and 10% |
| `blur` | defocus or hand shake | sigma 1.3 to 2.8, or 5 to 11 px of motion |
| `low_light` | darker, with sensor noise | 45%, 30% and 20% brightness |
| `shadow` | soft-edged shadow across the page | up to 45%, 62% and 78% darker |
| `low_res` | smaller image, not scaled back up | 60%, 48% and 38% of the size |
| `jpeg` | strong compression | quality 22, 12 and 7 |
| `combined` | tilt, shadow, slight blur, noise and JPEG | all of the above, mild to hard |

Each photo keeps the `base_id` of its clean page, so the same text can be compared before and after damage. Clean pages are at least 800 px wide.

## Files

`eval/metadata.json` holds the version, seed, a content hash and one record per image: id, slice, document type, languages, degradation, level, ground-truth text, fields, text boxes (clean pages only), source, licence and image checksum.

## Regenerate

```bash
python data/generate_dataset.py
```

The command prints a content hash. With the package versions in `requirements.txt` it should be `ee2439f0310bdceb`. Other Pillow or OpenCV versions can shift a few pixels and change the hash.

Hindi and Kannada need Pillow's raqm text shaping, which uses the FriBiDi library. The script stops with an install hint if it is missing. You do not need to regenerate anything to run the benchmark, because the images are in the repository.

The field-extraction rules were written against a separate development set, never against `eval`:

```bash
python data/generate_dataset.py --out data/dev --seed 7
```

## Known biases

- **Generated pages are easier than real ones.** They have even ink, perfect print, simple layouts and no folds, stamps, signatures, stains or handwriting.
- **One font family.** All text uses Noto fonts. Engines may have seen Noto during training, which would flatter them.
- **Small vocabulary.** The Hindi and Kannada pages draw from 16 sentences, 5 titles and 5 labels per language, so pages repeat text. The number of pages overstates the variety of Indic text.
- **Shared code.** The development set uses the same page layouts as the evaluation set with different content. The field rules have therefore seen these layouts, and field scores say little about unseen ones.
- **Six pages per photo condition.** Enough to see large effects, not small ones.
- **Hindi and Kannada text needs a native check.** It was written with AI help.

## Privacy and licences

No real person, company or document appears here. GSTIN-like codes start with state code 00, which is never issued, and phone numbers start with 1 to 5, which Indian mobile numbers never do.

- Images and text: CC0 1.0.
- Fonts in `fonts/`: Noto Sans, Noto Serif, Noto Sans Mono, Noto Sans Devanagari and Noto Sans Kannada, SIL Open Font License 1.1 (`fonts/OFL.txt`).
