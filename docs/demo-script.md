# 90-second demo script

Open the demo before recording. Load the sample "Receipt under a hard shadow" once so that everything is ready.

| Time | On screen | Say |
|---|---|---|
| 0:00 to 0:10 | Top of the page | "Documents in India mix scripts and often arrive as phone photos. I compared three free OCR engines on 176 synthetic pages, on a normal CPU." |
| 0:10 to 0:30 | Receipt under a hard shadow, Tesseract, clean-up None, then Full | "This receipt has a hard shadow. Without clean-up, Tesseract gets 39 percent of the characters wrong. With full clean-up, under 2 percent." |
| 0:30 to 0:45 | Tilted photo of a form, Tesseract, clean-up None, then Full | "Now the same clean-up on another photo. Tesseract read this one almost perfectly without it. With it, nothing is found at all. So clean-up should fix a problem you measured, not run every time." |
| 0:45 to 1:00 | Kannada and English notice, PaddleOCR, then Tesseract | "But no engine wins everywhere. PaddleOCR gets about 19 percent of the characters wrong on clean Kannada pages. Tesseract gets less than half a percent wrong." |
| 1:00 to 1:15 | Results section, accuracy against latency | "EasyOCR and PaddleOCR are tied on accuracy, but PaddleOCR is about 12 times faster. The benchmark also found that no engine can read the rupee sign, which breaks totals." |
| 1:15 to 1:30 | Limitations, then the repository | "These pages are synthetic, so the numbers compare engines and do not promise accuracy on real files. Next, I want a small real test set and a better Kannada model. The code, data and raw results are in the repository." |

The numbers come from the recorded results of these three samples. Check them on screen before recording, because live results can differ slightly between versions.
