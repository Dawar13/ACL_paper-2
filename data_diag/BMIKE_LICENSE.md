# Licence record: BMIKE-53 (CounterFact part) and CounterFact

Checked 2026-12-30, before any data was selected.

## BMIKE-53

- Dataset: BMIKE-53, "BMIKE-53: Investigating Cross-Lingual Knowledge Editing with In-Context Learning",
  Nie, Shao, Wang, Ding, Schmid, Schuetze, ACL 2025 (arXiv 2406.17764).
- Repository: https://github.com/ercong21/MultiKnow, branch main, commit 32911d211bb4020cce46d6f593d6dbfcf1348670.
  Data used: `data/BMIKE53/CounterFact/counterfact_test_{en,de,ru,hi,fr,zh,es}.json`.
- Licence name: **MIT License**.
- Where found:
  1. Repo README, https://github.com/ercong21/MultiKnow/blob/main/README.md, "License" section, verbatim:
     > This project is licensed under the [MIT License](LICENSE).

     and the badge at the top of the README, verbatim:
     > [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
  2. Hugging Face mirror of the same dataset card, https://huggingface.co/datasets/nielklug/bmike (README front matter), verbatim:
     > license: mit
- Caveat: the root `LICENSE` file that the README links to does not exist in the repo
  (https://raw.githubusercontent.com/ercong21/MultiKnow/main/LICENSE returns 404, and the GitHub API reports no
  repository licence). The licence is therefore taken from the README statement. The repo's LICENSE files are
  all under `baselines/` (bundled baseline code: `baselines/LICENSE`, which is byte-identical to ROME's MIT licence
  below, plus two vendored-library licences); none is at the data level.
  The Hugging Face uploader `nielklug` could not be confirmed as one of the authors.
- Key grant lines of the MIT License (standard text, https://opensource.org/licenses/MIT; the text the README points to):
  > Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
  > documentation files (the "Software"), to deal in the Software without restriction, including without limitation
  > the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and
  > to permit persons to whom the Software is furnished to do so, subject to the following conditions:
  >
  > The above copyright notice and this permission notice shall be included in all copies or substantial portions
  > of the Software.

**Decision: research use allowed: yes** (MIT, stated in the README and the HF dataset card; keep the attribution and
cite the paper. Fallback to MzsRE was not needed.)

## CounterFact (ROME, Meng et al., NeurIPS 2022)

BMIKE-53's CounterFact part is a multilingual translation of CounterFact records (same `case_id`s). The original
CounterFact file was also used, only to take `relation_id` and the English cloze edit prompt for `edit_en`.

- Data: https://rome.baulab.info/data/dsets/counterfact.json (sha256
  d017056125178a13728594e66a801357a8db9ed7973a7425554bb4271de9fc6f), linked from the ROME repo.
- Repository: https://github.com/kmeng01/rome, commit 0874014cd9837e4365f3e6f3c71400ef11509e04.
- Licence name: **MIT License** (GitHub API: `MIT`), file https://github.com/kmeng01/rome/blob/main/LICENSE, verbatim:
  > MIT License
  >
  > Copyright (c) 2022 Kevin Meng
  >
  > Permission is hereby granted, free of charge, to any person obtaining a copy
  > of this software and associated documentation files (the "Software"), to deal
  > in the Software without restriction, including without limitation the rights
  > to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
  > copies of the Software, and to permit persons to whom the Software is
  > furnished to do so, subject to the following conditions:
  >
  > The above copyright notice and this permission notice shall be included in all
  > copies or substantial portions of the Software.
- Caveat: the ROME repo licence is written for "the Software"; neither the ROME README nor the project page
  (https://rome.baulab.info) states a separate licence for the CounterFact data. We treat the repo's MIT licence as
  covering the dataset it distributes.

**Decision: research use allowed: yes.**
