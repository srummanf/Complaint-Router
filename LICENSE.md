MIT License

Copyright (c) 2026 Shaikh Rumman Fardeen

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

---

## Scope

The MIT license above covers the **source code and documentation** in this
repository — the Jupyter notebooks under `notebooks/`, configuration files, and
this documentation.

It does **not** cover, and no additional rights are granted over:

- **Complaint data.** This project is built on the U.S. Consumer Financial
  Protection Bureau (CFPB) Consumer Complaint Database, obtained through the
  public [CCDB5 API](https://cfpb.github.io/ccdb5-api/). That data is a work of
  the U.S. Government and is in the public domain in the United States; any files
  derived from it (anything that would land under `data/` or `models/`) are
  provided for research and demonstration only and remain subject to the CFPB's
  own terms of use. This project is **not** affiliated with, sponsored by, or
  endorsed by the CFPB.
- **Third-party libraries** listed in `requirements.txt` (scikit-learn, NLTK,
  pandas, matplotlib, seaborn, wordcloud, and their dependencies), each licensed
  by its own authors.
- The **NLTK data packages** downloaded at setup time (including the VADER
  sentiment lexicon), under their respective licenses.

The internal "lane" / "department" routing taxonomy is a simulation for
demonstration and does not represent any real organization or its processes.
