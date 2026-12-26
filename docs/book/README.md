# Inside the SegFormer Accelerator (book source)

The finished book is [../SegFormer_Accelerator_Book.pdf](../SegFormer_Accelerator_Book.pdf).

Build it (run `pdflatex` three times for the references), then copy the PDF:

```bash
pdflatex book.tex && pdflatex book.tex && pdflatex book.tex && cp book.pdf ../SegFormer_Accelerator_Book.pdf
```

`ch/gen_layers.tex` (the table of all 137 commands) is written by `gen_tables.py` from the
simulated program; run `scripts/run_sims.sh` first if the program changed.

`lab/lab.py` runs the small experiments behind the answers in appendix B and the maths in appendix C (`lab.py 5` = chapter 5,
`all`, `hw` = the real RTL in Verilator, `write` = refresh the outputs printed in the book).
